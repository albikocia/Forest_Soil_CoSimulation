"""Publish scenario weather paced by Gazebo's ROS 2 /clock, on an isolated topic.

This is NOT a Gazebo weather sensor: rain and potential ET still come from the
scenario JSON. Gazebo simulation time only schedules their publication.

Inputs:
  /clock                              rosgraph_msgs/msg/Clock
  scenarios/example_forest.json       daily synthetic weather
Output (isolated; doesn't disturb the working pipeline):
  /forest_soil/clock_weather          std_msgs/msg/String (JSON)

Run --check first with normal Python (no ROS needed). In ROS 2 Jazzy Docker,
source /opt/ros/jazzy/setup.bash and preserve PYTHONPATH before running live.
A running Gazebo->ROS clock bridge is needed for live use.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from forest_soil_gpr.ros_weather_publisher import load_weather


class ClockWeatherSchedule:
    """Pure scheduling logic for testing simulated time, pauses, and offset."""

    def __init__(self, rows: list[dict], seconds_per_day: float,
                 settle_sim_seconds: float = 0.5):
        if not rows or not math.isfinite(seconds_per_day) or seconds_per_day <= 0:
            raise ValueError("Nonempty weather and positive seconds_per_day required")
        if not math.isfinite(settle_sim_seconds) or settle_sim_seconds < 0:
            raise ValueError("settle_sim_seconds must be finite and nonnegative")
        self.rows = rows
        self.period_ns = round(seconds_per_day * 1_000_000_000)
        self.settle_ns = round(settle_sim_seconds * 1_000_000_000)
        if self.period_ns < 1:
            raise ValueError("seconds_per_day is too small")
        self.anchor_ns: int | None = None
        self.last_ns: int | None = None
        self.index = 0

    @property
    def done(self) -> bool:
        return self.index == len(self.rows)

    def step(self, sim_ns: int, subscriber_ready: bool) -> dict | None:
        if not isinstance(sim_ns, int) or sim_ns < 0:
            raise ValueError("Invalid simulation time")
        if self.last_ns is not None and sim_ns < self.last_ns:
            raise ValueError("Gazebo clock moved backward; restart source for a new run")
        self.last_ns = sim_ns
        if self.done:
            return None
        if not subscriber_ready:
            # Don't schedule Day 1 until the intended consumer is discovered.
            return None
        if self.anchor_ns is None:
            # Anchor to CURRENT simulation time, not world time 0. This also
            # works when Gazebo has already been running for hours.
            self.anchor_ns = sim_ns + self.settle_ns
        due_ns = self.anchor_ns + self.index * self.period_ns
        if sim_ns < due_ns:
            return None
        row = dict(self.rows[self.index])
        row["source"] = "synthetic_scenario_scheduled_by_gazebo_clock"
        row["gazebo_sim_time_sec"] = sim_ns / 1_000_000_000
        self.index += 1
        return row


def offline_check(rows: list[dict], seconds_per_day: float,
                  settle_sim_seconds: float) -> None:
    schedule = ClockWeatherSchedule(rows, seconds_per_day, settle_sim_seconds)
    base = 3600_000_000_000  # Nonzero world clock, as in an already-running Gazebo.
    period = schedule.period_ns
    settle = schedule.settle_ns
    assert schedule.step(base, False) is None
    initial = schedule.step(base + 100_000_000, True)
    if settle > 0:
        assert initial is None
    else:
        assert initial is not None and initial["day"] == rows[0]["day"]
    anchor = schedule.anchor_ns
    assert anchor is not None
    if settle > 0:
        assert schedule.step(anchor, True)["day"] == rows[0]["day"]
    else:
        # With zero settle, day 1 was delivered on the previous step.
        assert schedule.index == 1
    for _ in range(5):  # paused clock: no simulated time advances
        assert schedule.step(anchor, True) is None
    assert schedule.index == 1
    for i in range(1, len(rows)):
        assert schedule.step(anchor + i * period - 1, True) is None
        delivered = schedule.step(anchor + i * period, True)
        assert delivered is not None and delivered["day"] == rows[i]["day"]
    assert schedule.done
    try:
        schedule.step(anchor - 1, True)
    except ValueError:
        pass
    else:
        raise AssertionError("A backwards clock must be rejected")
    print(f"CHECK PASSED: {len(rows)} weather days scheduled by Gazebo simulation time")
    print("Clock starts above zero; pause holds the schedule; backward time detected")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path,
                        default=Path("/soil/scenarios/example_forest.json"))
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--seconds-per-day", type=float, default=3.0,
                        help="Gazebo SIMULATION seconds representing one soil day")
    parser.add_argument("--settle-sim-seconds", type=float, default=0.5)
    parser.add_argument("--topic", default="/forest_soil/clock_weather")
    parser.add_argument("--check", action="store_true", help="Offline scheduler check (no ROS)")
    args = parser.parse_args()
    if args.days < 1:
        parser.error("--days must be positive")
    rows = load_weather(args.scenario, args.days)
    schedule = ClockWeatherSchedule(rows, args.seconds_per_day, args.settle_sim_seconds)
    if args.check:
        offline_check(rows, args.seconds_per_day, args.settle_sim_seconds)
        return

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rosgraph_msgs.msg import Clock
    from std_msgs.msg import String

    class GazeboClockWeather(Node):
        def __init__(self) -> None:
            super().__init__("forest_soil_gazebo_clock_weather_source")
            self.pub = self.create_publisher(String, args.topic, 10)
            self.sub = self.create_subscription(
                Clock, "/clock", self.on_clock, qos_profile_sensor_data)
            self.done = False
            self.sent_last_at_wall = None
            self.waited_for_clock = False
            self.timer = self.create_timer(0.1, self.poll_done)
            self.get_logger().info(
                f"Waiting for /clock and a subscriber on {args.topic}; "
                f"{args.seconds_per_day:g} Gazebo seconds per soil day")

        def on_clock(self, msg: Clock) -> None:
            sim_ns = int(msg.clock.sec) * 1_000_000_000 + int(msg.clock.nanosec)
            try:
                row = schedule.step(sim_ns, self.pub.get_subscription_count() > 0)
            except ValueError as exc:
                self.get_logger().error(f"Cannot schedule weather: {exc}")
                self.done = True
                return
            if row is None:
                return
            self.pub.publish(String(data=json.dumps(row, allow_nan=False)))
            self.get_logger().info(
                f"Gazebo-clock Day {row['day']}: rain={row['rain_mm']} mm, "
                f"ET={row['potential_et_mm']} mm at sim={sim_ns / 1e9:.3f}s")
            if schedule.done:
                self.sent_last_at_wall = time.monotonic()

        def poll_done(self) -> None:
            # Keep the last message on the wire briefly before shutting down.
            if (self.sent_last_at_wall is not None and
                    time.monotonic() - self.sent_last_at_wall >= 2.0):
                self.done = True

    rclpy.init()
    node = None
    try:
        node = GazeboClockWeather()
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
