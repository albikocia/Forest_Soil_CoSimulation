"""Publish synthetic daily weather from a forest-soil JSON scenario to ROS 2.

This is a *scenario-driven ROS 2 weather source*, NOT a Gazebo weather sensor.
It does not change the water balance or recompute gprMax. Those are separate
integration steps.

Example (inside a ROS 2 Jazzy container where /soil is mounted):
    python3 -m forest_soil_gpr.ros_weather_publisher \
        --scenario /soil/scenarios/example_forest.json --seconds-per-day 2 --days 2
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load_weather(path: Path, limit: int) -> list[dict]:
    scenario = json.loads(path.read_text(encoding="utf-8"))
    rows = scenario["weather"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Scenario 'weather' must be a nonempty list")
    if limit > len(rows):
        raise ValueError(f"Requested {limit} days but scenario has only {len(rows)}")
    result = []
    previous_day = 0
    for row in rows[:limit]:
        day = int(row["day"])
        rain = float(row["rain_mm"])
        et = float(row["potential_et_mm"])
        if day <= previous_day or any(not math.isfinite(v) or v < 0 for v in (rain, et)):
            raise ValueError(f"Invalid weather row: {row}")
        result.append({"day": day, "rain_mm": rain, "potential_et_mm": et,
                       "source": "synthetic_scenario"})
        previous_day = day
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, default=Path("/soil/scenarios/example_forest.json"))
    parser.add_argument("--seconds-per-day", type=float, default=10.0)
    parser.add_argument("--days", type=int, default=14)
    args = parser.parse_args()
    if not math.isfinite(args.seconds_per_day) or args.seconds_per_day <= 0 or args.days < 1:
        parser.error("--seconds-per-day and --days must be positive")
    rows = load_weather(args.scenario, args.days)

    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    class WeatherPublisher(Node):
        def __init__(self):
            super().__init__("forest_soil_weather_source")
            self.publisher = self.create_publisher(String, "/forest_soil/weather", 10)
            self.index = 0
            self.done = False
            self.timer = self.create_timer(args.seconds_per_day, self.tick)

        def tick(self):
            row = rows[self.index]
            msg = String()
            msg.data = json.dumps(row)
            self.publisher.publish(msg)
            self.get_logger().info(f"Published synthetic weather day {row['day']}: "
                                   f"rain={row['rain_mm']} mm, ET={row['potential_et_mm']} mm")
            self.index += 1
            if self.index == len(rows):
                self.timer.cancel()
                self.done = True

    rclpy.init()
    node = None
    try:
        node = WeatherPublisher()
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=1.0)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
