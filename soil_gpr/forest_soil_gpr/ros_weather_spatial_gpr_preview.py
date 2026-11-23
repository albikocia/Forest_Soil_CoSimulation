"""Experimental, isolated weather-driven regional GPR *replay* bridge.

Inputs: /forest_soil/weather_driven_regions (JSON String, region moisture)
        /odom (nav_msgs/Odometry, Scout position)
Outputs (separate from the demonstrated baseline pipeline):
        /forest_soil/weather_spatial_gpr/metadata (JSON String)
        /forest_soil/weather_spatial_gpr/ey (Float64MultiArray)
        /forest_soil/weather_spatial_gpr/time_ns (Float64MultiArray)

This node only replays a previously computed gprMax FDTD waveform if the
incoming region's upper and lower moisture values match the baseline scenario
used for that exact region/day, within numerical tolerance. Otherwise the
waveform is NOT published, because a precomputed signal would be scientifically
inapplicable to changed water balance. It does not compute fresh FDTD, and the
weather source is synthetic unless replaced upstream.

From forest_soil_cosim root:
    python -m forest_soil_gpr.ros_weather_spatial_gpr_preview --check
In ROS 2 Jazzy Docker with /soil mounted:
    python3 -m forest_soil_gpr.ros_weather_spatial_gpr_preview
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from forest_soil_gpr.ros_spatial_gpr_publisher import (
    ROOT, DEFAULT_ZONE_CONFIG, DEFAULT_SUMMARY, DEFAULT_CSV,
    DAYS, load_zones, region_at_x, load_daily_summary, read_trace, trace_path,
)

TOPIC_REGIONS = "/forest_soil/weather_driven_regions"
TOPIC_ODOM = "/odom"
PREFIX = "/forest_soil/weather_spatial_gpr"
MOISTURE_TOLERANCE = 1e-8


def choose_waveform(payload, x, frame, zones, states, traces_dir, expected_frame):
    if not isinstance(payload, dict):
        raise ValueError("Regional soil payload must be a JSON object")
    day = int(payload["day"])
    if day not in DAYS:
        raise ValueError(f"Day {day} is not within the precomputed 1-14 range")
    if not math.isfinite(float(x)):
        raise ValueError("Robot x-position must be finite")
    if expected_frame and frame != expected_frame:
        raise ValueError(f"Robot odometry frame {frame!r} differs from zone frame {expected_frame!r}")
    region = region_at_x(x, zones)
    zid = region["id"]
    supplied = payload.get("regions")
    if not isinstance(supplied, list):
        raise ValueError("Expected a 'regions' array")
    matches = [r for r in supplied if isinstance(r, dict) and r.get("zone_id") == zid]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one region state for {zid}")
    soil = matches[0]
    reference = states[(zid, day)]
    for field in ("upper_moisture", "lower_moisture"):
        actual = float(soil[field])
        baseline = float(reference[field])
        if not math.isfinite(actual) or not math.isclose(actual, baseline, rel_tol=0, abs_tol=MOISTURE_TOLERANCE):
            raise ValueError(
                f"{zid} day {day}: {field}={actual:.8g} differs from "
                f"precomputed FDTD input value={baseline:.8g}; no waveform replay"
            )
    filename = trace_path(traces_dir, zid, day)
    times, fields = read_trace(filename)
    metadata = {
        "zone_id": zid, "day": day, "robot_x_m": float(x),
        "position_frame": frame, "upper_moisture": float(soil["upper_moisture"]),
        "lower_moisture": float(soil["lower_moisture"]),
        "trace_file": filename.name, "sample_count": len(fields),
        "waveform_kind": "precomputed_gprMax_FDTD_receiver_Ey",
        "baseline_moisture_match": True,
        "weather_source": payload.get("weather_source", "unknown"),
        "warning": "Synthetic scenario; precomputed GPR replay, not fresh FDTD or field measurement",
    }
    return metadata, times, fields


def offline_check(config_path, summary_path, traces_dir, scenario_path):
    # Exercise real 14-day weather-driven regional calculations, and verify
    # that all 42 outputs can be mapped to their corresponding FDTD traces.
    from forest_soil_gpr.ros_weather_regions_processor import RegionalWeatherSoilEngine
    config, zones = load_zones(config_path)
    states = load_daily_summary(summary_path, zones)
    engine = RegionalWeatherSoilEngine(scenario_path, config_path)
    weather_rows = json.loads(scenario_path.read_text(encoding="utf-8"))["weather"]
    if len(weather_rows) < len(DAYS):
        raise ValueError("Scenario has fewer than 14 weather days")
    sampled = 0
    for event in weather_rows[:len(DAYS)]:
        payload = engine.process(event)
        for zone in zones:
            lo, hi = zone["x_min_m"], zone["x_max_m"]
            x = (hi - 1) if lo is None else (lo + 1 if hi is None else (lo + hi) / 2)
            metadata, times, fields = choose_waveform(
                payload, x, config.get("coordinate_frame"), zones, states,
                traces_dir, config.get("coordinate_frame")
            )
            sampled += 1
            if payload["day"] in (1, 14):
                print(f"Day {payload['day']:2} {metadata['zone_id']:16} "
                      f"upper={metadata['upper_moisture']:.6f} "
                      f"trace={metadata['trace_file']} samples={len(fields)}")
    print(f"CHECK PASSED: {sampled} region-day moisture matches and precomputed FDTD CSV replays")


def run_ros(config, zones, states, traces_dir, period):
    import rclpy
    from rclpy.node import Node
    from nav_msgs.msg import Odometry
    from std_msgs.msg import String, Float64MultiArray

    expected_frame = config.get("coordinate_frame")

    class WeatherSpatialGprPreview(Node):
        def __init__(self):
            super().__init__("forest_soil_weather_spatial_gpr_preview")
            self.latest_regions = None
            self.latest_odometry = None
            self.last_reported = None
            self.last_error = None
            self.create_subscription(String, TOPIC_REGIONS, self.on_regions, 10)
            self.create_subscription(Odometry, TOPIC_ODOM, self.on_odometry, 10)
            self.meta_pub = self.create_publisher(String, PREFIX + "/metadata", 10)
            self.ey_pub = self.create_publisher(Float64MultiArray, PREFIX + "/ey", 10)
            self.time_pub = self.create_publisher(Float64MultiArray, PREFIX + "/time_ns", 10)
            self.create_timer(period, self.publish)
            self.get_logger().info(f"Waiting for {TOPIC_REGIONS} and {TOPIC_ODOM}; output {PREFIX}")

        def on_regions(self, msg):
            try:
                content = json.loads(msg.data)
                if not isinstance(content, dict):
                    raise ValueError("Expected object")
                self.latest_regions = content
            except (json.JSONDecodeError, ValueError) as exc:
                self.get_logger().warning(f"Invalid regional JSON: {exc}")

        def on_odometry(self, msg):
            self.latest_odometry = msg

        def publish(self):
            if self.latest_regions is None or self.latest_odometry is None:
                return
            frame = self.latest_odometry.header.frame_id
            x = self.latest_odometry.pose.pose.position.x
            try:
                metadata, times, values = choose_waveform(
                    self.latest_regions, x, frame, zones, states, traces_dir, expected_frame)
            except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
                description = str(exc)
                if description != self.last_error:
                    self.get_logger().warning(description)
                    self.last_error = description
                return
            self.last_error = None
            key = (metadata["zone_id"], metadata["day"])
            if key != self.last_reported:
                self.get_logger().info(
                    f"Verified weather-driven replay {key[0]} Day {key[1]}: {len(values)} FDTD samples")
                self.last_reported = key
            self.meta_pub.publish(String(data=json.dumps(metadata, allow_nan=False)))
            self.ey_pub.publish(Float64MultiArray(data=values))
            self.time_pub.publish(Float64MultiArray(data=times))

    rclpy.init()
    node = WeatherSpatialGprPreview()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zones", type=Path, default=DEFAULT_ZONE_CONFIG)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--traces-dir", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--scenario", type=Path, default=ROOT / "scenarios" / "example_forest.json")
    parser.add_argument("--check", action="store_true", help="Offline verify 42 actual FDTD trace mappings; no ROS")
    parser.add_argument("--period", type=float, default=2.0)
    args = parser.parse_args()
    if not math.isfinite(args.period) or args.period <= 0:
        parser.error("--period must be a positive number")
    if args.check:
        offline_check(args.zones, args.summary, args.traces_dir, args.scenario)
    else:
        config, zones = load_zones(args.zones)
        states = load_daily_summary(args.summary, zones)
        run_ros(config, zones, states, args.traces_dir, args.period)


if __name__ == "__main__":
    main()
