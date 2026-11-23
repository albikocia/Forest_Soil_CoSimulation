"""Experimental ROS 2 weather-to-water-balance processor for the forest-soil project.

Subscribes to synthetic (or future external) weather messages on:
    /forest_soil/weather               std_msgs/msg/String (JSON)
Publishes recalculated two-layer soil state to a SEPARATE topic:
    /forest_soil/weather_driven_state  std_msgs/msg/String (JSON)

This reuses the existing Python hydrology model, but does not modify the
original 14-day soil CSVs, gprMax FDTD outputs, or the working Gazebo demo.
It does not directly ingest Gazebo weather, nor run new gprMax simulations.

Example inside the ROS 2 container with /soil mounted:
    source /opt/ros/jazzy/setup.bash
    export PYTHONPATH="/soil:${PYTHONPATH:-}"
    python3 -m forest_soil_gpr.ros_weather_soil_processor \
        --scenario /soil/scenarios/example_forest.json --max-days 2

Run --check to validate the first two days without needing ROS 2 topics.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from forest_soil_gpr.model import Layer, Weather, dielectric_crim, hydrology_step


class WeatherSoilEngine:
    """Process weather updates sequentially, preserving previous soil state."""

    def __init__(self, scenario: Path):
        data = json.loads(scenario.read_text(encoding="utf-8"))
        source_layers = data["layers"]
        if len(source_layers) != 2:
            raise ValueError("Exactly two soil layers are required")
        self.layers = [Layer(**record) for record in source_layers]
        for layer in self.layers:
            layer.validate()
        self.expected_day = 1

    def process(self, message: dict) -> dict:
        day = int(message["day"])
        rain = float(message["rain_mm"])
        potential_et = float(message["potential_et_mm"])
        if day != self.expected_day:
            raise ValueError(f"Expected day {self.expected_day}; received day {day}")
        if any((not math.isfinite(value) or value < 0) for value in (rain, potential_et)):
            raise ValueError("Weather values must be finite and nonnegative")

        self.layers, fluxes = hydrology_step(self.layers, Weather(day, rain, potential_et))
        self.expected_day += 1
        top, bottom = self.layers
        return {
            "day": day,
            "rain_mm": rain,
            "potential_et_mm": potential_et,
            "upper_moisture": top.moisture,
            "lower_moisture": bottom.moisture,
            "upper_dielectric_preview": dielectric_crim(top),
            "lower_dielectric_preview": dielectric_crim(bottom),
            **fluxes,
            "source": "ros_weather_driven_hydrology",
            "weather_source": message.get("source", "unknown"),
            "warning": "Synthetic soil model, not measured soil or gprMax FDTD output",
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path,
                        default=Path("/soil/scenarios/example_forest.json"))
    parser.add_argument("--max-days", type=int, default=2)
    parser.add_argument("--check", action="store_true",
                        help="Offline validation using the scenario's first N weather records")
    args = parser.parse_args()
    if args.max_days < 1:
        parser.error("--max-days must be positive")

    engine = WeatherSoilEngine(args.scenario)
    if args.check:
        rows = json.loads(args.scenario.read_text(encoding="utf-8"))["weather"]
        if args.max_days > len(rows):
            parser.error("--max-days exceeds scenario length")
        for row in rows[:args.max_days]:
            result = engine.process(row)
            print(f"Day {result['day']}: upper_moisture={result['upper_moisture']:.6f}, "
                  f"lower_moisture={result['lower_moisture']:.6f}, "
                  f"mass_balance_error_mm={result['mass_balance_error_mm']:.3g}")
        return

    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    class WeatherDrivenSoil(Node):
        def __init__(self):
            super().__init__("forest_soil_weather_driven_processor")
            self.count = 0
            self.done = False
            self.pub = self.create_publisher(String, "/forest_soil/weather_driven_state", 10)
            self.sub = self.create_subscription(String, "/forest_soil/weather", self.on_weather, 10)
            self.get_logger().info("Waiting for /forest_soil/weather; output: "
                                   "/forest_soil/weather_driven_state")

        def on_weather(self, msg: String) -> None:
            if self.done:
                return
            try:
                result = engine.process(json.loads(msg.data))
            except (KeyError, TypeError, ValueError, ArithmeticError, json.JSONDecodeError) as exc:
                self.get_logger().error(f"Rejected weather message: {exc}")
                return
            output = String()
            output.data = json.dumps(result, allow_nan=False)
            self.pub.publish(output)
            self.count += 1
            self.get_logger().info(
                f"Calculated water balance Day {result['day']}: "
                f"upper={result['upper_moisture']:.6f}, "
                f"lower={result['lower_moisture']:.6f}, "
                f"mass_error_mm={result['mass_balance_error_mm']:.3g}")
            if self.count >= args.max_days:
                self.done = True

    rclpy.init()
    node = None
    try:
        node = WeatherDrivenSoil()
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
