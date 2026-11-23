"""Publish precomputed gprMax FDTD Ey traces alongside ROS 2 robot/soil state.

Inputs:
  /forest_soil/robot_soil_state  (std_msgs/msg/String containing JSON)
  outputs/example/fdtd_traces/day_001.csv ... day_014.csv

Outputs:
  /forest_soil/gpr/metadata  (std_msgs/msg/String containing JSON)
  /forest_soil/gpr/ey        (std_msgs/msg/Float64MultiArray)
  /forest_soil/gpr/time_ns   (std_msgs/msg/Float64MultiArray)

Only the simulation day chooses the trace. The robot coordinates are included
as context; this example assumes uniform soil everywhere in the forest.

Use --check to validate files on Windows without installing ROS 2.
"""

import argparse
import csv
import json
import math
from pathlib import Path

DEFAULT_TRACES_DIR = (
    Path(__file__).resolve().parent.parent / "outputs" / "example" / "fdtd_traces"
)


def load_trace(traces_dir: Path, day: int):
    """Load a daily receiver trace, checking columns, values, and time ordering."""
    path = traces_dir / f"day_{day:03d}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing GPR trace: {path}")

    times, values = [], []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"time_ns", "Ey_field"}.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected columns in {path}; need time_ns,Ey_field")
        for row in reader:
            t = float(row["time_ns"])
            ey = float(row["Ey_field"])
            if not math.isfinite(t) or not math.isfinite(ey):
                raise ValueError(f"Nonfinite value in {path}")
            if times and t <= times[-1]:
                raise ValueError(f"Non-increasing receiver time in {path}")
            times.append(t)
            values.append(ey)

    if not times:
        raise ValueError(f"Empty trace: {path}")
    return times, values, path


def check_traces(traces_dir: Path):
    """Validate all 14 exported daily traces without loading ROS libraries."""
    expected_times = None
    for day in range(1, 15):
        times, values, path = load_trace(traces_dir, day)
        if expected_times is not None and times != expected_times:
            raise ValueError(f"Time axis differs from Day 1: {path}")
        expected_times = times
        print(f"Day {day:02d}: {len(values)} samples, {times[0]:.6f} to {times[-1]:.6f} ns")
    print("Success: all 14 FDTD trace CSV files passed validation.")


def run_ros(traces_dir: Path, period: float):
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float64MultiArray, String

    class GPRPublisher(Node):
        def __init__(self):
            super().__init__("forest_soil_gpr_publisher")
            self.traces_dir = traces_dir
            self.day = None
            self.latest_state = None
            self.times = None
            self.ey_values = None
            self.logged_day = None

            self.create_subscription(
                String, "/forest_soil/robot_soil_state", self.on_state, 10
            )
            self.metadata_pub = self.create_publisher(
                String, "/forest_soil/gpr/metadata", 10
            )
            self.signal_pub = self.create_publisher(
                Float64MultiArray, "/forest_soil/gpr/ey", 10
            )
            self.time_pub = self.create_publisher(
                Float64MultiArray, "/forest_soil/gpr/time_ns", 10
            )
            self.create_timer(period, self.publish_reading)
            self.get_logger().info(
                "GPR publisher ready; waiting for /forest_soil/robot_soil_state"
            )

        def on_state(self, message):
            try:
                state = json.loads(message.data)
                day = int(state["day"])
                if not 1 <= day <= 14:
                    raise ValueError(f"Day {day} outside available trace range 1-14")
                position = state["robot_position_m"]
                for axis in ("x", "y", "z"):
                    float(position[axis])
                if day != self.day:
                    new_times, new_ey, _ = load_trace(self.traces_dir, day)
                    self.times, self.ey_values = new_times, new_ey
                    self.day = day
                self.latest_state = state
            except (KeyError, TypeError, ValueError, FileNotFoundError) as error:
                self.get_logger().warning(f"Cannot use robot-soil state: {error}")

        def publish_reading(self):
            if self.latest_state is None or self.ey_values is None:
                return
            state = self.latest_state
            meta = {
                "day": self.day,
                "robot_position_m": state["robot_position_m"],
                "position_frame": state.get("position_frame"),
                "upper_moisture": state.get("upper_moisture"),
                "lower_moisture": state.get("lower_moisture"),
                "sample_count": len(self.ey_values),
                "time_unit": "ns",
                "signal": "Ey electric field (gprMax FDTD)",
                "trace_file": f"day_{self.day:03d}.csv",
                "soil_assumption": "uniform across the forest",
                "note": "Precomputed simulated radar trace; not a live sensor reading",
            }
            self.metadata_pub.publish(String(data=json.dumps(meta)))
            self.signal_pub.publish(Float64MultiArray(data=self.ey_values))
            self.time_pub.publish(Float64MultiArray(data=self.times))
            if self.day != self.logged_day:
                self.get_logger().info(
                    f"Published Day {self.day}: {len(self.ey_values)} FDTD samples"
                )
                self.logged_day = self.day

    rclpy.init()
    node = GPRPublisher()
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
    parser.add_argument(
        "--traces-dir", type=Path, default=DEFAULT_TRACES_DIR,
        help="Directory holding day_001.csv to day_014.csv",
    )
    parser.add_argument("--check", action="store_true", help="Validate CSVs without ROS 2")
    parser.add_argument("--period", type=float, default=2.0, help="ROS publish interval (s)")
    args = parser.parse_args()
    if args.check:
        check_traces(args.traces_dir)
    else:
        if args.period <= 0:
            parser.error("--period must be positive")
        run_ros(args.traces_dir, args.period)


if __name__ == "__main__":
    main()
