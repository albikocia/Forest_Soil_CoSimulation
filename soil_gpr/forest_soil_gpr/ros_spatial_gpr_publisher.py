"""Spatial GPR replay for the Forest Soil Co-Simulation prototype.

Workflow (from the forest_soil_cosim root):
    ..\\.venv\\Scripts\\python.exe -m forest_soil_gpr.ros_spatial_gpr_publisher --prepare --check
    ..\\.venv\\Scripts\\python.exe -m forest_soil_gpr.ros_spatial_gpr_publisher --demo --x-m -3 --day 1

Then run inside the existing ROS 2 Jazzy Docker setup (with /soil mounted):
    python3 -m forest_soil_gpr.ros_spatial_gpr_publisher

The ROS node listens to /forest_soil/robot_soil_state (std_msgs/String JSON),
chooses a synthetic soil region from the robot's odometry x-coordinate and
selects that region's precomputed gprMax FDTD Ey waveform for the given day.

Independent ROS topics prevent clashing with the earlier uniform-soil publisher:
    /forest_soil/spatial_gpr/metadata  (std_msgs/String, JSON)
    /forest_soil/spatial_gpr/ey        (std_msgs/Float64MultiArray)
    /forest_soil/spatial_gpr/time_ns   (std_msgs/Float64MultiArray)

This does not modify the original HDF5 data or the original ROS 2 publisher.
These are synthetic local soil profiles, not a physical GPR sensor mounted
on the robot and not a spatially continuous electromagnetic simulation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ZONE_CONFIG = ROOT / "scenarios" / "spatial_zones.json"
DEFAULT_SUMMARY = ROOT / "outputs" / "spatial_soil" / "zone_daily_summary.csv"
DEFAULT_HDF5 = ROOT / "outputs" / "spatial_soil" / "gprmax_inputs"
DEFAULT_CSV = ROOT / "outputs" / "spatial_soil" / "fdtd_traces"
DAYS = tuple(range(1, 15))


def load_zones(config_path: Path):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    zones = config.get("zones")
    if not isinstance(zones, list) or not zones:
        raise ValueError("The zone configuration needs a nonempty zones list")
    ids = set()
    previous_hi = None
    for index, zone in enumerate(zones):
        zid = zone["id"]
        if not isinstance(zid, str) or not zid or zid in ids:
            raise ValueError("Duplicate or invalid soil region ID")
        ids.add(zid)
        lo, hi = zone["x_min_m"], zone["x_max_m"]
        for value in (lo, hi):
            if value is not None and (not isinstance(value, (int, float)) or
                                      not math.isfinite(value)):
                raise ValueError(f"Invalid region bound for {zid}")
        if index == 0 and lo is not None:
            raise ValueError("First region must begin at negative infinity")
        if index > 0 and lo != previous_hi:
            raise ValueError("Zones must be adjacent and sorted")
        if lo is not None and hi is not None and lo >= hi:
            raise ValueError(f"Invalid region interval for {zid}")
        if index < len(zones) - 1 and hi is None:
            raise ValueError("Only last region can be unbounded to the right")
        previous_hi = hi
    if previous_hi is not None:
        raise ValueError("Last region must continue to positive infinity")
    return config, zones


def region_at_x(x, zones):
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("Robot x-coordinate must be finite")
    for zone in zones:
        lo, hi = zone["x_min_m"], zone["x_max_m"]
        if (lo is None or x >= lo) and (hi is None or x < hi):
            return zone
    raise ValueError(f"No matching region for robot x={x}")


def load_daily_summary(path, zones):
    expected = {(z["id"], day) for z in zones for day in DAYS}
    rows = {}
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            key = (row["zone_id"], int(row["day"]))
            if key in rows:
                raise ValueError(f"Duplicate soil state: {key}")
            for field in ("upper_moisture", "lower_moisture"):
                moisture = float(row[field])
                if not math.isfinite(moisture) or not 0 <= moisture <= 1:
                    raise ValueError(f"Invalid {field} for {key}")
                row[field] = moisture
            rows[key] = row
    missing = expected - rows.keys()
    extra = rows.keys() - expected
    if missing or extra:
        raise ValueError(f"Soil summary keys differ from expected: missing={missing}, extra={extra}")
    return rows


def trace_path(traces_dir, zone_id, day):
    return traces_dir / f"{zone_id}_day_{day:03d}.csv"


def read_trace(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing regional FDTD CSV: {path}")
    times, fields = [], []
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"time_ns", "Ey_field"}.issubset(reader.fieldnames):
            raise ValueError(f"CSV columns must include time_ns,Ey_field: {path}")
        for row in reader:
            t, value = float(row["time_ns"]), float(row["Ey_field"])
            if not math.isfinite(t) or not math.isfinite(value):
                raise ValueError(f"Nonfinite field or time in {path}")
            if times and t <= times[-1]:
                raise ValueError(f"Time samples must increase in {path}")
            times.append(t)
            fields.append(value)
    if not fields:
        raise ValueError(f"Empty radar waveform in {path}")
    return times, fields


def prepare(hdf5_dir, traces_dir, zones):
    """Export 42 genuine regional HDF5 traces; h5py only needed on Windows."""
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("Install h5py in the Windows project venv for --prepare") from exc
    traces_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for zone in zones:
        for day in DAYS:
            source = hdf5_dir / f"{zone['id']}_day_{day:03d}.h5"
            destination = trace_path(traces_dir, zone["id"], day)
            if not source.is_file():
                raise FileNotFoundError(f"Missing gprMax HDF5 file: {source}")
            # Always read the HDF5, but leave already exported CSVs untouched.
            with h5py.File(source, "r") as handle:
                if "rxs/rx1/Ey" not in handle:
                    raise ValueError(f"Missing rxs/rx1/Ey in {source}")
                ds = handle["rxs/rx1/Ey"]
                if ds.ndim != 1 or not len(ds):
                    raise ValueError(f"Unexpected dataset shape in {source}")
                dt = float(ds.attrs.get("SampleInterval", handle.attrs.get("dt", 0)))
                offset = float(ds.attrs.get("TimeSampleOffset", 0))
                if not math.isfinite(dt) or dt <= 0 or not math.isfinite(offset):
                    raise ValueError(f"Invalid timing metadata in {source}")
                if destination.exists():
                    continue
                with destination.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["time_ns", "Ey_field"])
                    for i, ey in enumerate(ds):
                        ey = float(ey)
                        if not math.isfinite(ey):
                            raise ValueError(f"Nonfinite sample in {source}")
                        writer.writerow([repr((offset + i * dt) * 1e9), repr(ey)])
            count += 1
    print(f"Prepared {count} new regional GPR CSV files in {traces_dir}")
    print("Existing CSVs and original HDF5 results were not overwritten.")


def check(traces_dir, zones, daily_states):
    reference_times = None
    counts = set()
    for zone in zones:
        for day in DAYS:
            key = (zone["id"], day)
            if key not in daily_states:
                raise ValueError(f"Missing regional soil state: {key}")
            times, fields = read_trace(trace_path(traces_dir, *key))
            counts.add(len(fields))
            if reference_times is None:
                reference_times = times
            elif len(times) != len(reference_times) or any(
                not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-8)
                for a, b in zip(times, reference_times)
            ):
                raise ValueError(f"Mismatch in time axis for {key}")
    print(f"Success: {len(zones) * len(DAYS)} regional waveforms validated; sample counts: {sorted(counts)}")
    print("Days: 1–14; all field values finite; time samples strictly increasing")


def demo(traces_dir, zones, states, x, day):
    if day not in DAYS:
        raise ValueError("Day must be in 1..14")
    zone = region_at_x(x, zones)
    zid = zone["id"]
    path = trace_path(traces_dir, zid, day)
    times, values = read_trace(path)
    state = states[(zid, day)]
    print(f"Robot x={x:g} m -> region={zid}, day={day}")
    print(f"Regional upper moisture={state['upper_moisture']:.4f}, lower moisture={state['lower_moisture']:.4f}")
    print(f"Selected {path.name}: samples={len(values)}, receiver time={times[0]:.5f}..{times[-1]:.5f} ns")
    print(f"Ey range: {min(values):.6g} .. {max(values):.6g} (gprMax field units)")


def run_ros(traces_dir, zone_config, zones, daily_states, period):
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String, Float64MultiArray

    expected_frame = zone_config.get("coordinate_frame")

    class SpatialGprPublisher(Node):
        def __init__(self):
            super().__init__("forest_soil_spatial_gpr_publisher")
            self.current_key = None
            self.latest_state = None
            self.waveform = None
            self.time_axis = None
            self.zone = None
            self.create_subscription(String, "/forest_soil/robot_soil_state", self.on_robot_soil, 10)
            self.ey_pub = self.create_publisher(Float64MultiArray, "/forest_soil/spatial_gpr/ey", 10)
            self.time_pub = self.create_publisher(Float64MultiArray, "/forest_soil/spatial_gpr/time_ns", 10)
            self.meta_pub = self.create_publisher(String, "/forest_soil/spatial_gpr/metadata", 10)
            self.create_timer(period, self.publish)
            self.get_logger().info("Spatial GPR ready; waiting for /forest_soil/robot_soil_state")

        def on_robot_soil(self, message):
            try:
                state = json.loads(message.data)
                frame = state.get("position_frame")
                if frame and expected_frame and frame != expected_frame:
                    raise ValueError(f"Position frame {frame!r} differs from zone frame {expected_frame!r}")
                day = int(state["day"])
                if day not in DAYS:
                    raise ValueError(f"Day {day} is out of range")
                coords = state["robot_position_m"]
                x = float(coords["x"])
                if any(not math.isfinite(float(coords[axis])) for axis in ("x", "y", "z")):
                    raise ValueError("Nonfinite robot position")
                zone = region_at_x(x, zones)
                key = (zone["id"], day)
                if key != self.current_key:
                    new_times, new_field = read_trace(trace_path(traces_dir, *key))
                    self.time_axis, self.waveform = new_times, new_field
                    self.current_key = key
                    self.zone = zone
                    self.get_logger().info(
                        f"Selected {zone['id']} Day {day}: {len(new_field)} genuine gprMax FDTD samples"
                    )
                self.latest_state = state
            except (TypeError, KeyError, ValueError, FileNotFoundError) as exc:
                self.get_logger().warning(f"Cannot process robot/soil data: {exc}")

        def publish(self):
            if self.latest_state is None or self.current_key is None:
                return
            zid, day = self.current_key
            state = self.latest_state
            soil = daily_states[(zid, day)]
            metadata = {
                "zone_id": zid,
                "day": day,
                "robot_position_m": state["robot_position_m"],
                "position_frame": state.get("position_frame", expected_frame),
                "zone_x_min_m": self.zone["x_min_m"],
                "zone_x_max_m": self.zone["x_max_m"],
                "upper_moisture": soil["upper_moisture"],
                "lower_moisture": soil["lower_moisture"],
                "sample_count": len(self.waveform),
                "trace_file": trace_path(traces_dir, zid, day).name,
                "signal": "gprMax FDTD receiver Ey (precomputed)",
                "time_unit": "ns",
                "spatial_model": "synthetic x-zones in odometry frame; no y dependence",
                "warning": "Not a measured sensor reading; GPR model is a local soil simulation",
            }
            self.meta_pub.publish(String(data=json.dumps(metadata)))
            self.ey_pub.publish(Float64MultiArray(data=self.waveform))
            self.time_pub.publish(Float64MultiArray(data=self.time_axis))

    rclpy.init()
    node = SpatialGprPublisher()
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
    parser.add_argument("--hdf5-dir", type=Path, default=DEFAULT_HDF5)
    parser.add_argument("--traces-dir", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--prepare", action="store_true", help="Export 42 HDF5 files to CSV (Windows venv)")
    parser.add_argument("--check", action="store_true", help="Validate 42 regional CSV files (no ROS needed)")
    parser.add_argument("--demo", action="store_true", help="Select one region/day offline")
    parser.add_argument("--x-m", type=float, default=0.0, help="Robot's x-position for --demo")
    parser.add_argument("--day", type=int, default=1, help="Simulated day for --demo")
    parser.add_argument("--period", type=float, default=2.0, help="ROS publishing period in seconds")
    args = parser.parse_args()
    config, zones = load_zones(args.zones)
    daily_states = load_daily_summary(args.summary, zones)
    if args.prepare:
        prepare(args.hdf5_dir, args.traces_dir, zones)
    if args.check:
        check(args.traces_dir, zones, daily_states)
    if args.demo:
        demo(args.traces_dir, zones, daily_states, args.x_m, args.day)
    if not (args.prepare or args.check or args.demo):
        if not math.isfinite(args.period) or args.period <= 0:
            parser.error("--period must be a positive number")
        run_ros(args.traces_dir, config, zones, daily_states, args.period)


if __name__ == "__main__":
    main()
