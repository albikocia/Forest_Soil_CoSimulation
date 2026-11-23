"""Experimental ROS 2 weather-driven *three-region* soil-state processor.

A new, separate data path for the Forest Soil Co-Simulation project:
    /forest_soil/weather                  std_msgs/String JSON (input)
    /forest_soil/weather_driven_regions   std_msgs/String JSON (output)

For each daily weather message, update independent west/center/east two-layer
hydrology states, using the SAME Layer, Weather, hydrology_step and zone
configuration as run_spatial_soil.py.

No modification to /forest_soil/state, /forest_soil/robot_soil_state,
/forest_soil/spatial_gpr/*, scenario files, or any existing FDTD outputs.
This does NOT create new gprMax waveforms or ingest real Gazebo weather.

In the forest_soil_cosim root, with the existing model available:
    python -m forest_soil_gpr.ros_weather_regions_processor --check --max-days 14
In a ROS 2 Jazzy container with /soil mounted, source ROS setup, preserve
PYTHONPATH, and run this module without --check to subscribe to weather.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import replace
from pathlib import Path

from forest_soil_gpr.model import Layer, Weather, dielectric_crim, hydrology_step

ROOT = Path(__file__).resolve().parent.parent
SCENARIO_DEFAULT = ROOT / "scenarios" / "example_forest.json"
ZONES_DEFAULT = ROOT / "scenarios" / "spatial_zones.json"
REFERENCE_DEFAULT = ROOT / "outputs" / "spatial_soil" / "zone_daily_summary.csv"
TOPIC_IN = "/forest_soil/weather"
TOPIC_OUT = "/forest_soil/weather_driven_regions"
ALLOWED_CHANGES = {
    "sand", "clay", "bulk_density_g_cm3", "particle_density_g_cm3",
    "moisture", "field_capacity", "wilting_point",
    "saturated_conductivity_mm_day",
}


def load_zones(path: Path) -> list[dict]:
    """Use the same ordered, adjacent x-region specification as the spatial model."""
    data = json.loads(path.read_text(encoding="utf-8"))
    zones = data.get("zones")
    if not isinstance(zones, list) or not zones:
        raise ValueError("Zone config must contain a nonempty 'zones' array")
    seen = set()
    previous_high = None
    for i, zone in enumerate(zones):
        ident = zone["id"]
        if not isinstance(ident, str) or not ident or ident in seen:
            raise ValueError("Invalid or duplicate soil region ID")
        seen.add(ident)
        low, high = zone["x_min_m"], zone["x_max_m"]
        if i == 0 and low is not None:
            raise ValueError("First zone must have no lower x bound")
        if i and low != previous_high:
            raise ValueError("Zones must be adjacent in x")
        if i < len(zones) - 1 and high is None:
            raise ValueError("Only final zone may have unbounded x maximum")
        if low is not None and (not isinstance(low, (int, float)) or not math.isfinite(low)):
            raise ValueError(f"Invalid minimum x for {ident}")
        if high is not None and (not isinstance(high, (int, float)) or not math.isfinite(high)):
            raise ValueError(f"Invalid maximum x for {ident}")
        if low is not None and high is not None and not low < high:
            raise ValueError(f"Invalid x interval for {ident}")
        changes = zone.get("topsoil_changes", {})
        if not isinstance(changes, dict) or set(changes) - ALLOWED_CHANGES:
            raise ValueError(f"Unsupported topsoil_changes for {ident}")
        previous_high = high
    if previous_high is not None:
        raise ValueError("Final zone must have no upper x bound")
    return zones


class RegionalWeatherSoilEngine:
    """Independent time-persistent two-layer water balances per soil region."""

    def __init__(self, scenario_path: Path, zones_path: Path):
        scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
        base = scenario["layers"]
        if len(base) != 2:
            raise ValueError("Expected exactly two soil layers")
        self.zones = load_zones(zones_path)
        self.layers = {}
        for zone in self.zones:
            layers = [Layer(**entry) for entry in base]
            layers[0] = replace(layers[0], **zone.get("topsoil_changes", {}))
            for layer in layers:
                layer.validate()
            self.layers[zone["id"]] = layers
        self.expected_day = 1

    def process(self, message: dict) -> dict:
        # Validate before changing any soil state.
        day = int(message["day"])
        rain = float(message["rain_mm"])
        et = float(message["potential_et_mm"])
        if day != self.expected_day:
            raise ValueError(f"Expected day {self.expected_day}; received day {day}")
        if any(not math.isfinite(x) or x < 0 for x in (rain, et)):
            raise ValueError("Rain and potential ET must be finite and nonnegative")

        fresh = {}
        rows = []
        for zone in self.zones:
            zid = zone["id"]
            updated, fluxes = hydrology_step(self.layers[zid], Weather(day, rain, et))
            upper, lower = updated
            if abs(fluxes["mass_balance_error_mm"]) > 1e-7:
                raise ArithmeticError(f"Soil mass balance not conserved for {zid}")
            fresh[zid] = updated
            rows.append({
                "zone_id": zid,
                "x_min_m": zone["x_min_m"],
                "x_max_m": zone["x_max_m"],
                "upper_moisture": upper.moisture,
                "lower_moisture": lower.moisture,
                "upper_sand": upper.sand,
                "upper_clay": upper.clay,
                "upper_bulk_density_g_cm3": upper.bulk_density_g_cm3,
                "upper_dielectric_preview": dielectric_crim(upper),
                "lower_dielectric_preview": dielectric_crim(lower),
                **fluxes,
            })
        self.layers = fresh
        self.expected_day += 1
        return {
            "day": day,
            "rain_mm": rain,
            "potential_et_mm": et,
            "regions": rows,
            "source": "synthetic_ros_weather_driven_regional_hydrology",
            "weather_source": message.get("source", "unknown"),
            "warning": "Synthetic water-balance output, not measured soil. No new gprMax FDTD simulations were run.",
        }


def read_reference(path: Path) -> dict[tuple[str, int], dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return {(r["zone_id"], int(r["day"])): r for r in csv.DictReader(stream)}


def offline_check(engine: RegionalWeatherSoilEngine, scenario_path: Path,
                  limit: int, reference_csv: Path | None):
    data = json.loads(scenario_path.read_text(encoding="utf-8"))
    messages = data["weather"]
    if limit > len(messages):
        raise ValueError(f"Requested {limit} days; scenario has only {len(messages)}")
    reference = read_reference(reference_csv) if reference_csv else None
    for event in messages[:limit]:
        result = engine.process(event)
        day = result["day"]
        for region in result["regions"]:
            zid = region["zone_id"]
            if reference is not None:
                key = (zid, day)
                if key not in reference:
                    raise ValueError(f"Missing baseline reference row for {key}")
                for field in ("upper_moisture", "lower_moisture"):
                    if not math.isclose(region[field], float(reference[key][field]),
                                        rel_tol=0, abs_tol=1e-9):
                        raise ValueError(f"Baseline mismatch: {key}, {field}")
            if day in (1, limit):
                print(f"Day {day:2} {zid:16} upper={region['upper_moisture']:.6f} "
                      f"lower={region['lower_moisture']:.6f} "
                      f"mass_error={region['mass_balance_error_mm']:.3g} mm")
    print(f"CHECK PASSED: {len(engine.zones)} regions x {limit} days = "
          f"{len(engine.zones) * limit} water-balance updates")
    if reference is not None:
        print("All calculated moisture values match the existing spatial CSV baseline")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, default=SCENARIO_DEFAULT)
    parser.add_argument("--zones", type=Path, default=ZONES_DEFAULT)
    parser.add_argument("--max-days", type=int, default=14)
    parser.add_argument("--check", action="store_true", help="Run offline, no ROS connections")
    parser.add_argument("--reference-csv", type=Path, default=None,
                        help="Optional baseline CSV to verify all moisture calculations")
    args = parser.parse_args()
    if args.max_days < 1:
        parser.error("--max-days must be positive")
    engine = RegionalWeatherSoilEngine(args.scenario, args.zones)
    if args.check:
        offline_check(engine, args.scenario, args.max_days, args.reference_csv)
        return

    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    class RegionalSoilNode(Node):
        def __init__(self):
            super().__init__("forest_soil_regional_weather_processor")
            self.count = 0
            self.done = False
            self.publisher = self.create_publisher(String, TOPIC_OUT, 10)
            self.subscription = self.create_subscription(String, TOPIC_IN, self.callback, 10)
            self.get_logger().info(f"Waiting for {TOPIC_IN}; output: {TOPIC_OUT}")

        def callback(self, message):
            if self.done:
                return
            try:
                result = engine.process(json.loads(message.data))
            except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
                self.get_logger().error(f"Rejected weather message: {exc}")
                return
            self.publisher.publish(String(data=json.dumps(result, allow_nan=False)))
            self.count += 1
            self.get_logger().info(
                f"Calculated Day {result['day']} for {len(result['regions'])} soil regions")
            if self.count >= args.max_days:
                self.done = True

    rclpy.init()
    node = None
    try:
        node = RegionalSoilNode()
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
