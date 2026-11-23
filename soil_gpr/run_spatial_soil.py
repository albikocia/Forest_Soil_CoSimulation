"""Run a SYNTHETIC spatial soil prototype using the existing forest soil model.

Run from forest_soil_cosim (alongside analyze_14_days.py):
    ..\\.venv\\Scripts\\python.exe run_spatial_soil.py

This produces 14 daily soil/hydrology states for each of three *illustrative*
regions in the Scout odometry x-axis. It does not change the existing results,
connect to Gazebo, or generate real region-specific gprMax receiver data.

Optionally, generate gprMax INPUT MODELS (.in files), not the FDTD outputs:
    ..\\.venv\\Scripts\\python.exe run_spatial_soil.py --make-gpr-inputs
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

from forest_soil_gpr.model import Layer, Weather, dielectric_crim, hydrology_step
from forest_soil_gpr.gprmax_io import generate_gprmax_input

ROOT = Path(__file__).resolve().parent
ALLOWED_TOPSOIL_CHANGES = {
    "sand", "clay", "bulk_density_g_cm3", "particle_density_g_cm3",
    "moisture", "field_capacity", "wilting_point",
    "saturated_conductivity_mm_day",
}
FIELDS = (
    "day", "zone_id", "x_min_m", "x_max_m", "rain_mm", "potential_et_mm",
    "upper_sand", "upper_clay", "upper_silt", "upper_bulk_density_g_cm3",
    "upper_moisture", "lower_moisture", "upper_dielectric_preview",
    "lower_dielectric_preview", "runoff_mm", "infiltration_mm", "actual_et_mm",
    "deep_drainage_mm", "mass_balance_error_mm",
)


def load_zones(path: Path) -> list[dict]:
    """Require a nonoverlapping x-partition covering the entire real line."""
    config = json.loads(path.read_text(encoding="utf-8"))
    zones = config.get("zones")
    if not isinstance(zones, list) or not zones:
        raise ValueError("Configuration must contain a nonempty 'zones' list")
    names = set()
    prev_max = None
    for i, zone in enumerate(zones):
        zid = zone["id"]
        if not isinstance(zid, str) or not zid or not all(c.isalnum() or c == "_" for c in zid):
            raise ValueError("Zone IDs must contain only letters, digits, underscores")
        if zid in names:
            raise ValueError(f"Duplicate zone ID: {zid}")
        names.add(zid)
        lo, hi = zone["x_min_m"], zone["x_max_m"]
        if lo is not None and (not isinstance(lo, (float, int)) or not math.isfinite(lo)):
            raise ValueError(f"Bad lower bound for {zid}")
        if hi is not None and (not isinstance(hi, (float, int)) or not math.isfinite(hi)):
            raise ValueError(f"Bad upper bound for {zid}")
        if i == 0 and lo is not None:
            raise ValueError("First zone must have unbounded x_min_m")
        if i > 0 and (lo is None or lo != prev_max):
            raise ValueError("Zones must be contiguous and sorted (no gaps/overlap)")
        if hi is not None and lo is not None and hi <= lo:
            raise ValueError(f"Invalid interval for {zid}")
        if i < len(zones) - 1 and hi is None:
            raise ValueError("Only the last zone can have unbounded x_max_m")
        changes = zone.get("topsoil_changes", {})
        if not isinstance(changes, dict) or changes.keys() - ALLOWED_TOPSOIL_CHANGES:
            raise ValueError(f"Unsupported topsoil changes for {zid}")
        prev_max = hi
    if zones[-1]["x_max_m"] is not None:
        raise ValueError("Last zone must have unbounded x_max_m")
    return zones


def region_at_x(x_m: float, zones: list[dict]) -> dict:
    if not math.isfinite(x_m):
        raise ValueError("Robot odometry x must be finite")
    for zone in zones:
        lo, hi = zone["x_min_m"], zone["x_max_m"]
        if (lo is None or x_m >= lo) and (hi is None or x_m < hi):
            return zone
    raise ValueError(f"No soil region for x={x_m}")


def simulate_zone(scenario: dict, zone: dict) -> list[tuple[dict, list[Layer]]]:
    layers = [Layer(**entry) for entry in scenario["layers"]]
    if len(layers) != 2:
        raise ValueError("Expected exactly two soil layers in original scenario")
    layers[0] = replace(layers[0], **zone.get("topsoil_changes", {}))
    for layer in layers:
        layer.validate()
    results = []
    for weather_config in scenario["weather"]:
        weather = Weather(**weather_config)
        layers, fluxes = hydrology_step(layers, weather)
        upper, lower = layers
        row = {
            "day": weather.day,
            "zone_id": zone["id"],
            "x_min_m": zone["x_min_m"] if zone["x_min_m"] is not None else "",
            "x_max_m": zone["x_max_m"] if zone["x_max_m"] is not None else "",
            "rain_mm": weather.rain_mm,
            "potential_et_mm": weather.potential_et_mm,
            "upper_sand": upper.sand,
            "upper_clay": upper.clay,
            "upper_silt": upper.silt,
            "upper_bulk_density_g_cm3": upper.bulk_density_g_cm3,
            "upper_moisture": upper.moisture,
            "lower_moisture": lower.moisture,
            "upper_dielectric_preview": dielectric_crim(upper),
            "lower_dielectric_preview": dielectric_crim(lower),
            "runoff_mm": fluxes["runoff_mm"],
            "infiltration_mm": fluxes["infiltration_mm"],
            "actual_et_mm": fluxes["actual_et_mm"],
            "deep_drainage_mm": fluxes["deep_drainage_mm"],
            "mass_balance_error_mm": fluxes["mass_balance_error_mm"],
        }
        results.append((row, layers[:]))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, default=ROOT / "scenarios" / "example_forest.json")
    parser.add_argument("--zones", type=Path, default=ROOT / "scenarios" / "spatial_zones.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "spatial_soil")
    parser.add_argument("--make-gpr-inputs", action="store_true", help="Write .in files only; no solver run")
    args = parser.parse_args()

    scenario = json.loads(args.scenario.read_text(encoding="utf-8"))
    zones = load_zones(args.zones)
    records = []
    for zone in zones:
        records.extend(simulate_zone(scenario, zone))

    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "zone_daily_summary.csv"
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(row for row, _ in records)
    print(f"Wrote {len(records)} synthetic zone-day rows to {destination}")
    for zone in zones:
        selected = [row for row, _ in records if row["zone_id"] == zone["id"]]
        print(f"  {zone['id']}: Day 1 upper moisture {selected[0]['upper_moisture']:.3f}, "
              f"Day {selected[-1]['day']} {selected[-1]['upper_moisture']:.3f}")
    print("Location examples: x=-3 ->", region_at_x(-3, zones)["id"],
          "; x=0 ->", region_at_x(0, zones)["id"],
          "; x=3 ->", region_at_x(3, zones)["id"])

    if args.make_gpr_inputs:
        input_dir = args.output / "gprmax_inputs"
        input_dir.mkdir(parents=True, exist_ok=True)
        for row, layers in records:
            filename = f"{row['zone_id']}_day_{int(row['day']):03d}.in"
            filepath = input_dir / filename
            generate_gprmax_input(layers, filepath, int(row["day"]))
            # Preserve generator semantics; clarify which local region the input represents.
            lines = filepath.read_text(encoding="utf-8").splitlines()
            lines[0] = f"#title: Synthetic {row['zone_id']} soil, day {int(row['day']):03d}"
            filepath.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Generated {len(records)} gprMax input models (.in) in {input_dir}")
        print("No gprMax FDTD simulations have been executed for these regions.")


if __name__ == "__main__":
    main()
