"""Main entry point for an independent soil / GPR co-simulation."""

import argparse
import csv
import json
from pathlib import Path

from .gprmax_io import generate_gprmax_input, run_gprmax
from .model import Layer, Weather, dielectric_crim, hydrology_step, preview_trace, water_mm


def load_scenario(path: Path) -> tuple[list[Layer], list[Weather]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    layers = [Layer(**layer) for layer in raw["layers"]]
    weather = [Weather(**day) for day in raw["weather"]]
    for layer in layers:
        layer.validate()
    if len(layers) != 2 or not weather:
        raise ValueError("Scenario must have two soil layers and >=1 weather day")
    if [w.day for w in weather] != list(range(1, len(weather) + 1)):
        raise ValueError("Weather days must be consecutive starting at 1")
    return layers, weather


def write_plot(rows: list[dict], out: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    days = [r["day"] for r in rows]
    axes[0].plot(days, [r["upper_moisture"] for r in rows], label="Topsoil water fraction")
    axes[0].plot(days, [r["lower_moisture"] for r in rows], label="Subsoil water fraction")
    axes[0].set_ylabel("Volumetric water content (m³/m³)")
    axes[0].legend()
    axes[0].grid(alpha=.2)
    axes[1].plot(days, [r["upper_dielectric_preview"] for r in rows], label="Topsoil εr (CRIM preview)")
    axes[1].plot(days, [r["lower_dielectric_preview"] for r in rows], label="Subsoil εr (CRIM preview)")
    axes[1].set_ylabel("Approximate relative permittivity")
    axes[1].set_xlabel("Simulated day")
    axes[1].legend()
    axes[1].grid(alpha=.2)
    fig.suptitle("Illustrative forest soil water balance and dielectric properties")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return True


def simulate(config: Path, output: Path, gprmax_days: int, execute: bool) -> None:
    layers, weather = load_scenario(config)
    output.mkdir(parents=True, exist_ok=True)
    (output / "gprmax_inputs").mkdir(exist_ok=True)
    (output / "preview_traces").mkdir(exist_ok=True)
    rows = []
    initial_storage = sum(water_mm(layer) for layer in layers)
    for w in weather:
        layers, flux = hydrology_step(layers, w)
        upper, lower = layers
        row = {
            "day": w.day,
            "rain_mm": w.rain_mm,
            "potential_et_mm": w.potential_et_mm,
            "upper_moisture": round(upper.moisture, 6),
            "lower_moisture": round(lower.moisture, 6),
            "upper_dielectric_preview": round(dielectric_crim(upper), 5),
            "lower_dielectric_preview": round(dielectric_crim(lower), 5),
            **{k: round(v, 6) for k, v in flux.items()},
        }
        rows.append(row)
        times, amplitudes = preview_trace(layers)
        with (output / "preview_traces" / f"day_{w.day:03d}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time_ns", "normalized_amplitude_preview_NOT_FDTD"])
            writer.writerows((round(t, 5), round(v, 8)) for t, v in zip(times, amplitudes))
        model = generate_gprmax_input(
            layers, output / "gprmax_inputs" / f"soil_day_{w.day:03d}.in", w.day
        )
        if execute and w.day <= gprmax_days:
            print(f"Running actual gprMax FDTD for day {w.day}: {model}", flush=True)
            run_gprmax(model)

    with (output / "daily_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_plot(rows, output / "moisture_and_dielectric.png")
    (output / "run_metadata.json").write_text(json.dumps({
        "scenario": str(config),
        "days": len(rows),
        "initial_storage_mm": initial_storage,
        "final_storage_mm": rows[-1]["storage_mm"],
        "gprmax_executed_days": min(gprmax_days, len(rows)) if execute else 0,
        "note": "CSV preview traces use idealized Fresnel pulses, not gprMax FDTD. "
                "gprMax .in models use its documented Peplinski soil mixing model."
    }, indent=2), encoding="utf-8")
    print(f"Completed {len(rows)} simulated days. Results: {output.resolve()}")
    if not execute:
        print("Actual gprMax not run; run with --run-gprmax --gprmax-days N after installation.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, default=Path("scenarios/example_forest.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/example"))
    parser.add_argument("--run-gprmax", action="store_true", help="Actually run FDTD for selected days")
    parser.add_argument("--gprmax-days", type=int, default=1, help="Max number of FDTD days (default 1)")
    args = parser.parse_args()
    if args.gprmax_days < 1:
        parser.error("--gprmax-days must be positive")
    simulate(args.scenario, args.output, args.gprmax_days, args.run_gprmax)


if __name__ == "__main__":
    main()
