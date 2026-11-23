"""Experiment C: controlled bulk-density sweep with genuine gprMax FDTD.

Place beside run_moisture_sweep.py in the forest_soil_cosim project root.

    python run_compaction_sweep.py
    python run_compaction_sweep.py --generate-only
    python run_compaction_sweep.py --plot-only

Seven upper-layer dry bulk densities are compared with the original
1.35 g/cm^3 reference. Upper water content is fixed at 20% by volume;
lower water content is unchanged from scenarios/example_forest.json.
Composition, lower-layer density, antennas, waveform, mesh and fractal
random seeds are held constant. Results go to outputs/compaction_sweep.

Dry bulk density is used as a compaction PROXY, not a measured mechanical
compaction process. Receiver Ey is the total simulated field; the metrics
are not direct field measurements or isolated reflections.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

try:
    from run_moisture_sweep import _load_receiver, _validate_soil, build_input
except ImportError as exc:
    raise SystemExit(
        "run_moisture_sweep.py was not found. Put both scripts in the same "
        "forest_soil_cosim project folder."
    ) from exc


UPPER_MOISTURE = 0.20
BASE_BULK_DENSITY = 1.35  # g/cm^3, from the supplied example scenario
BULK_DENSITIES = (1.05, 1.15, 1.25, 1.35, 1.45, 1.55, 1.65)


def case_id(bulk_density: float) -> str:
    return f"bulk_{round(100 * bulk_density):03d}"


def generate_input(bulk_density: float, upper: dict, lower: dict, folder: Path) -> Path:
    changed_upper = {**upper, "bulk_density_g_cm3": bulk_density}
    _validate_soil(changed_upper, UPPER_MOISTURE)
    output = folder / f"{case_id(bulk_density)}.in"
    build_input(changed_upper, lower, UPPER_MOISTURE, output)
    # Replace the title inherited from the reusable moisture-sweep generator.
    lines = output.read_text(encoding="utf-8").splitlines()
    lines[0] = (
        f"#title: Upper soil dry bulk density {bulk_density:.2f} g/cm3 "
        f"at fixed {UPPER_MOISTURE:.0%} volumetric water"
    )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def analyze_results(folder: Path, upper: dict, lower: dict) -> None:
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    traces: dict[float, np.ndarray] = {}
    dt_ref = offset_ref = None
    # Load the baseline first, even though its density is mid-way in the sweep.
    order = (BASE_BULK_DENSITY,) + tuple(
        density for density in BULK_DENSITIES
        if not math.isclose(density, BASE_BULK_DENSITY)
    )
    for density in order:
        file = folder / f"{case_id(density)}.h5"
        if not file.is_file():
            raise FileNotFoundError(
                f"Missing {file}. Run 'python run_compaction_sweep.py' first."
            )
        trace, dt, offset = _load_receiver(file)
        if dt_ref is None:
            dt_ref, offset_ref = dt, offset
        elif (
            len(trace) != len(traces[BASE_BULK_DENSITY])
            or not math.isclose(dt, dt_ref, rel_tol=1e-8)
            or not math.isclose(offset, offset_ref, rel_tol=1e-8, abs_tol=1e-15)
        ):
            raise ValueError("Receiver traces have different lengths or sample timings")
        traces[density] = trace

    time_ns = (np.arange(len(traces[BASE_BULK_DENSITY])) * dt_ref + offset_ref) * 1e9
    baseline = traces[BASE_BULK_DENSITY]
    baseline_rms = float(np.sqrt(np.mean(baseline ** 2)))
    deltas = {density: traces[density] - baseline for density in BULK_DENSITIES}
    particle_density = float(upper["particle_density_g_cm3"])
    rows = []
    for density in BULK_DENSITIES:
        delta = deltas[density]
        peak_index = int(np.argmax(np.abs(delta)))
        rms_diff = float(np.sqrt(np.mean(delta ** 2)))
        rows.append({
            "case_id": case_id(density),
            "upper_bulk_density_g_cm3": density,
            "upper_porosity_calculated_fraction": 1 - density / particle_density,
            "upper_particle_density_g_cm3_fixed": particle_density,
            "upper_sand_fraction_fixed": float(upper["sand"]),
            "upper_clay_fraction_fixed": float(upper["clay"]),
            "upper_water_fraction_fixed": UPPER_MOISTURE,
            "lower_bulk_density_g_cm3_fixed": float(lower["bulk_density_g_cm3"]),
            "lower_water_fraction_fixed": float(lower["moisture"]),
            "rms_Ey_difference_from_1p35_reference": rms_diff,
            "rms_difference_percent_of_reference": (
                100 * rms_diff / baseline_rms if baseline_rms else float("nan")
            ),
            "peak_absolute_Ey_difference": float(np.max(np.abs(delta))),
            "peak_difference_time_ns": float(time_ns[peak_index]),
        })

    metrics_file = folder / "compaction_sweep_metrics.csv"
    with metrics_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for density in BULK_DENSITIES:
        ax.plot(time_ns, traces[density], label=f"{density:.2f} g/cm³", alpha=.85)
    ax.set(xlabel="Receiver time (ns)", ylabel="Receiver Ey (field units)",
           title="Controlled GPR simulation: upper-soil bulk-density sweep")
    ax.grid(alpha=.2)
    ax.legend(title="Upper bulk density", ncol=2)
    fig.tight_layout()
    signals_file = folder / "compaction_sweep_signals.png"
    fig.savefig(signals_file, dpi=170)
    plt.close(fig)

    matrix = np.stack([deltas[density] for density in BULK_DENSITIES])
    fig, ax = plt.subplots(figsize=(10, 5.5))
    scale = max(float(np.max(np.abs(matrix))), 1e-12)
    heatmap = ax.imshow(
        matrix, origin="lower", aspect="auto", interpolation="nearest",
        extent=[time_ns[0], time_ns[-1], 0, len(BULK_DENSITIES)],
        cmap="RdBu_r", vmin=-scale, vmax=scale,
    )
    ax.set_yticks([i + .5 for i in range(len(BULK_DENSITIES))],
                  labels=[f"{density:.2f}" for density in BULK_DENSITIES])
    ax.set(xlabel="Receiver time (ns)", ylabel="Upper bulk density (g/cm³)",
           title="Receiver Ey change relative to 1.35 g/cm³ baseline")
    fig.colorbar(heatmap, ax=ax, label="Ey − baseline (field units)")
    fig.tight_layout()
    difference_file = folder / "compaction_sweep_difference.png"
    fig.savefig(difference_file, dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(BULK_DENSITIES,
            [row["rms_Ey_difference_from_1p35_reference"] for row in rows],
            "o-", linewidth=2)
    ax.axvline(BASE_BULK_DENSITY, ls="--", color="gray", alpha=.6,
               label="Reference 1.35 g/cm³")
    ax.set(xlabel="Upper-soil dry bulk density (g/cm³)",
           ylabel="RMS(Ey − baseline) (field units)",
           title="Sensitivity of simulated GPR receiver field to soil bulk density")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    response_file = folder / "compaction_sweep_response.png"
    fig.savefig(response_file, dpi=170)
    plt.close(fig)

    print("\nBulk-density sensitivity sweep completed: 7 receiver traces analyzed.")
    for file in (metrics_file, signals_file, difference_file, response_file):
        print(f"Saved {file}")
    print("These are simulated TOTAL Ey field differences, not measured compaction.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--generate-only", action="store_true",
                       help="Write input files without running gprMax")
    modes.add_argument("--plot-only", action="store_true",
                       help="Analyze already generated gprMax HDF5 data")
    parser.add_argument("--project-root", type=Path,
                        default=Path(__file__).resolve().parent,
                        help="Project directory containing scenarios and outputs")
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    scenario_path = project_root / "scenarios" / "example_forest.json"
    if not scenario_path.is_file():
        parser.error(f"Missing {scenario_path}. Put this script in your project root.")
    layers = json.loads(scenario_path.read_text(encoding="utf-8"))["layers"]
    if len(layers) != 2:
        parser.error("Expected exactly two layers in the example scenario")
    upper, lower = layers
    if not math.isclose(float(upper["bulk_density_g_cm3"]), BASE_BULK_DENSITY):
        parser.error("Reference upper bulk density should be 1.35 g/cm3 in the scenario")

    for density in BULK_DENSITIES:
        _validate_soil({**upper, "bulk_density_g_cm3": density}, UPPER_MOISTURE)
    _validate_soil(lower, float(lower["moisture"]))

    folder = project_root / "outputs" / "compaction_sweep"
    folder.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        for index, density in enumerate(BULK_DENSITIES, start=1):
            model_path = generate_input(density, upper, lower, folder)
            print(f"[{index}/{len(BULK_DENSITIES)}] Upper bulk density "
                  f"{density:.2f} g/cm³, moisture {UPPER_MOISTURE:.0%}", flush=True)
            if not args.generate_only:
                subprocess.run([sys.executable, "-m", "gprMax", str(model_path)],
                               check=True)

    if args.generate_only:
        print("Generated 7 input files; no electromagnetic simulations run.")
        return
    analyze_results(folder, upper, lower)


if __name__ == "__main__":
    main()
