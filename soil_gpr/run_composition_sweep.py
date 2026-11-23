"""Experiment B: controlled upper-soil composition sweep with real gprMax FDTD.

Put this file NEXT TO run_moisture_sweep.py in the forest_soil_cosim root.

    python run_composition_sweep.py
    python run_composition_sweep.py --generate-only
    python run_composition_sweep.py --plot-only

Nine distinct simulations: a shared baseline, four sand variations, and four
clay variations. Upper moisture is fixed at 20%; lower soil moisture stays
at its scenario value (24% in the supplied example). Densities, geometry,
source/receiver, waveform and fractal random seeds are unchanged.

All generated input, HDF5 and plot files live in outputs/composition_sweep.
No previous experiment files are touched. "Silt" is the inferred remainder
1 - sand - clay; gprMax's Peplinski model takes sand and clay explicitly.

Output metrics describe changes in the TOTAL receiver Ey field, NOT isolated
soil reflections, soil identification accuracy, or measured field data.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    from run_moisture_sweep import _load_receiver, _validate_soil, build_input
except ImportError as exc:
    raise SystemExit(
        "Cannot import run_moisture_sweep.py. Place both scripts together "
        "in the forest_soil_cosim project root."
    ) from exc


UPPER_MOISTURE = 0.20
BASE_SAND = 0.50
BASE_CLAY = 0.20
SAND_LEVELS = (0.30, 0.40, 0.50, 0.60, 0.70)
CLAY_LEVELS = (0.10, 0.15, 0.20, 0.25, 0.30)


@dataclass(frozen=True)
class Case:
    case_id: str
    experiment: str
    sand: float
    clay: float


def get_cases() -> list[Case]:
    """Return unique runs, using one shared baseline for both sweeps."""
    cases = [Case("baseline", "baseline", BASE_SAND, BASE_CLAY)]
    cases.extend(
        Case(f"sand_{round(sand * 100):02d}", "sand", sand, BASE_CLAY)
        for sand in SAND_LEVELS if not math.isclose(sand, BASE_SAND)
    )
    cases.extend(
        Case(f"clay_{round(clay * 100):02d}", "clay", BASE_SAND, clay)
        for clay in CLAY_LEVELS if not math.isclose(clay, BASE_CLAY)
    )
    return cases


def generate_input(case: Case, upper: dict, lower: dict, folder: Path) -> Path:
    top = {**upper, "sand": case.sand, "clay": case.clay}
    _validate_soil(top, UPPER_MOISTURE)
    path = folder / f"composition_{case.case_id}.in"
    build_input(top, lower, UPPER_MOISTURE, path)
    # The shared generator describes a moisture sweep in its title. Here
    # the moisture is fixed and the model's varying parameter is texture.
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[0] = (
        f"#title: Composition {case.case_id}: "
        f"upper sand {case.sand:.0%}, clay {case.clay:.0%}, water {UPPER_MOISTURE:.0%}"
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def analyze_results(folder: Path, lower_moisture: float, upper_bulk: float) -> None:
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = get_cases()
    traces: dict[str, np.ndarray] = {}
    dt_ref = offset_ref = None
    for case in cases:
        path = folder / f"composition_{case.case_id}.h5"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. First run 'python run_composition_sweep.py'."
            )
        trace, dt, offset = _load_receiver(path)
        if dt_ref is None:
            dt_ref, offset_ref = dt, offset
        elif (
            len(trace) != len(traces["baseline"])
            or not math.isclose(dt, dt_ref, rel_tol=1e-8)
            or not math.isclose(offset, offset_ref, rel_tol=1e-8, abs_tol=1e-15)
        ):
            raise ValueError("Incompatible receiver traces: sampling times or lengths differ")
        traces[case.case_id] = trace

    times_ns = (np.arange(len(traces["baseline"])) * dt_ref + offset_ref) * 1e9
    reference = traces["baseline"]
    ref_rms = float(np.sqrt(np.mean(reference ** 2)))
    differences = {key: trace - reference for key, trace in traces.items()}

    rows = []
    for case in cases:
        delta = differences[case.case_id]
        peak = int(np.argmax(np.abs(delta)))
        rms = float(np.sqrt(np.mean(delta ** 2)))
        rows.append({
            "case_id": case.case_id,
            "experiment": case.experiment,
            "upper_sand_fraction": case.sand,
            "upper_clay_fraction": case.clay,
            "inferred_upper_silt_fraction": 1 - case.sand - case.clay,
            "upper_water_fraction_fixed": UPPER_MOISTURE,
            "lower_water_fraction_fixed": lower_moisture,
            "upper_bulk_density_g_cm3_fixed": upper_bulk,
            "rms_Ey_difference_from_baseline": rms,
            "rms_difference_percent_of_baseline": (
                100 * rms / ref_rms if ref_rms else float("nan")
            ),
            "peak_absolute_Ey_difference": float(np.max(np.abs(delta))),
            "peak_difference_time_ns": float(times_ns[peak]),
        })

    metric_path = folder / "composition_sweep_metrics.csv"
    with metric_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Compare the field waveforms within each controlled texture sweep.
    fig, axes = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
    for ax, levels, kind in (
        (axes[0], SAND_LEVELS, "sand"),
        (axes[1], CLAY_LEVELS, "clay"),
    ):
        for level in levels:
            case_id = (
                "baseline" if math.isclose(level, BASE_SAND if kind == "sand" else BASE_CLAY)
                else f"{kind}_{round(level * 100):02d}"
            )
            ax.plot(times_ns, traces[case_id], label=f"{kind.capitalize()} {level:.0%}")
        ax.set_ylabel("Receiver Ey (field units)")
        ax.set_title(
            "Varying sand; clay fixed at 20%" if kind == "sand"
            else "Varying clay; sand fixed at 50%"
        )
        ax.grid(alpha=.2)
        ax.legend(ncol=3, fontsize=9)
    axes[1].set_xlabel("Receiver time (ns)")
    fig.suptitle("Composition sensitivity: simulated GPR receiver traces")
    fig.tight_layout()
    signals_path = folder / "composition_sweep_signals.png"
    fig.savefig(signals_path, dpi=170)
    plt.close(fig)

    # Signed differences to the same baseline, one row per unique case.
    stack = np.stack([differences[case.case_id] for case in cases])
    fig, ax = plt.subplots(figsize=(10, 6))
    scale = max(float(np.max(np.abs(stack))), 1e-12)
    heatmap = ax.imshow(
        stack, origin="lower", interpolation="nearest", aspect="auto",
        extent=[times_ns[0], times_ns[-1], 0, len(cases)],
        cmap="RdBu_r", vmin=-scale, vmax=scale,
    )
    ax.set_yticks([i + .5 for i in range(len(cases))],
                  labels=[case.case_id for case in cases])
    ax.set(xlabel="Receiver time (ns)", ylabel="Composition case",
           title="Receiver field change relative to baseline (50% sand, 20% clay)")
    fig.colorbar(heatmap, ax=ax, label="Ey − baseline (field units)")
    fig.tight_layout()
    difference_path = folder / "composition_sweep_difference.png"
    fig.savefig(difference_path, dpi=170)
    plt.close(fig)

    metrics = {row["case_id"]: row for row in rows}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, levels, kind, baseline_level in (
        (axes[0], SAND_LEVELS, "sand", BASE_SAND),
        (axes[1], CLAY_LEVELS, "clay", BASE_CLAY),
    ):
        values = []
        for level in levels:
            case_id = (
                "baseline" if math.isclose(level, baseline_level)
                else f"{kind}_{round(level * 100):02d}"
            )
            values.append(metrics[case_id]["rms_Ey_difference_from_baseline"])
        ax.plot([100 * level for level in levels], values, "o-", linewidth=2)
        ax.axvline(100 * baseline_level, ls="--", color="gray", alpha=.5)
        ax.set_xlabel(f"Upper {kind} fraction (%)")
        ax.set_title("Clay fixed at 20%" if kind == "sand" else "Sand fixed at 50%")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("RMS(Ey − baseline) (field units)")
    fig.suptitle("Sensitivity of receiver Ey to upper-soil composition")
    fig.tight_layout()
    response_path = folder / "composition_sweep_response.png"
    fig.savefig(response_path, dpi=170)
    plt.close(fig)

    print("\nComposition sweep finished. Nine real FDTD receiver traces analyzed.")
    for path in (metric_path, signals_path, difference_path, response_path):
        print(f"Saved {path}")
    print("Interpretation: differences are in TOTAL receiver Ey, not isolated reflections.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--generate-only", action="store_true",
                       help="Create input files, but do not run the solver")
    modes.add_argument("--plot-only", action="store_true",
                       help="Analyze already-completed HDF5 outputs")
    parser.add_argument("--project-root", type=Path,
                        default=Path(__file__).resolve().parent,
                        help="Root containing scenarios and outputs")
    args = parser.parse_args()

    project = args.project_root.resolve()
    scenario = project / "scenarios" / "example_forest.json"
    if not scenario.is_file():
        parser.error(f"Missing {scenario}. Put both experiment scripts in project root.")
    layers = json.loads(scenario.read_text(encoding="utf-8"))["layers"]
    if len(layers) != 2:
        parser.error("Expected exactly two layers in the scenario")
    upper, lower = layers
    if not (math.isclose(float(upper["sand"]), BASE_SAND)
            and math.isclose(float(upper["clay"]), BASE_CLAY)):
        parser.error("This sweep expects the original upper-soil baseline: 50% sand, 20% clay")

    for case in get_cases():
        _validate_soil({**upper, "sand": case.sand, "clay": case.clay}, UPPER_MOISTURE)
    lower_moisture = float(lower["moisture"])
    _validate_soil(lower, lower_moisture)

    output_folder = project / "outputs" / "composition_sweep"
    output_folder.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        for index, case in enumerate(get_cases(), start=1):
            input_path = generate_input(case, upper, lower, output_folder)
            print(
                f"[{index}/9] {case.case_id}: sand {case.sand:.0%}, "
                f"clay {case.clay:.0%}, upper water {UPPER_MOISTURE:.0%}",
                flush=True,
            )
            if not args.generate_only:
                subprocess.run([sys.executable, "-m", "gprMax", str(input_path)], check=True)

    if args.generate_only:
        print("Generated 9 gprMax input files. No simulations were run.")
        return
    analyze_results(output_folder, lower_moisture,
                    float(upper["bulk_density_g_cm3"]))


if __name__ == "__main__":
    main()
