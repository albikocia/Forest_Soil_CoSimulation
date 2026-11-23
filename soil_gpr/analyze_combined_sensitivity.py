"""Compare all three controlled gprMax FDTD experiments on ONE reference.

Place in forest_soil_cosim beside the previous three sweep scripts, then run:

    python analyze_combined_sensitivity.py

Requires the existing genuine HDF5 outputs from:
    outputs/moisture_sweep/
    outputs/composition_sweep/
    outputs/compaction_sweep/

The common reference is 20% upper water, 50% upper sand, 20% upper clay,
1.35 g/cm3 upper bulk density and 24% lower water (original example).
It is loaded from composition_baseline.h5 and independently checked against
bulk_135.h5 before any cross-experiment comparisons are made.

The six moisture traces are re-compared to this shared 20% reference, not
to their original 10% moisture reference. No solver runs are triggered and
previous inputs, HDF5 results, or earlier figures are not modified.

Output metrics concern changes in total simulated receiver Ey, not isolated
subsurface reflections, soil-parameter inversion, or field accuracy.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

try:
    from run_moisture_sweep import UPPER_MOISTURES, _load_receiver
    from run_composition_sweep import SAND_LEVELS, CLAY_LEVELS
    from run_compaction_sweep import BULK_DENSITIES, case_id as density_id
except ImportError as exc:
    raise SystemExit(
        "Put analyze_combined_sensitivity.py beside run_moisture_sweep.py, "
        "run_composition_sweep.py and run_compaction_sweep.py."
    ) from exc


BASE_WATER = .20
BASE_SAND = .50
BASE_CLAY = .20
BASE_DENSITY = 1.35
BASELINE_TOLERANCE_RMS_FRACTION = 1e-4  # 0.01% of baseline signal RMS


@dataclass(frozen=True)
class Case:
    parameter: str
    case_id: str
    value: float
    reference_value: float
    unit: str
    source_file: str


def all_cases() -> list[Case]:
    cases = [
        Case("Moisture", f"moisture_{round(m * 100):02d}",
             m, BASE_WATER, "fraction",
             f"moisture_sweep/moisture_{round(m * 100):02d}.h5")
        for m in UPPER_MOISTURES
    ]
    for sand in SAND_LEVELS:
        identifier = (
            "baseline" if math.isclose(sand, BASE_SAND)
            else f"sand_{round(sand * 100):02d}"
        )
        cases.append(Case("Sand", f"sand_{round(sand * 100):02d}",
                          sand, BASE_SAND, "fraction",
                          f"composition_sweep/composition_{identifier}.h5"))
    for clay in CLAY_LEVELS:
        identifier = (
            "baseline" if math.isclose(clay, BASE_CLAY)
            else f"clay_{round(clay * 100):02d}"
        )
        cases.append(Case("Clay", f"clay_{round(clay * 100):02d}",
                          clay, BASE_CLAY, "fraction",
                          f"composition_sweep/composition_{identifier}.h5"))
    cases.extend(
        Case("Bulk density", density_id(density), density, BASE_DENSITY,
             "g/cm3", f"compaction_sweep/{density_id(density)}.h5")
        for density in BULK_DENSITIES
    )
    return cases


def _rms(data):
    import numpy as np

    return float(np.sqrt(np.mean(data ** 2)))


def _check_trace_timing(trace, dt, offset, reference, ref_dt, ref_offset, name):
    if (
        len(trace) != len(reference)
        or not math.isclose(dt, ref_dt, rel_tol=1e-8)
        or not math.isclose(offset, ref_offset, rel_tol=1e-8, abs_tol=1e-15)
    ):
        raise ValueError(
            f"{name}: samples or timing do not match the shared baseline. "
            "Do not compare traces with incompatible sampling."
        )


def analyze(project: Path) -> None:
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_root = project / "outputs"
    reference_path = output_root / "composition_sweep" / "composition_baseline.h5"
    check_path = output_root / "compaction_sweep" / "bulk_135.h5"
    for path in (reference_path, check_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Run both composition and compaction experiments first."
            )

    baseline, dt_ref, offset_ref = _load_receiver(reference_path)
    independent_reference, dt_check, offset_check = _load_receiver(check_path)
    _check_trace_timing(independent_reference, dt_check, offset_check,
                        baseline, dt_ref, offset_ref, check_path.name)
    baseline_rms = _rms(baseline)
    if baseline_rms <= 0:
        raise ValueError("The reference receiver signal has zero RMS: cannot normalize")
    mismatch_fraction = _rms(independent_reference - baseline) / baseline_rms
    if mismatch_fraction > BASELINE_TOLERANCE_RMS_FRACTION:
        raise ValueError(
            "Composition and compaction reference traces do not agree: "
            f"RMS discrepancy = {100 * mismatch_fraction:.5f}% of signal. "
            "Check that geometry, random seeds, soil settings and receiver "
            "definitions are identical before combining these experiments."
        )
    print("Common 20% reference verified in two independent sweep outputs: "
          f"RMS discrepancy {100 * mismatch_fraction:.6f}%.")

    cases = all_cases()
    traces: dict[str, np.ndarray] = {}
    for case in cases:
        path = output_root / case.source_file
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Keep all original *.h5 experiment files "
                "inside their respective outputs folders."
            )
        trace, dt, offset = _load_receiver(path)
        _check_trace_timing(trace, dt, offset, baseline, dt_ref, offset_ref, str(path))
        traces[case.case_id] = trace

    time_ns = (np.arange(len(baseline)) * dt_ref + offset_ref) * 1e9
    groups = ("Moisture", "Sand", "Clay", "Bulk density")
    rows = []
    for case in cases:
        difference = traces[case.case_id] - baseline
        rms_change = _rms(difference)
        peak_index = int(np.argmax(np.abs(difference)))
        rows.append({
            "parameter": case.parameter,
            "case_id": case.case_id,
            "parameter_value": case.value,
            "reference_value": case.reference_value,
            "parameter_units": case.unit,
            "relative_parameter_change_percent": (
                100 * (case.value / case.reference_value - 1)
            ),
            "baseline_receiver_Ey_RMS": baseline_rms,
            "rms_Ey_difference_from_common_reference": rms_change,
            "rms_difference_percent_of_common_reference": 100 * rms_change / baseline_rms,
            "peak_absolute_Ey_difference": float(np.max(np.abs(difference))),
            "peak_difference_time_ns": float(time_ns[peak_index]),
            "source_HDF5": case.source_file,
        })

    out = output_root / "combined_analysis"
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "combined_case_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Four small multiples: same 20% reference for all cases, clear units.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    labels = {
        "Moisture": "Upper volumetric water content (%)",
        "Sand": "Upper sand fraction (%)",
        "Clay": "Upper clay fraction (%)",
        "Bulk density": "Upper dry bulk density (g/cm³)",
    }
    for ax, parameter in zip(axes.flat, groups):
        subset = [row for row in rows if row["parameter"] == parameter]
        to_display = (lambda value: value if parameter == "Bulk density" else 100 * value)
        x = [to_display(row["parameter_value"]) for row in subset]
        y = [row["rms_difference_percent_of_common_reference"] for row in subset]
        ax.plot(x, y, "o-", linewidth=2)
        reference = subset[0]["reference_value"]
        ax.axvline(to_display(reference), color="gray", ls="--", alpha=.6)
        ax.set(xlabel=labels[parameter],
               ylabel="RMS difference / reference RMS (%)",
               title=f"{parameter} sensitivity (maximum {max(y):.1f}%)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.25)
    fig.suptitle("GPR receiver Ey sensitivity using one 20% moisture reference")
    fig.tight_layout()
    curves_path = out / "combined_sensitivity_curves.png"
    fig.savefig(curves_path, dpi=170)
    plt.close(fig)

    # A single global color scale makes the relative field magnitudes visible.
    difference_matrix = np.stack(
        [traces[case.case_id] - baseline for case in cases]
    )
    fig, ax = plt.subplots(figsize=(12, 9.0))
    scale = max(float(np.max(np.abs(difference_matrix))), 1e-12)
    heatmap = ax.imshow(
        difference_matrix, aspect="auto", origin="lower", interpolation="nearest",
        extent=[time_ns[0], time_ns[-1], 0, len(cases)],
        cmap="RdBu_r", vmin=-scale, vmax=scale,
    )
    ax.set_yticks([i + .5 for i in range(len(cases))], labels=[
        (f"{case.parameter}: {case.value:.2f} g/cm³" if case.parameter == "Bulk density"
         else f"{case.parameter}: {case.value:.0%}") for case in cases
    ])
    boundary = 0
    for parameter in groups[:-1]:
        boundary += sum(case.parameter == parameter for case in cases)
        ax.axhline(boundary, color="black", lw=.8)
    ax.set(xlabel="Receiver time (ns)", ylabel="Controlled parameter case",
           title="Receiver Ey differences from common reference (same color scale)")
    fig.colorbar(heatmap, ax=ax, label="Ey − shared reference (field units)")
    fig.tight_layout()
    heatmap_path = out / "combined_difference_heatmap.png"
    fig.savefig(heatmap_path, dpi=170)
    plt.close(fig)

    # Normalize the near-baseline finite-difference waveform derivative by
    # parameter baseline and by baseline signal RMS. This is dimensionless
    # but is still a local, finite-step, *simulation* sensitivity estimate.
    centered_pairs = (
        ("Moisture", .18, .22, BASE_WATER, "fraction"),
        ("Sand", .40, .60, BASE_SAND, "fraction"),
        ("Clay", .15, .25, BASE_CLAY, "fraction"),
        ("Bulk density", 1.25, 1.45, BASE_DENSITY, "g/cm3"),
    )
    case_index = {
        (case.parameter, round(case.value, 8)): case.case_id for case in cases
    }
    sensitivities = []
    for parameter, low, high, reference_value, unit in centered_pairs:
        low_id = case_index[(parameter, round(low, 8))]
        high_id = case_index[(parameter, round(high, 8))]
        derivative = (traces[high_id] - traces[low_id]) / (high - low)
        normalized = reference_value * _rms(derivative) / baseline_rms
        sensitivities.append({
            "parameter": parameter,
            "reference_value": reference_value,
            "lower_case_value": low,
            "upper_case_value": high,
            "units": unit,
            "relative_step_each_side_percent": 100 * (high - reference_value) / reference_value,
            "local_dimensionless_sensitivity": normalized,
            "definition": "(p0 / RMS(E0)) * RMS((E_high - E_low)/(p_high - p_low))",
        })

    local_path = out / "combined_local_sensitivity.csv"
    with local_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sensitivities[0]))
        writer.writeheader()
        writer.writerows(sensitivities)

    ordered_sens = sorted(sensitivities,
                          key=lambda x: x["local_dimensionless_sensitivity"],
                          reverse=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh([row["parameter"] for row in ordered_sens],
                   [row["local_dimensionless_sensitivity"] for row in ordered_sens])
    ax.invert_yaxis()
    ax.set(xlabel="Dimensionless local waveform sensitivity",
           title="Local GPR sensitivity near the shared reference")
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    for bar, row in zip(bars, ordered_sens):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                f"  {row['local_dimensionless_sensitivity']:.3f}", va="center")
    fig.tight_layout()
    local_fig_path = out / "combined_local_sensitivity.png"
    fig.savefig(local_fig_path, dpi=170)
    plt.close(fig)

    print("\nCombined sensitivity analysis completed.")
    print("Common reference: upper water 20%, sand 50%, clay 20%, "
          "bulk density 1.35 g/cm³; lower water 24%.")
    for file in (metrics_path, local_path, curves_path, heatmap_path, local_fig_path):
        print(f"Saved {file}")
    print("Caution: local derivative ranking depends on sampled steps. "
          "These are modeled total-field sensitivities, not measured detection accuracy.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path,
                        default=Path(__file__).resolve().parent,
                        help="Project root containing outputs/<experiment folders>")
    args = parser.parse_args()
    analyze(args.project_root.resolve())


if __name__ == "__main__":
    main()
