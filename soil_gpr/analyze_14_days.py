"""Quantify changes in real gprMax receiver traces over the soil simulation.

Place this file beside the project's ``outputs`` and ``forest_soil_gpr`` folders.
From an activated PyCharm virtual environment, run:

    python analyze_14_days.py

Requires numpy, h5py, and matplotlib (already installed with gprMax).
Uses actual gprMax .h5 outputs, not the project's illustrative radar previews.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path


def check_model_comparability(input_dir: Path, days: list[int]) -> list[str]:
    """Check whether each day's antenna, domain, and texture seeds are fixed."""
    warnings: list[str] = []
    reference: tuple[str, ...] | None = None
    for day in days:
        path = input_dir / f"soil_day_{day:03d}.in"
        if not path.is_file():
            warnings.append(f"Missing input model {path.name}; cannot verify its setup.")
            continue
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
        fixed = tuple(
            line for line in lines if line.startswith((
                "#domain:", "#dx_dy_dz:", "#time_window:",
                "#waveform:", "#hertzian_dipole:", "#rx:", "#fractal_box:",
            ))
        )
        if reference is not None and fixed != reference:
            warnings.append(
                f"Day {day}: antenna/geometry/texture settings differ from the first model; "
                "moisture is not the only controlled change."
            )
        if reference is None:
            reference = fixed

        boxes = [line for line in lines if line.startswith("#fractal_box:")]
        for line in boxes:
            # Official gprMax hash syntax: ten floats, material count, mixing ID,
            # fractal-box ID, then optional integer seed.
            fields = line.partition(":")[2].split()
            if len(fields) < 14 or not re.fullmatch(r"[+-]?\d+", fields[13]):
                warnings.append(
                    f"Day {day}: fractal box has no explicit seed. Its random "
                    "texture may change between runs, confounding comparisons."
                )
                break
        if not boxes:
            warnings.append(f"Day {day}: no fractal box found; check the input model.")
    return warnings


def read_h5_trace(path: Path, component: str):
    """Read one actual receiver field and its physical time axis (gprMax v4)."""
    import h5py
    import numpy as np

    with h5py.File(path, "r") as output:
        dataset_path = f"rxs/rx1/{component}"
        if dataset_path not in output:
            raise ValueError(f"{path.name}: missing {dataset_path}")
        dataset = output[dataset_path]
        trace = np.asarray(dataset[...], dtype=float)
        if trace.ndim != 1 or trace.size == 0 or not np.isfinite(trace).all():
            raise ValueError(f"{path.name}: receiver trace is not a finite 1-D array")
        dt = float(dataset.attrs.get("SampleInterval", output.attrs["dt"]))
        offset = float(dataset.attrs.get("TimeSampleOffset", 0.0))
        if not (math.isfinite(dt) and dt > 0 and math.isfinite(offset)):
            raise ValueError(f"{path.name}: invalid timing metadata")
        return trace, dt, offset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root", type=Path, default=Path(__file__).resolve().parent,
        help="Project containing outputs/example (defaults to this script's folder)",
    )
    parser.add_argument("--component", default="Ey", help="Receiver field component")
    args = parser.parse_args()

    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = args.project_root / "outputs" / "example"
    input_dir = output_dir / "gprmax_inputs"
    csv_path = output_dir / "daily_summary.csv"
    if not csv_path.is_file():
        parser.error(f"Missing {csv_path}. Run python -m forest_soil_gpr first.")

    with csv_path.open(newline="", encoding="utf-8") as stream:
        moisture_rows = {int(row["day"]): row for row in csv.DictReader(stream)}

    files = sorted(input_dir.glob("soil_day_[0-9][0-9][0-9].h5"))
    if len(files) < 2:
        parser.error("Need at least two actual gprMax .h5 files; run --gprmax-days 14.")
    day_files = [(int(path.stem.rsplit("_", 1)[1]), path) for path in files]
    days = [day for day, _ in day_files]
    if 1 not in days:
        parser.error("Missing soil_day_001.h5; required as the baseline.")
    if any(day not in moisture_rows for day in days):
        parser.error("One or more gprMax days are missing from daily_summary.csv.")

    comparability_warnings = check_model_comparability(input_dir, days)
    traces = []
    reference_dt = None
    reference_offset = None
    reference_size = None
    for day, file in day_files:
        trace, dt, offset = read_h5_trace(file, args.component)
        if reference_size is None:
            reference_size, reference_dt, reference_offset = trace.size, dt, offset
        elif (
            trace.size != reference_size
            or not math.isclose(dt, reference_dt, rel_tol=1e-8)
            or not math.isclose(offset, reference_offset, rel_tol=1e-8, abs_tol=1e-15)
        ):
            raise ValueError(
                f"Day {day}: trace length or timing differs from Day 1; "
                "samples cannot be subtracted safely."
            )
        traces.append(trace)

    all_traces = np.stack(traces)
    baseline = all_traces[days.index(1)]
    difference = all_traces - baseline
    time_ns = (np.arange(reference_size) * reference_dt + reference_offset) * 1e9
    baseline_rms = float(np.sqrt(np.mean(baseline**2)))

    measurements = []
    for index, day in enumerate(days):
        delta = difference[index]
        peak_index = int(np.argmax(np.abs(delta)))
        rms = float(np.sqrt(np.mean(delta**2)))
        moisture = moisture_rows[day]
        measurements.append({
            "day": day,
            "upper_moisture_fraction": float(moisture["upper_moisture"]),
            "lower_moisture_fraction": float(moisture["lower_moisture"]),
            "rms_difference": rms,
            "peak_absolute_difference": float(np.max(np.abs(delta))),
            "peak_difference_time_ns": float(time_ns[peak_index]),
            "relative_rms_difference_percent": (
                100.0 * rms / baseline_rms if baseline_rms > 0 else float("nan")
            ),
        })

    metrics_file = output_dir / "fdtd_daily_metrics.csv"
    with metrics_file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(measurements[0]))
        writer.writeheader()
        writer.writerows(measurements)

    # 1. Common-mode-subtracted traces: visually resolves differences
    # hidden beneath the large absolute waveform.
    vmax = float(np.max(np.abs(difference)))
    if vmax == 0:
        vmax = 1.0
    fig, ax = plt.subplots(figsize=(10, 5.6))
    im = ax.imshow(
        difference, origin="lower", aspect="auto", interpolation="nearest",
        extent=[time_ns[0], time_ns[-1], days[0] - 0.5, days[-1] + 0.5],
        cmap="RdBu_r", vmin=-vmax, vmax=vmax,
    )
    ax.set_yticks(days)
    ax.set_xlabel("Receiver time (ns)")
    ax.set_ylabel("Simulated day")
    ax.set_title(f"Receiver {args.component}: difference from Day 1 (gprMax FDTD)")
    fig.colorbar(im, ax=ax, label=f"Day − baseline {args.component} (field units)")
    fig.tight_layout()
    heatmap_file = output_dir / "fdtd_difference_heatmap.png"
    fig.savefig(heatmap_file, dpi=170)
    plt.close(fig)

    # 2. Soil moisture and trace-difference metric against simulation day.
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax1.plot(days, [100 * m["upper_moisture_fraction"] for m in measurements],
             "o-", label="Upper soil")
    ax1.plot(days, [100 * m["lower_moisture_fraction"] for m in measurements],
             "s-", label="Lower soil")
    ax1.set_ylabel("Volumetric water content (%)")
    ax1.legend()
    ax1.grid(alpha=0.25)
    ax2.plot(days, [m["rms_difference"] for m in measurements], "o-", color="tab:red")
    ax2.set_ylabel(f"RMS({args.component} − Day 1) (field units)")
    ax2.set_xlabel("Simulated day")
    ax2.grid(alpha=0.25)
    ax2.set_xticks(days)
    fig.suptitle("Forest soil moisture and change in simulated radar receiver signal")
    fig.tight_layout()
    trend_file = output_dir / "fdtd_moisture_vs_signal_change.png"
    fig.savefig(trend_file, dpi=170)
    plt.close(fig)

    # 3. Comparison with the day having the largest full-trace change.
    biggest = max(range(len(days)), key=lambda i: measurements[i]["rms_difference"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax1.plot(time_ns, baseline, label="Day 1 reference", alpha=0.9)
    ax1.plot(time_ns, all_traces[biggest], label=f"Day {days[biggest]}", alpha=0.9)
    ax1.set_ylabel(f"{args.component} (field units)")
    ax1.legend()
    ax1.grid(alpha=0.25)
    ax2.plot(time_ns, difference[biggest], color="tab:red")
    ax2.axhline(0, color="black", linewidth=0.6)
    ax2.set_xlabel("Receiver time (ns)")
    ax2.set_ylabel("Signal difference")
    ax2.grid(alpha=0.25)
    fig.suptitle(f"Day {days[biggest]} versus Day 1: full field and subtracted field")
    fig.tight_layout()
    trace_file = output_dir / "fdtd_baseline_difference.png"
    fig.savefig(trace_file, dpi=170)
    plt.close(fig)

    print(f"Analyzed {len(days)} genuine gprMax HDF5 receiver traces: days {days}.")
    print(f"Saved {metrics_file}")
    print(f"Saved {heatmap_file}")
    print(f"Saved {trend_file}")
    print(f"Saved {trace_file}")
    if comparability_warnings:
        print("\nCAUTION — model comparability checks:")
        for warning in comparability_warnings:
            print(f"- {warning}")
    else:
        print("Geometry, antenna parameters and fractal seeds agree across input days.")
    print("Interpret differences as total receiver-field changes, NOT direct estimates "
          "of soil water content or isolated subsurface reflection amplitudes.")


if __name__ == "__main__":
    main()
