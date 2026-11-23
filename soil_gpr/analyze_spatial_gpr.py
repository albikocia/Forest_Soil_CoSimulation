"""Analyze 14 days of regional gprMax FDTD receiver Ey results.

Requires: numpy, h5py, matplotlib.
Run from anywhere; default paths are relative to this script's project folder:
  ..\\.venv\\Scripts\\python.exe analyze_spatial_gpr.py

This only reads the existing HDF5 results. It does NOT run gprMax or touch
older results. All new CSV/PNG output goes to outputs/spatial_soil/analysis.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ZONES = ("west_sandy", "center_reference", "east_clayey")
NICE_NAMES = {"west_sandy": "West — sandy", "center_reference": "Center — reference", "east_clayey": "East — clay-rich"}
DAYS_TO_PLOT = (1, 7, 14)


def get_trace(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing simulation result: {path}")
    with h5py.File(path, "r") as handle:
        if "rxs/rx1/Ey" not in handle:
            raise ValueError(f"Missing receiver Ey dataset in {path}")
        dataset = handle["rxs/rx1/Ey"]
        waveform = np.asarray(dataset[:], dtype=np.float64)
        dt_s = float(dataset.attrs.get("SampleInterval", handle.attrs.get("dt", 0)))
        t_offset_s = float(dataset.attrs.get("TimeSampleOffset", 0))
    if waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError(f"Invalid receiver Ey waveform: {path}")
    if not (math.isfinite(dt_s) and dt_s > 0 and math.isfinite(t_offset_s)):
        raise ValueError(f"Missing/invalid sample timing in {path}")
    t_ns = (t_offset_s + np.arange(waveform.size) * dt_s) * 1e9
    return t_ns, waveform


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--input-dir", type=Path, default=root / "outputs/spatial_soil/gprmax_inputs")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs/spatial_soil/analysis")
    args = parser.parse_args()

    # Validate everything before producing any plots or CSV reports.
    by_day = {}
    sample_count = None
    for day in range(1, 15):
        traces = {}
        for zone in ZONES:
            path = args.input_dir / f"{zone}_day_{day:03d}.h5"
            time_ns, ey = get_trace(path)
            if sample_count is None:
                sample_count = len(ey)
            if len(ey) != sample_count:
                raise ValueError(f"Inconsistent sample count in {path}")
            traces[zone] = (time_ns, ey)
        t_reference = traces["center_reference"][0]
        for zone, (t, _) in traces.items():
            if not np.allclose(t, t_reference, rtol=1e-9, atol=1e-9):
                raise ValueError(f"Time axis differs on Day {day}, region {zone}; cannot compare by sample")
        by_day[day] = traces

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for day, traces in by_day.items():
        center = traces["center_reference"][1]
        center_rms = math.sqrt(float(np.mean(center * center)))
        for zone in ZONES:
            ey = traces[zone][1]
            diff = ey - center
            rmse = math.sqrt(float(np.mean(diff * diff)))
            rows.append({
                "day": day,
                "zone_id": zone,
                "samples": len(ey),
                "signal_rms": f"{math.sqrt(float(np.mean(ey * ey))):.9g}",
                "rms_difference_from_center": f"{rmse:.9g}",
                "relative_rms_difference_percent": f"{100 * rmse / center_rms:.6f}" if center_rms else "",
                "peak_absolute_difference_from_center": f"{float(np.max(np.abs(diff))):.9g}",
            })

    csv_path = args.output_dir / "regional_gpr_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for day in DAYS_TO_PLOT:
        traces = by_day[day]
        fig, ax = plt.subplots(figsize=(11, 5))
        for zone in ZONES:
            t, ey = traces[zone]
            ax.plot(t, ey, linewidth=1.5, label=NICE_NAMES[zone])
        ax.set(title=f"gprMax FDTD receiver Ey — Day {day:02d} (three soil regions)",
               xlabel="Receiver time (ns)", ylabel="Ey (gprMax field units)")
        ax.legend(loc="best")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(args.output_dir / f"regional_gpr_day_{day:03d}.png", dpi=170)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for zone in ("west_sandy", "east_clayey"):
        x = [int(r["day"]) for r in rows if r["zone_id"] == zone]
        y = [float(r["rms_difference_from_center"]) for r in rows if r["zone_id"] == zone]
        ax.plot(x, y, marker="o", label=NICE_NAMES[zone])
    ax.set(title="Difference from reference-soil GPR waveform over 14 days",
           xlabel="Simulated day", ylabel="RMS difference in total receiver Ey (field units)")
    ax.set_xticks(range(1, 15))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "regional_gpr_difference_over_time.png", dpi=170)
    plt.close(fig)

    print(f"Validated {len(by_day) * len(ZONES)} genuine gprMax HDF5 traces ({sample_count} samples each).")
    print(f"Wrote {csv_path}")
    for day in DAYS_TO_PLOT:
        print(f"Wrote {args.output_dir / f'regional_gpr_day_{day:03d}.png'}")
    print(f"Wrote {args.output_dir / 'regional_gpr_difference_over_time.png'}")
    print("All figures compare TOTAL receiver Ey, not measured or isolated subsurface reflections.")


if __name__ == "__main__":
    main()
