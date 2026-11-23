"""Controlled upper-soil moisture experiment using genuine gprMax FDTD.

Place this script next to the ``scenarios`` and ``outputs`` folders of the
standalone Forest Soil Co-Simulation project. Run in its activated environment:

    python run_moisture_sweep.py

This changes only upper-layer volumetric moisture (six values, 10%-30%).
Soil texture, density, lower-layer moisture, geometry, antennas, pulse, and
random seeds remain fixed. All files go into outputs/moisture_sweep; the
existing 14-day experiment is not changed.

For input creation without running gprMax: python run_moisture_sweep.py --generate-only
For plotting previously completed runs: python run_moisture_sweep.py --plot-only

The receiver output is total Ey, not an isolated subsurface reflection.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path


# Volume fraction of water in the upper layer (m3 of water / m3 of soil).
UPPER_MOISTURES = (0.10, 0.14, 0.18, 0.22, 0.26, 0.30)
SEED_LOWER = 42
SEED_UPPER = 43


def _validate_soil(soil: dict, moisture: float) -> None:
    """Reject nonphysical inputs before generating a gprMax model."""
    sand, clay = float(soil["sand"]), float(soil["clay"])
    bulk = float(soil["bulk_density_g_cm3"])
    particle = float(soil["particle_density_g_cm3"])
    porosity = 1 - bulk / particle
    if not (0 <= sand <= 1 and 0 <= clay <= 1 and sand + clay <= 1):
        raise ValueError("Sand and clay fractions must be valid parts of the soil")
    if not (0 < bulk < particle and 0 < moisture < porosity):
        raise ValueError(f"Moisture {moisture} exceeds valid porosity {porosity:.3f}")
    if moisture <= 0.005 or moisture + 0.005 >= porosity:
        raise ValueError("The +/-0.005 mixing range must be inside soil porosity")


def _soil_command(soil: dict, moisture: float, identifier: str) -> str:
    _validate_soil(soil, moisture)
    return (
        f"#soil_peplinski: {float(soil['sand']):.4f} "
        f"{float(soil['clay']):.4f} "
        f"{float(soil['bulk_density_g_cm3']):.3f} "
        f"{float(soil['particle_density_g_cm3']):.3f} "
        f"{moisture - 0.005:.4f} {moisture + 0.005:.4f} {identifier}"
    )


def build_input(upper: dict, lower: dict, theta: float, destination: Path) -> None:
    """Write a small, repeatable, two-layer 3-D gprMax model."""
    lower_moisture = float(lower["moisture"])
    lines = [
        f"#title: Controlled upper soil moisture {theta:.0%}",
        "#domain: 0.15 0.15 0.12",   # 10-cell top PML begins at z=0.10 m.
        "#dx_dy_dz: 0.002 0.002 0.002",
        "#time_window: 6e-9",
        "#waveform: ricker 1 1e9 gpr_pulse",
        "#hertzian_dipole: y 0.045 0.075 0.085 gpr_pulse",
        "#rx: 0.105 0.075 0.085",
        _soil_command(upper, theta, "upper_soil"),
        _soil_command(lower, lower_moisture, "lower_soil"),
        f"#fractal_box: 0 0 0 0.15 0.15 0.034 1.5 1 1 1 12 lower_soil lower_box {SEED_LOWER}",
        f"#fractal_box: 0 0 0.034 0.15 0.15 0.070 1.5 1 1 1 12 upper_soil upper_box {SEED_UPPER}",
        "",
    ]
    destination.write_text("\n".join(lines), encoding="utf-8")


def _load_receiver(path: Path):
    import h5py
    import numpy as np

    with h5py.File(path, "r") as handle:
        channel = "rxs/rx1/Ey"
        if channel not in handle:
            raise ValueError(f"{path.name}: {channel} missing")
        dataset = handle[channel]
        trace = np.asarray(dataset[...], dtype=float)
        if trace.ndim != 1 or not np.isfinite(trace).all():
            raise ValueError(f"{path.name}: invalid Ey receiver data")
        dt = float(dataset.attrs.get("SampleInterval", handle.attrs.get("dt", 0)))
        offset = float(dataset.attrs.get("TimeSampleOffset", 0))
        if not math.isfinite(dt) or dt <= 0 or not math.isfinite(offset):
            raise ValueError(f"{path.name}: invalid sampling metadata")
        return trace, dt, offset


def analyze_results(output_folder: Path, lower_fixed: float) -> None:
    """Numerically compare six real FDTD traces with the driest reference."""
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    traces = []
    dt_ref = offset_ref = None
    for theta in UPPER_MOISTURES:
        path = output_folder / f"moisture_{round(theta * 100):02d}.h5"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Run 'python run_moisture_sweep.py' first."
            )
        trace, dt, offset = _load_receiver(path)
        if dt_ref is None:
            dt_ref, offset_ref = dt, offset
        elif (
            len(trace) != len(traces[0])
            or not math.isclose(dt, dt_ref, rel_tol=1e-8)
            or not math.isclose(offset, offset_ref, rel_tol=1e-8, abs_tol=1e-15)
        ):
            raise ValueError("Trace timing differs across cases; comparison would be invalid")
        traces.append(trace)

    traces = np.stack(traces)
    times_ns = (np.arange(traces.shape[1]) * dt_ref + offset_ref) * 1e9
    reference = traces[0]
    differences = traces - reference
    reference_rms = float(np.sqrt(np.mean(reference**2)))

    rows = []
    for theta, delta in zip(UPPER_MOISTURES, differences):
        rms = float(np.sqrt(np.mean(delta**2)))
        peak_idx = int(np.argmax(np.abs(delta)))
        rows.append({
            "upper_water_fraction": theta,
            "upper_water_percent": 100 * theta,
            "lower_water_fraction_fixed": lower_fixed,
            "rms_Ey_difference_from_10pct": rms,
            "rms_difference_percent_of_reference": (
                100 * rms / reference_rms if reference_rms else float("nan")
            ),
            "peak_absolute_Ey_difference": float(np.max(np.abs(delta))),
            "peak_difference_time_ns": float(times_ns[peak_idx]),
        })

    table = output_folder / "moisture_sweep_metrics.csv"
    with table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for theta, trace in zip(UPPER_MOISTURES, traces):
        ax.plot(times_ns, trace, label=f"Upper moisture {theta:.0%}", alpha=.85)
    ax.set(xlabel="Receiver time (ns)", ylabel="Receiver Ey (field units)",
           title="Controlled GPR simulation: upper soil moisture sweep")
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    overlay_path = output_folder / "moisture_sweep_signals.png"
    fig.savefig(overlay_path, dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    scale = max(float(np.max(np.abs(differences))), 1e-12)
    image = ax.imshow(
        differences, origin="lower", interpolation="nearest", aspect="auto",
        extent=[times_ns[0], times_ns[-1], 0, len(UPPER_MOISTURES)],
        cmap="RdBu_r", vmin=-scale, vmax=scale,
    )
    ax.set_yticks([i + .5 for i in range(len(UPPER_MOISTURES))],
                  labels=[f"{theta:.0%}" for theta in UPPER_MOISTURES])
    ax.set(xlabel="Receiver time (ns)", ylabel="Upper soil water fraction",
           title="Receiver field change relative to 10% moisture")
    fig.colorbar(image, ax=ax, label="Ey − 10% reference (field units)")
    fig.tight_layout()
    difference_path = output_folder / "moisture_sweep_difference.png"
    fig.savefig(difference_path, dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot([r["upper_water_percent"] for r in rows],
            [r["rms_Ey_difference_from_10pct"] for r in rows], "o-", linewidth=2)
    ax.set(xlabel="Upper volumetric water content (%)",
           ylabel="RMS(Ey − dry reference) (field units)",
           title="Sensitivity of the simulated GPR field to upper soil moisture")
    ax.grid(alpha=.25)
    fig.tight_layout()
    response_path = output_folder / "moisture_sweep_response.png"
    fig.savefig(response_path, dpi=170)
    plt.close(fig)

    print("\nControlled moisture sweep completed.")
    for path in (table, overlay_path, difference_path, response_path):
        print(f"Saved {path}")
    print("Note: These are total Ey receiver-field differences, not direct "
          "measurements of soil moisture or isolated reflections.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--generate-only", action="store_true")
    commands.add_argument("--plot-only", action="store_true")
    parser.add_argument(
        "--project-root", type=Path, default=Path(__file__).resolve().parent,
        help="Folder containing scenarios and outputs (defaults to this script's folder)",
    )
    args = parser.parse_args()

    project = args.project_root.resolve()
    scenario = project / "scenarios" / "example_forest.json"
    if not scenario.is_file():
        parser.error(f"Cannot find {scenario}. Put this script at the project root.")
    model = json.loads(scenario.read_text(encoding="utf-8"))
    if len(model["layers"]) != 2:
        parser.error("Expected the original example with exactly two soil layers")
    upper, lower = model["layers"]
    lower_fixed = float(lower["moisture"])
    for theta in UPPER_MOISTURES:
        _validate_soil(upper, theta)
    _validate_soil(lower, lower_fixed)

    output_folder = project / "outputs" / "moisture_sweep"
    output_folder.mkdir(parents=True, exist_ok=True)

    if not args.plot_only:
        for theta in UPPER_MOISTURES:
            path = output_folder / f"moisture_{round(theta * 100):02d}.in"
            build_input(upper, lower, theta, path)
            print(f"Generated {path.name} (upper soil: {theta:.0%}; lower soil: {lower_fixed:.0%})")
            if not args.generate_only:
                print(f"Running genuine gprMax FDTD for upper moisture {theta:.0%}...", flush=True)
                subprocess.run([sys.executable, "-m", "gprMax", str(path)], check=True)

    if args.generate_only:
        print("Generated six input files only; no electromagnetic simulation executed.")
        return
    analyze_results(output_folder, lower_fixed)


if __name__ == "__main__":
    main()
