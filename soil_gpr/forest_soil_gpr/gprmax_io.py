"""Generate and optionally execute genuine gprMax FDTD input models."""

from pathlib import Path
import subprocess
import sys

from .model import Layer


def generate_gprmax_input(layers: list[Layer], destination: Path, day: int) -> Path:
    """Small two-layer 3-D domain, adapted from gprMax's documented soil example.

    gprMax uses #soil_peplinski, #fractal_box and a real transmitter/receiver.
    The physics is computed when `python -m gprMax file.in` is executed.
    Domain is a *local GPR soil sample*, not the full Gazebo forest.
    """
    if len(layers) != 2:
        raise ValueError("The supplied GPR scene expects exactly two soil layers")
    upper, lower = layers
    for layer in layers:
        layer.validate()
    destination.parent.mkdir(parents=True, exist_ok=True)

    # The 7 cm virtual ground is split at z=3.5 cm for computational speed.
    # Hydrology uses deeper representative soil layers; this is a scaled EM
    # material-property slice, NOT a one-to-one geometric depth transfer.
    def soil_line(layer: Layer, name: str) -> str:
        low = max(0.001, layer.moisture - 0.005)
        high = min(layer.porosity, layer.moisture + 0.005)
        return (f"#soil_peplinski: {layer.sand:.4f} {layer.clay:.4f} "
                f"{layer.bulk_density_g_cm3:.3f} {layer.particle_density_g_cm3:.3f} "
                f"{low:.4f} {high:.4f} {name}")

    scene = [
        f"#title: Forest soil co-simulation day {day:03d}",
        "#domain: 0.15 0.15 0.12",
        "#dx_dy_dz: 0.002 0.002 0.002",
        "#time_window: 6e-9",
        "#waveform: ricker 1 1e9 gpr_pulse",
        "#hertzian_dipole: y 0.045 0.075 0.085 gpr_pulse",
        "#rx: 0.105 0.075 0.085",
        soil_line(upper, "upper_soil"),
        soil_line(lower, "lower_soil"),
        "#fractal_box: 0 0 0 0.15 0.15 0.034 1.5 1 1 1 12 lower_soil lower_box 42",
        "#fractal_box: 0 0 0.034 0.15 0.15 0.070 1.5 1 1 1 12 upper_soil upper_box 43",
        "",
    ]
    destination.write_text("\n".join(scene), encoding="utf-8")
    return destination


def run_gprmax(input_file: Path) -> subprocess.CompletedProcess:
    """Explicit opt-in: execute real FDTD model with current Python environment."""
    return subprocess.run(
        [sys.executable, "-m", "gprMax", str(input_file)],
        check=True,
        text=True,
    )
