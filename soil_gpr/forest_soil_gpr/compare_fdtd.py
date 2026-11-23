"""Plot actual gprMax receiver output across multiple simulation days.

Only genuine .h5 outputs are accepted here. This is not the analytic preview.
Requires gprMax's h5py output dependency and matplotlib.
"""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path, help="Directory with soil_day_*.h5")
    parser.add_argument("--component", default="Ey", help="Receiver field, normally Ey")
    args = parser.parse_args()
    import h5py
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = sorted(args.input_dir.glob("soil_day_*.h5"))
    if not files:
        raise SystemExit("No gprMax .h5 results found. Run --run-gprmax first.")
    fig, ax = plt.subplots(figsize=(9, 5))
    for path in files:
        with h5py.File(path, "r") as data:
            samples = data[f"rxs/rx1/{args.component}"][...]
            # This compares sample index; individual solver outputs from the
            # same generated geometry have identical time discretization.
            ax.plot(range(len(samples)), samples, label=path.stem, alpha=.8)
    ax.set_xlabel("gprMax receiver time-sample index")
    ax.set_ylabel(f"Simulated {args.component} field (SI units)")
    ax.set_title("Actual gprMax FDTD outputs for evolving forest soil")
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    dest = args.input_dir.parent / "gprmax_fdtd_comparison.png"
    fig.savefig(dest, dpi=160)
    print(dest.resolve())


if __name__ == "__main__":
    main()
