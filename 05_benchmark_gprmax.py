"""Step 5 - how long does gprMax take as the soil description gets more complex?

One factor is varied at a time around a base case (a single A-scan over a layered soil):

  layers   number of horizontal soil layers                 (1 ... 32)
  blocks   lateral soil columns per layer (heterogeneity)   (1 ... 64)
  pep_blocks  the same with dispersive Peplinski soil (each block a #fractal_box of 4 materials)
  model    non-dispersive #material vs dispersive #soil_peplinski + #fractal_box
  theta    water content of the wettest layer -> permittivity -> cell size (10 cells / wavelength)
  width    model width (domain size)
  roots    number of coarse roots (#cylinder)
  depth    investigated depth (domain height and time window)
  freq     antenna centre frequency (cell size and time step)
  dims     2-D vs 3-D
  threads  OpenMP threads (CPU)

Each case is run with --geometry-only (start-up + model building) and in full (+ FDTD solve);
short cases (< 2e9 cell-iterations) three times each, keeping the fastest.
Results are appended to work/benchmark/results.csv (finished cases are skipped, so the script
can be stopped and resumed), and plotted to work/fig_benchmark.png.

    python 05_benchmark_gprmax.py                 # all factors
    python 05_benchmark_gprmax.py --factors layers theta
    python 05_benchmark_gprmax.py --gpu           # adds a GPU run of every case
"""
import argparse
import math
import os
import subprocess
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from forestgpr import load_config, p  # noqa: E402
from forestgpr.gpr import C0, peplinski  # noqa: E402

BASE = dict(layers=4, blocks=1, model="static", theta=0.25, width=2.0, roots=0, depth=1.0, freq=500e6, dims=2,
            threads=os.cpu_count())
FACTORS = {
    "layers": [1, 2, 4, 8, 16, 32],
    "blocks": [1, 4, 16, 64],
    "pep_blocks": [1, 4, 16, 64],
    "model": ["static", "peplinski"],
    "theta": [0.10, 0.20, 0.30, 0.40],
    "width": [1.0, 2.0, 4.0, 8.0],
    "roots": [0, 25, 100],
    "depth": [0.5, 1.0, 2.0],
    "freq": [250e6, 500e6, 1000e6],
    "dims": [2, 3],
    "threads": sorted({1, 2, 4, os.cpu_count()}),
}
AIR = 0.2


def soil_layers(n, theta_top):
    """n layers from the surface to the model depth; water content falls from theta_top to 0.12."""
    th = np.linspace(theta_top, 0.12, n) if n > 1 else np.array([theta_top])
    sand = np.where(np.arange(n) % 2 == 0, 0.35, 0.50)
    clay = np.where(np.arange(n) % 2 == 0, 0.20, 0.12)
    rb = np.linspace(1.2, 1.6, n)
    return th, sand, clay, rb


def model_text(c: dict) -> tuple[str, dict]:
    th, sand, clay, rb = soil_layers(c["layers"], c["theta"])
    FREQ, DEPTH = c["freq"], c["depth"]
    er_max, _ = peplinski(th.max() + 0.01, sand[0], clay[0], rb[0], 2.8 * FREQ)
    dx = math.floor(C0 / (math.sqrt(float(er_max)) * 2.8 * FREQ) / 10 * 1e4) / 1e4   # 0.1 mm steps
    W, H = c["width"], DEPTH + AIR
    Z = W if c["dims"] == 3 else dx
    er_c, _ = peplinski(th, sand, clay, rb, FREQ)
    tw = 2 * DEPTH * math.sqrt(float(er_c.max())) / C0 + 2.5 / FREQ
    z_ant = Z / 2 if c["dims"] == 3 else 0
    pml = "20" if c["dims"] == 3 else "20 20 0 20 20 0"
    L = [f"#title: benchmark {c}", f"#domain: {W:.4f} {H:.4f} {Z:.4f}", f"#dx_dy_dz: {dx} {dx} {dx}",
         f"#time_window: {tw:.4e}", f"#pml_cells: {pml}", f"#waveform: ricker 1 {FREQ:.3e} pulse",
         f"#hertzian_dipole: z {W / 2 - 0.05:.4f} {DEPTH + 0.05:.4f} {z_ant:.4f} pulse",
         f"#rx: {W / 2 + 0.05:.4f} {DEPTH + 0.05:.4f} {z_ant:.4f}"]
    edges = np.linspace(DEPTH, 0, c["layers"] + 1)
    bx = np.linspace(0, W, c["blocks"] + 1)
    k = 0
    for i in range(c["layers"]):
        for j in range(c["blocks"]):
            k += 1
            box = f"{bx[j]:.4f} {edges[i + 1]:.4f} 0 {bx[j + 1]:.4f} {edges[i]:.4f} {Z:.4f}"
            t = th[i] + 0.01 * (j % 3)                      # small lateral variation between blocks
            if c["model"] == "peplinski":
                L.append(f"#soil_peplinski: {sand[i]:.3f} {clay[i]:.3f} {rb[i]:.3f} 2.66 {t - 0.005:.4f} {t + 0.005:.4f} s{k}")
                L.append(f"#fractal_box: {box} 1.5 1 1 1 4 s{k} f{k} {k}")
            else:
                e, s = peplinski(t, sand[i], clay[i], rb[i], FREQ)
                L.append(f"#material: {float(e):.4f} {float(s):.5f} 1 0 m{k}")
                L.append(f"#box: {box} m{k}")
    if c["roots"]:
        rng = np.random.default_rng(0)
        L.append("#material: 20 0.02 1 0 root")
        for _ in range(c["roots"]):
            x, y, r = rng.uniform(0.1, W - 0.1), DEPTH - rng.uniform(0.08, 0.5), rng.uniform(0.005, 0.03)
            L.append(f"#cylinder: {x:.4f} {y:.4f} 0 {x:.4f} {y:.4f} {Z:.4f} {r:.4f} root")
    dt = 1 / (C0 * math.sqrt(2 / dx ** 2 + (1 / dx ** 2 if c["dims"] == 3 else 0)))
    nx, ny, nz = round(W / dx), round(H / dx), (round(Z / dx) if c["dims"] == 3 else 1)
    return "\n".join(L) + "\n", dict(dx=dx, cells=nx * ny * nz, iterations=math.ceil(tw / dt) + 1, eps_max=float(er_max))


def run(in_file, threads, extra=()):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "-m", "gprMax", in_file.name, *extra], cwd=in_file.parent, env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stdout[-1500:] + r.stderr[-1500:])
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--factors", nargs="*", default=list(FACTORS))
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=None, help="stop starting new cases after this time")
    a = ap.parse_args()
    out = p(load_config()["work_dir"]) / "benchmark"
    out.mkdir(parents=True, exist_ok=True)
    res_file = out / "results.csv"
    done = pd.read_csv(res_file) if res_file.exists() else pd.DataFrame(columns=["case"])
    t_start = time.perf_counter()
    for factor in a.factors:
        for value in FACTORS[factor]:
            for solver in (["cpu", "gpu"] if a.gpu else ["cpu"]):
                c = dict(BASE, **{factor: value})
                if factor == "dims":                    # keep the 3-D case affordable
                    c["width"] = 0.8
                if factor == "pep_blocks":
                    c = dict(BASE, model="peplinski", blocks=value)
                name = f"{factor}={value}|{solver}"
                if name in set(done["case"]):
                    continue
                if a.max_seconds and time.perf_counter() - t_start > a.max_seconds:
                    print("time budget reached; rerun to continue")
                    return plot(res_file)
                text, info = model_text(c)
                f = out / "case.in"
                f.write_text(text)
                extra = ("-gpu",) if solver == "gpu" else ()
                reps = 3 if info["cells"] * info["iterations"] < 2e9 else 1   # short cases: best of 3
                t_geo = min(run(f, c["threads"], ("--geometry-only",)) for _ in range(reps))
                t_all = min(run(f, c["threads"], extra) for _ in range(reps))
                row = dict(case=name, factor=factor, value=value, solver=solver, threads=c["threads"],
                           build_s=t_geo, total_s=t_all, solve_s=max(t_all - t_geo, 0.0), **info)
                row["mcells_per_s"] = info["cells"] * info["iterations"] / max(row["solve_s"], 1e-3) / 1e6
                print(f"{name:22s} cells={info['cells']:>9d} iter={info['iterations']:>5d} dx={info['dx'] * 1000:.0f}mm "
                      f"build={t_geo:6.1f}s total={t_all:6.1f}s", flush=True)
                done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
                done.to_csv(res_file, index=False)
    plot(res_file)


LABELS = {  # factor -> (row label, group)
    "layers": ("soil layers 1–32", "soil description"),
    "blocks": ("lateral blocks 1–64", "soil description"),
    "pep_blocks": ("dispersive blocks 1–64", "soil description"),
    "roots": ("coarse roots 0–100", "soil description"),
    "model": ("static → Peplinski soil", "soil description"),
    "theta": ("water content 0.1–0.4", "model scale"),
    "depth": ("depth 0.5–2 m", "model scale"),
    "width": ("model width 1–8 m", "model scale"),
    "freq": ("frequency 250–1000 MHz", "model scale"),
    "dims": ("2-D → 3-D", "model scale"),
    "threads": ("CPU threads 1–4", "hardware"),
}
GROUP_COLORS = {"soil description": "#257de0", "model scale": "#d55e00", "hardware": "#7f7f7f"}


def plot(res_file):
    """a: solve time vs cell updates (cells x time steps); b: solve-time spread of every factor."""
    from matplotlib.ticker import FuncFormatter
    r = pd.read_csv(res_file)
    r["value"] = r["value"].astype(str)
    r["updates"] = r.cells * r.iterations
    cpu = r[r.solver == "cpu"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 3.6), gridspec_kw=dict(width_ratios=[1, 1.15]),
                               constrained_layout=True)
    # a - every case: solve time against cells x iterations
    std = cpu[cpu.threads == BASE["threads"]]
    big2d = std[(std.updates > 1.5e8) & ~((std.factor == "dims") & (std.value == "3"))]
    rate = float(np.median(big2d.updates / big2d.solve_s))
    for (label, sel, marker, fill) in (("2-D", std[~((std.factor == "dims") & (std.value == "3"))], "o", True),
                                       ("3-D", std[(std.factor == "dims") & (std.value == "3")], "s", False),
                                       ("GPU", r[r.solver == "gpu"], "^", True)):
        if len(sel):
            a.scatter(sel.updates, sel.solve_s, s=20, marker=marker, label=label, zorder=3, linewidths=1.0,
                      facecolors="#404040" if fill else "none", edgecolors="#404040")
    xs = np.geomspace(r.updates.min() / 1.5, r.updates.max() * 1.5, 50)
    a.plot(xs, xs / rate, color="#191919", lw=0.8, ls="--", zorder=2,
           label=f"{rate / 1e6:.0f} M cell updates/s")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("cell updates (cells × time steps)")
    a.set_ylabel("solve time [s]")
    a.set_title("Solve time follows cells × time steps", loc="left")
    a.legend(loc="upper left", frameon=False)
    # b - per factor: solve time at every tested value, against the spread of the repeated base case
    order = [f for f in LABELS if f in set(cpu.factor)]
    def is_base(row):            # the base case appears once inside every factor that contains its value
        if row.factor not in BASE or row.factor == "dims":     # the dims cases use a narrower model
            return False
        try:
            return float(row.value) == float(BASE[row.factor])
        except ValueError:
            return row.value == str(BASE[row.factor])
    base = cpu[cpu.apply(is_base, axis=1)]
    if len(base) > 1:
        b.axvspan(base.solve_s.min(), base.solve_s.max(), color="#d9d9d9", lw=0, zorder=0,
                  label=f"base case, {len(base)} repeats")
    for i, f in enumerate(order):
        s = cpu[cpu.factor == f]
        color = GROUP_COLORS[LABELS[f][1]]
        b.plot([s.solve_s.min(), s.solve_s.max()], [i, i], color=color, lw=1.2, zorder=2)
        b.scatter(s.solve_s, [i] * len(s), s=16, color=color, zorder=3)
    b.set_yticks(range(len(order)), [LABELS[f][0] for f in order])
    b.invert_yaxis()
    b.set_xscale("log")
    b.set_xlabel("solve time [s]")
    b.set_title("Scale sets run time, soil detail does not", loc="left")
    for g, c in GROUP_COLORS.items():
        b.scatter([], [], s=16, color=c, label=g)
    b.legend(loc="upper right", frameon=False)
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    a.yaxis.set_major_formatter(fmt)
    b.xaxis.set_major_formatter(fmt)
    out = res_file.parent.parent / "fig_benchmark.png"
    fig.savefig(out, dpi=200)
    print("written", out)
    return fig


if __name__ == "__main__":
    main()
