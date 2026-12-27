"""Soil profiles along a GPR line -> gprMax input file (2-D B-scan) -> radargram.

The soil below the line is described as columns (``column_width`` wide) of horizontal
slabs (horizons split at the SPHY layer boundary), each with texture, bulk density and
water content.  Two material representations are supported:

* ``peplinski`` (default): gprMax's own dispersive soil model ``#soil_peplinski``
  (Peplinski et al. 1995), realised with ``#fractal_box`` - frequency-dependent and
  slightly heterogeneous (+-``moisture_spread`` around the slab's water content);
* ``static``: one non-dispersive ``#material`` per slab, with permittivity and
  conductivity evaluated from the same Peplinski model at the centre frequency.

The ground surface is flat in the model (terrain-following section; topographic
correction would be applied to field data before comparison).
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

C0 = 299_792_458.0
EPS0 = 8.8541878128e-12


@dataclass
class GprSettings:
    frequency: float = 500e6          # Ricker centre frequency [Hz]
    antenna_height: float = 0.05      # antenna above ground [m]
    offset: float = 0.10              # transmitter-receiver separation [m]
    trace_spacing: float = 0.10       # [m]
    depth: float = 1.2                # modelled soil depth [m]
    air: float = 0.25                 # air above the ground in the model [m]
    margin: float = 0.4               # extra model length before/after the line [m]
    column_width: float = 0.25        # lateral discretisation of the soil description [m]
    dx: float | None = None           # FDTD cell size; None = 10 cells per minimum wavelength
    pml_cells: int = 20
    material_model: str = "peplinski"
    moisture_spread: float = 0.01     # +- range of water content inside a fractal box
    n_fractal_materials: int = 4
    roots: bool = True
    root_material: tuple = (20.0, 0.02)   # (eps_r, sigma) of living coarse roots
    time_window: float | None = None  # [s]; None = from depth and wettest soil
    window: float | None = None       # [m] half-width of the per-trace model; None = whole line in one model


# ---------------------------------------------------------------------------- Peplinski
def peplinski(theta, sand, clay, bulk_density, freq, rho_s=2.66):
    """Peplinski et al. (1995) soil permittivity -> (eps_real, sigma_effective [S/m]).

    sand, clay as fractions, bulk density in g/cm3; valid 0.3-1.3 GHz.  Same model as
    gprMax's #soil_peplinski (there fitted with Debye poles over a frequency band).
    """
    mv = np.clip(np.asarray(theta, float), 1e-3, 0.7)
    S, C, rb = np.asarray(sand, float), np.asarray(clay, float), np.asarray(bulk_density, float)
    alpha = 0.65
    eps_s = (1.01 + 0.44 * rho_s) ** 2 - 0.062
    b_re = 1.2748 - 0.519 * S - 0.152 * C
    b_im = 1.33797 - 0.603 * S - 0.166 * C
    sigma_eff = 0.0467 + 0.2204 * rb - 0.4111 * S + 0.6614 * C
    tau = 0.58e-10 / (2 * np.pi)
    ew0, ewinf = 80.1, 4.9
    wt = 2 * np.pi * freq * tau
    efw_re = ewinf + (ew0 - ewinf) / (1 + wt ** 2)
    efw_im = wt * (ew0 - ewinf) / (1 + wt ** 2) + sigma_eff / (2 * np.pi * freq * EPS0) * (rho_s - rb) / (rho_s * mv)
    er = (1 + rb / rho_s * (eps_s ** alpha - 1) + mv ** b_re * efw_re ** alpha - mv) ** (1 / alpha)
    er = 1.15 * er - 0.68
    ei = (mv ** b_im * efw_im ** alpha) ** (1 / alpha)
    return er, 2 * np.pi * freq * EPS0 * ei


# ---------------------------------------------------------------------------- geometry
def line_points(line_xy: np.ndarray, step: float):
    """Points every ``step`` metres along a polyline: (s, x, y)."""
    p = np.asarray(line_xy, float)
    seg = np.hypot(*np.diff(p, axis=0).T)
    cum = np.r_[0.0, np.cumsum(seg)]
    s = np.arange(0.0, cum[-1] + 1e-9, step)
    x = np.interp(s, cum, p[:, 0])
    y = np.interp(s, cum, p[:, 1])
    return s, x, y


def coarse_roots(trees: pd.DataFrame, line_xy, max_dist: float = 3.0, seed: int = 1) -> list[dict]:
    """Coarse roots crossing the section, placed heuristically from the tree inventory.

    A tree within ``max_dist`` of the line contributes a few structural roots that cross
    the section near the tree; roots get thinner and are fewer further from the stem.
    This is a stand-in until root locations are measured (e.g. from an excavation).
    """
    rng = np.random.default_rng(seed)
    p = np.asarray(line_xy, float)
    a, b = p[0], p[-1]
    u = (b - a) / np.hypot(*(b - a))
    L = float(np.hypot(*(b - a)))
    roots = []
    for _, t in trees.iterrows():
        rel = np.array([t.x, t.y]) - a
        s_foot = float(rel @ u)
        d = abs(float(rel[0] * u[1] - rel[1] * u[0]))
        if d > max_dist or s_foot < -max_dist or s_foot > L + max_dist:
            continue
        n = int(round(6 * t.dbh_m / 0.3 * math.exp(-d / 1.5)))
        for _ in range(n):
            s = s_foot + rng.uniform(-1, 1) * max(d, 0.3)
            if 0 <= s <= L:
                r = float(np.clip(0.12 * t.dbh_m * math.exp(-d / 1.2), 0.004, 0.05))
                roots.append(dict(s=s, depth=float(rng.uniform(0.08, 0.25 + 0.15 * d)), radius=r))
    return roots


# ---------------------------------------------------------------------------- model file
def _fmt(v: float) -> str:
    return f"{v:.6f}"


def build_model(columns: list[dict], gs: GprSettings, title: str, roots: list[dict] = (),
                tx_s: float = 0.0, n_traces: int | None = None) -> tuple[str, dict]:
    """gprMax input text for a 2-D common-offset B-scan over ``columns`` of soil slabs.

    Each column is a dict with ``s0``, ``s1`` (position along the line [m]), ``slabs``
    (DataFrame with top_mm, bottom_mm, sand_pct, clay_pct, bulk_density_gcm3, theta) and
    optionally ``k`` (a fixed column number, used for the fractal seeds).
    The first transmitter position is ``tx_s`` along the line; the antenna then moves by
    trace_spacing for ``n_traces`` model runs (default: to the end of the line).
    Returns (text, info) with domain size, cell size, number of traces, etc.
    """
    f = gs.frequency
    allslabs = pd.concat([c["slabs"] for c in columns])
    er, sig = peplinski(allslabs.theta + gs.moisture_spread, allslabs.sand_pct / 100,
                        allslabs.clay_pct / 100, allslabs.bulk_density_gcm3, 2.8 * f)
    eps_max = float(max(np.max(er), gs.root_material[0] if roots else 1.0))
    # >= 10 cells per wavelength at 2.8 f (upper end of the Ricker spectrum), and a whole number of
    # cells per trace step so that the antenna lands on the intended positions
    dx_max = C0 / (math.sqrt(eps_max) * 2.8 * f) / 10
    dx = gs.dx or gs.trace_spacing / math.ceil(gs.trace_spacing / dx_max)
    L = columns[-1]["s1"]
    X = L + 2 * gs.margin
    Y = gs.depth + gs.air
    ground = gs.depth
    er_c, _ = peplinski(allslabs.theta, allslabs.sand_pct / 100, allslabs.clay_pct / 100,
                        allslabs.bulk_density_gcm3, f)
    tw = gs.time_window or (2 * gs.depth * math.sqrt(float(np.max(er_c))) / C0 + 2 * gs.antenna_height / C0 + 2.5 / f)
    if n_traces is None:
        n_traces = int(math.floor((L - tx_s - gs.offset) / gs.trace_spacing)) + 1
    lines = [f"#title: {title}",
             f"#domain: {_fmt(X)} {_fmt(Y)} {_fmt(dx)}",
             f"#dx_dy_dz: {_fmt(dx)} {_fmt(dx)} {_fmt(dx)}",
             f"#time_window: {tw:.4e}",
             f"#pml_cells: {gs.pml_cells} {gs.pml_cells} 0 {gs.pml_cells} {gs.pml_cells} 0",
             f"#waveform: ricker 1 {f:.4e} pulse",
             f"#hertzian_dipole: z {_fmt(gs.margin + tx_s)} {_fmt(ground + gs.antenna_height)} 0 pulse",
             f"#rx: {_fmt(gs.margin + tx_s + gs.offset)} {_fmt(ground + gs.antenna_height)} 0",
             f"#src_steps: {_fmt(gs.trace_spacing)} 0 0",
             f"#rx_steps: {_fmt(gs.trace_spacing)} 0 0"]
    n_mat = 0
    for i, col in enumerate(columns):
        x0 = gs.margin + col["s0"]
        x1 = gs.margin + col["s1"]
        if i == 0:
            x0 = 0.0                       # extend the first/last column into the margins
        if i == len(columns) - 1:
            x1 = X
        for j, (_, sl) in enumerate(col["slabs"].iterrows()):
            y1 = ground - sl.top_mm / 1000
            y0 = max(ground - sl.bottom_mm / 1000, 0.0)
            if y1 - y0 < dx / 2:
                continue
            name = f"c{col.get('k', i)}_{j}"
            n_mat += 1
            sand, clay, rb, th = sl.sand_pct / 100, sl.clay_pct / 100, sl.bulk_density_gcm3, sl.theta
            if gs.material_model == "peplinski":
                lo = max(th - gs.moisture_spread, 0.001)
                hi = th + gs.moisture_spread
                lines.append(f"#soil_peplinski: {sand:.4f} {clay:.4f} {rb:.4f} 2.66 {lo:.4f} {hi:.4f} {name}")
                lines.append(f"#fractal_box: {_fmt(x0)} {_fmt(y0)} 0 {_fmt(x1)} {_fmt(y1)} {_fmt(dx)} 1.5 1 1 1 "
                             f"{gs.n_fractal_materials} {name} {name}_box {1000 + 20 * col.get('k', i) + j}")
            elif gs.material_model == "static":
                e, s = peplinski(th, sand, clay, rb, f)
                lines.append(f"#material: {float(e):.4f} {float(s):.6f} 1 0 {name}")
                lines.append(f"#box: {_fmt(x0)} {_fmt(y0)} 0 {_fmt(x1)} {_fmt(y1)} {_fmt(dx)} {name}")
            else:
                raise ValueError(gs.material_model)
    if roots:
        lines.append(f"#material: {gs.root_material[0]} {gs.root_material[1]} 1 0 root")
        for r in roots:
            cx, cy = gs.margin + r["s"], ground - r["depth"]
            lines.append(f"#cylinder: {_fmt(cx)} {_fmt(cy)} 0 {_fmt(cx)} {_fmt(cy)} {_fmt(dx)} {_fmt(r['radius'])} root")
    info = dict(dx=dx, domain=(X, Y), cells=int(round(X / dx) * round(Y / dx)), time_window=tw,
                n_traces=n_traces, eps_max=eps_max, n_soil_materials=n_mat, n_roots=len(roots))
    return "\n".join(lines) + "\n", info


def trace_models(columns: list[dict], gs: GprSettings, title: str, roots: list[dict] = ()) -> list[tuple[str, dict]]:
    """One gprMax model per trace, containing only the soil within +- gs.window of the antenna.

    Within the time window a wave in the soil can only travel to scatterers about v * tw / 2 away
    and back, so soil further away cannot change the trace (except through weak lateral waves
    in the air, see docs/DESIGN.md). Cell size and time window are those of the whole line;
    windows start on multiples of the trace spacing, so every column falls on the same cells
    (and gets the same fractal texture) in every window it is part of.
    """
    _, full = build_model(columns, gs, title, roots)
    gs = replace(gs, dx=full["dx"], time_window=full["time_window"])
    L, sp = columns[-1]["s1"], gs.trace_spacing
    out = []
    for i in range(full["n_traces"]):
        tx = i * sp
        a = max(math.floor((tx + gs.offset / 2 - gs.window) / sp + 1e-9) * sp, 0.0)
        b = min(tx + gs.offset / 2 + gs.window, L)
        cols = [dict(c, k=c.get("k", j), s0=max(c["s0"], a) - a, s1=min(c["s1"], b) - a)
                for j, c in enumerate(columns) if c["s1"] > a + 1e-9 and c["s0"] < b - 1e-9]
        rts = [dict(r, s=r["s"] - a) for r in roots if a <= r["s"] <= b]
        out.append(build_model(cols, gs, f"{title}, trace {i + 1}", rts, tx_s=tx - a, n_traces=1))
    return out


# ---------------------------------------------------------------------------- running
def run_gprmax(in_file: Path, n_traces: int = 1, extra: tuple = (), log: Path | None = None,
               threads: int | None = None) -> None:
    cmd = [sys.executable, "-m", "gprMax", in_file.name, "-n", str(n_traces), *extra]
    out = open(log, "w") if log else None
    env = dict(os.environ, TQDM_DISABLE="1")      # no progress bars in the logs
    if threads:
        env["OMP_NUM_THREADS"] = str(threads)
    try:
        p = subprocess.run(cmd, cwd=in_file.parent, stdout=out, stderr=subprocess.STDOUT if out else None, env=env)
    finally:
        if out:
            out.close()
    if p.returncode != 0:
        raise RuntimeError(f"gprMax failed (exit {p.returncode}) for {in_file}")


def output_stems(in_file: Path, n_runs: int) -> list[Path]:
    """gprMax names the output of run i of ``model.in`` model<i>.h5 (model.h5 for a single run)."""
    stem = in_file.with_suffix("")
    return [Path(f"{stem}{i}") for i in range(1, n_runs + 1)] if n_runs > 1 else [stem]


def read_bscan(stems: list[Path], component: str = "Ez"):
    """Traces from gprMax outputs (<stem>.h5; gprMax 3 wrote .out) -> (data[n, t], dt)."""
    import h5py
    traces, dt = [], None
    for stem in stems:
        fp = next((Path(f"{stem}{ext}") for ext in (".h5", ".out") if Path(f"{stem}{ext}").exists()), None)
        if fp is None:
            raise FileNotFoundError(f"no gprMax output {stem}.h5")
        with h5py.File(fp, "r") as h:
            dt = float(h.attrs["dt"])
            traces.append(np.asarray(h["rxs"]["rx1"][component]))
    return np.vstack(traces), dt
