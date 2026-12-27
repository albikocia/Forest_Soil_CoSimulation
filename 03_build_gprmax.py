"""Step 3 - soil profiles along the GPR line on the survey dates -> gprMax input files.

For every column along the line (<= column_width wide, split where the SPHY cell or the
wheel-track state changes):
  horizons interpolated from the soil pits,
  SPHY root-zone / subzone water distributed over the horizons at one relative wetness per layer
  (equal matric potential, water conserved),
  inside wheel tracks (traffic scenario) the bulk density is raised and the soil keeps the wetness
  of the untracked soil beside it (same potential, but compacted soil holds more water),
  coarse roots from nearby trees of the inventory.
Writes work/gprmax/<scenario>_<date>/model.in (+ columns.csv, info.json) and fig_model_*.png.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from forestgpr import gpr, load_config, p, site, soil  # noqa: E402
from forestgpr.site import Grid  # noqa: E402

cfg = load_config()
work = p(cfg["work_dir"])
so, tr, gc = cfg["soil"], cfg["traffic"], cfg["gpr"]
d = np.load(work / "site.npz")
g = d["grid"]
grid = Grid(xmin=float(g[0]), ymax=float(g[1]), cell=float(g[2]), nrows=int(g[3]), ncols=int(g[4]))
samples = soil.load_samples(p(so["samples"]))
route = pd.read_csv(p(tr["route"]))[["x", "y"]].to_numpy()
line = pd.read_csv(p(gc["line"]))[["x", "y"]].to_numpy()
trees = site.load_trees(p(cfg["site"]["trees"]), cfg["site"]["world_offset_x"])
inc = soil.compaction_increase(tr["passes"], tr["density_increase_per_pass"], tr["max_density_increase"])
gs = gpr.GprSettings(**{k: gc[k] for k in ("frequency", "antenna_height", "offset", "trace_spacing", "depth", "air",
                                           "margin", "column_width", "material_model", "roots")}, window=gc.get("window"))
roots = gpr.coarse_roots(trees, line) if gs.roots else []

# --- columns along the line: break where the SPHY cell or the wheel-track state changes -------
s_f, x_f, y_f = gpr.line_points(line, 0.05)
cell_f = np.stack(grid.index(x_f, y_f), axis=1)
track_f = soil.in_wheel_track(x_f, y_f, route, tr["track_width"], tr["wheel_width"])
breaks = [0]
for k in range(1, len(s_f)):
    if (cell_f[k] != cell_f[k - 1]).any() or track_f[k] != track_f[k - 1] or \
            s_f[k] - s_f[breaks[-1]] >= gs.column_width - 1e-9:
        breaks.append(k)
breaks.append(len(s_f) - 1)
spans = [(s_f[a], s_f[b], (a + b) // 2) for a, b in zip(breaks[:-1], breaks[1:]) if b > a]
print(f"{len(spans)} soil columns along a {s_f[-1]:.1f} m line, {track_f.sum() * 0.05:.2f} m of it in wheel tracks, "
      f"{len(roots)} coarse roots")

for scen in ("baseline", "traffic"):
    sp = np.load(work / f"sphy_{scen}.npz")
    dates = list(sp["dates"])
    for date in gc["survey_dates"]:
        t = dates.index(date)
        columns, rows = [], []
        for s0, s1, k in spans:
            prof = soil.horizons_at(samples, x_f[k], y_f[k], so["idw_power"])
            r, c = cell_f[k]
            rd, sd = so["root_depth_mm"], so["sub_depth_mm"]
            w_root = soil.layer_wetness(prof, 0.0, rd, float(sp["root_mm"][t, r, c]))
            w_sub = soil.layer_wetness(prof, rd, rd + sd, float(sp["sub_mm"][t, r, c]))
            if scen == "traffic" and track_f[k]:
                root_h = prof.top_cm * 10 < rd
                prof.loc[root_h, "density_factor"] *= 1 + inc
                prof.loc[~root_h, "density_factor"] *= 1 + 0.5 * inc
            slabs = soil.soil_slabs(prof, rd, w_root, w_sub, gs.depth * 1000)
            columns.append(dict(s0=float(s0), s1=float(s1), slabs=slabs, k=len(columns)))
            rows.append(slabs.assign(s0=s0, s1=s1, in_track=bool(track_f[k]), wetness_root=w_root, wetness_sub=w_sub))
        out = work / "gprmax" / f"{scen}_{date}"
        out.mkdir(parents=True, exist_ok=True)
        title = f"Lehrforst GPR line, {scen}, {date}"
        text, info = gpr.build_model(columns, gs, title, roots)
        (out / "model.in").write_text(text)          # whole line in one model (reference)
        if gs.window:                                 # one small model per trace (what step 4 runs)
            tdir = out / "traces"
            tdir.mkdir(exist_ok=True)
            for old in tdir.glob("t*.in"):
                old.unlink()
            tm = gpr.trace_models(columns, gs, title, roots)
            for i, (ttext, _) in enumerate(tm, 1):
                (tdir / f"t{i:04d}.in").write_text(ttext)
            info.update(window=gs.window, trace_cells_mean=float(np.mean([ti["cells"] for _, ti in tm])))
        pd.concat(rows).to_csv(out / "columns.csv", index=False)
        info.update(scenario=scen, date=date)
        (out / "info.json").write_text(json.dumps(info, indent=2))
        print(f"{scen} {date}: {info['n_traces']} traces, dx={info['dx'] * 1000:.2f} mm, "
              f"{info['cells'] / 1e6:.2f} M cells (whole line), time window {info['time_window'] * 1e9:.0f} ns, "
              f"{info['n_soil_materials']} soil blocks"
              + (f"; per-trace models +-{gs.window} m: {info['trace_cells_mean'] / 1e6:.2f} M cells" if gs.window else ""))

        # figure: water content and permittivity (at the centre frequency) of the modelled section
        fig, axs = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, constrained_layout=True)
        allr = pd.concat(rows)
        er, _ = gpr.peplinski(allr.theta, allr.sand_pct / 100, allr.clay_pct / 100, allr.bulk_density_gcm3, gs.frequency)
        for ax, vals, lab, cmap, vr in ((axs[0], allr.theta, "volumetric water content [-]", "Blues", (0.1, 0.45)),
                                        (axs[1], er, "relative permittivity at 500 MHz", "Oranges", (4, 25))):
            norm = plt.Normalize(*vr)
            for (_, sl), v in zip(allr.iterrows(), vals):
                ax.add_patch(plt.Rectangle((sl.s0, -sl.bottom_mm / 1000), sl.s1 - sl.s0, (sl.bottom_mm - sl.top_mm) / 1000,
                                           color=plt.get_cmap(cmap)(norm(v)), lw=0))
            for rt in roots:
                ax.add_patch(plt.Circle((rt["s"], -rt["depth"]), max(rt["radius"], 0.02), color="#8a5a2b"))
            ax.set_xlim(0, s_f[-1])
            ax.set_ylim(-gs.depth, 0)
            ax.set_ylabel("depth [m]")
            ax.set_title(lab, loc="left", fontsize=9)
            fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.9)
        tr_s = s_f[track_f]
        for ax in axs:
            for s_ in tr_s:
                ax.axvline(s_, color="#191919", lw=0.3, alpha=0.3)
        axs[1].set_xlabel("distance along GPR line [m] (grey: wheel tracks)")
        fig.suptitle(f"gprMax soil model - {scen}, {date}", fontsize=10)
        fig.savefig(work / f"fig_model_{scen}_{date}.png", dpi=100)
        plt.close(fig)
