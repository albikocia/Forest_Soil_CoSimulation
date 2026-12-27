"""Step 2 - daily soil water balance with SPHY for both scenarios (baseline, traffic).

Writes SPHY inputs to work/sphy_<scenario>/input, runs the unmodified SPHY 3.1.1 model and
stores the daily root-zone and subzone water content maps in work/sphy_<scenario>.npz.
Requires the conda environment with PCRaster (see setup/).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from forestgpr import load_config, p, sphy_io  # noqa: E402
from forestgpr.site import Grid  # noqa: E402

cfg = load_config()
work = p(cfg["work_dir"])
d = np.load(work / "site.npz")
g = d["grid"]
grid = Grid(xmin=float(g[0]), ymax=float(g[1]), cell=float(g[2]), nrows=int(g[3]), ncols=int(g[4]))
weather = pd.read_csv(p(cfg["weather"]["daily"]), comment="#")
so = cfg["soil"]
sphy_dir = p(cfg["sphy"]["dir"])
line = pd.read_csv(p(cfg["gpr"]["line"]))[["x", "y"]].to_numpy()
station = tuple(line.mean(axis=0))                   # SPHY time-series location: middle of the GPR line

results = {}
for scen in ("baseline", "traffic"):
    run_dir = work / f"sphy_{scen}"
    maps = {k.split("__", 1)[1]: d[k] for k in d.files if k.startswith(scen + "__")}
    maps.update(dem=d["dem"], slope=d["slope"], landuse=d["landuse"])
    cfg_path = sphy_io.prepare_run(run_dir, sphy_dir, grid, maps, cfg["vegetation"]["kc"], weather,
                                   so["root_depth_mm"], so["sub_depth_mm"], cfg["site"]["latitude"], station)
    print(f"[{scen}] running SPHY ...", flush=True)
    sphy_io.run(sphy_dir, cfg_path, run_dir / "sphy.log")
    n = len(weather)
    root = np.stack([sphy_io.read_storage(run_dir / "output", "Rootw", t) for t in range(1, n + 1)])
    sub = np.stack([sphy_io.read_storage(run_dir / "output", "Subw", t) for t in range(1, n + 1)])
    np.savez_compressed(work / f"sphy_{scen}.npz", dates=weather.date.to_numpy().astype(str),
                        root_mm=root.astype(np.float32), sub_mm=sub.astype(np.float32))
    results[scen] = (root / so["root_depth_mm"], sub / so["sub_depth_mm"])
    print(f"[{scen}] mean root-zone water content: first day {np.nanmean(results[scen][0][0]):.3f}, "
          f"last day {np.nanmean(results[scen][0][-1]):.3f}")

# --- figure: time series at the GPR line + maps on the survey dates ------------------------------
dates = pd.to_datetime(weather.date)
r, c = grid.index(line[:, 0].mean(), line[:, 1].mean())
fig = plt.figure(figsize=(12, 8), constrained_layout=True)
gs = fig.add_gridspec(3, 3)
ax = fig.add_subplot(gs[0, :])
ax.bar(dates, weather.prec_mm, color="#257de0", width=0.8)
ax.set_ylabel("rain [mm/d]")
ax.set_title("Weather and SPHY soil water at the middle of the GPR line", loc="left", fontsize=10)
ax = fig.add_subplot(gs[1, :], sharex=ax)
for scen, ls in (("baseline", "-"), ("traffic", "--")):
    ax.plot(dates, results[scen][0][:, r, c], color="#257de0", ls=ls, label=f"root zone 0-{so['root_depth_mm']} mm ({scen})")
    ax.plot(dates, results[scen][1][:, r, c], color="#f47230", ls=ls, label=f"subzone ({scen})")
for sd in cfg["gpr"]["survey_dates"]:
    ax.axvline(pd.Timestamp(sd), color="#666666", lw=0.8, ls=":")
ax.set_ylabel("water content [-]")
ax.legend(fontsize=8, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False)
survey_t = [int(np.where(dates == pd.Timestamp(sd))[0][0]) for sd in cfg["gpr"]["survey_dates"]]
vmin, vmax = np.nanpercentile(results["traffic"][0][survey_t], [1, 99])   # one colour scale for the three maps
for k, (sd, t) in enumerate(zip(cfg["gpr"]["survey_dates"], survey_t)):
    ax = fig.add_subplot(gs[2, k])
    ext = [grid.xmin, grid.xmin + grid.ncols * grid.cell, grid.ymax - grid.nrows * grid.cell, grid.ymax]
    im = ax.imshow(results["traffic"][0][t], extent=ext, cmap="Blues", vmin=vmin, vmax=vmax)
    ax.plot(line[:, 0], line[:, 1], color="#f47230", lw=1.5)
    ax.set_title(f"root-zone water content, traffic scenario, {sd}", loc="left", fontsize=9)
fig.colorbar(im, ax=ax, shrink=0.8, label="water content [-]")
fig.savefig(work / "fig_sphy.png", dpi=110)
print("written", work / "fig_sphy.png")
