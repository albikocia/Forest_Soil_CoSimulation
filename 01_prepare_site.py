"""Step 1 - above-ground simulation + soil measurements -> site rasters for SPHY.

Gazebo Lehrforst terrain mesh  -> DEM, slope
Gazebo tree inventory          -> canopy cover -> land-use classes (crop coefficient)
soil pits (horizons)           -> root-zone / subzone sand, clay, OM, density factor (IDW)
robot route x passes           -> density factor raised in the wheel tracks (compaction)

Writes work/site.npz (two scenarios: 'baseline' without traffic, 'traffic') and work/fig_site.png.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from forestgpr import load_config, p, site, soil  # noqa: E402

cfg = load_config()
work = p(cfg["work_dir"])
work.mkdir(exist_ok=True)
sc, vc, so, tr = cfg["site"], cfg["vegetation"], cfg["soil"], cfg["traffic"]

# --- terrain and trees from the Gazebo world ----------------------------------------------
v = site.read_terrain_mesh(p(sc["terrain_mesh"]))
xw, yw, zw = site.to_world(v[:, 0], v[:, 1], v[:, 2], sc["world_offset_x"])
grid = site.make_grid(xw, yw, sc["cell_size"], sc["extent"])
dem = site.dem_from_mesh(np.column_stack([xw, yw, zw]), grid)
slope = site.slope(dem, grid.cell)
trees = site.load_trees(p(sc["trees"]), sc["world_offset_x"])
cover = site.canopy_cover(trees, grid, *vc["crown_radius"])
landuse = site.landuse_classes(cover, vc["cover_closed"], vc["cover_open"])

# --- soil maps from the pits ----------------------------------------------------------------
samples = soil.load_samples(p(so["samples"]))
X, Y = grid.mesh()
maps = {}
for layer, (top, bot) in {"root": (0, so["root_depth_mm"]),
                          "sub": (so["root_depth_mm"], so["root_depth_mm"] + so["sub_depth_mm"])}.items():
    avg = soil.layer_average(samples, top, bot)
    for prop, col in (("sand", "sand_pct"), ("clay", "clay_pct"), ("OM", "om_pct"), ("bulk", "density_factor")):
        # density factor: only pits where bulk density was measured; 1.0 (PTF default) if none
        maps[f"{layer}_{prop}"] = soil.idw(avg.x, avg.y, avg[col], X, Y, so["idw_power"], default=1.0)

# --- compaction along the robot route ---------------------------------------------------------
route = pd.read_csv(p(tr["route"]))[["x", "y"]].to_numpy()
frac = site.track_fraction(route, grid, tr["track_width"], tr["wheel_width"])
dens_inc = soil.compaction_increase(tr["passes"], tr["density_increase_per_pass"], tr["max_density_increase"])
scen = {}
for name, inc in (("baseline", 0.0), ("traffic", dens_inc)):
    m = dict(maps)
    m["root_bulk"] = maps["root_bulk"] * (1 + inc * frac)      # cell average of tracked / untracked soil
    m["sub_bulk"] = maps["sub_bulk"] * (1 + 0.5 * inc * frac)  # assumption: half the effect below 30 cm
    scen[name] = m

np.savez(work / "site.npz", grid=np.array([grid.xmin, grid.ymax, grid.cell, grid.nrows, grid.ncols]),
         dem=dem, slope=slope, cover=cover, landuse=landuse, track_fraction=frac,
         **{f"{s}__{k}": v for s, m in scen.items() for k, v in m.items()})
inb = (trees.x > grid.xmin) & (trees.x < grid.xmin + grid.ncols * grid.cell) & \
      (trees.y < grid.ymax) & (trees.y > grid.ymax - grid.nrows * grid.cell)
print(f"grid {grid.nrows} x {grid.ncols} cells of {grid.cell} m; {inb.sum()} trees; "
      f"mean canopy cover {cover.mean():.2f}; land use counts {np.bincount(landuse.ravel())[1:]}; "
      f"wheel-track density increase {dens_inc:.0%}")

# --- figure ----------------------------------------------------------------------------------
line = pd.read_csv(p(cfg["gpr"]["line"]))[["x", "y"]].to_numpy()
ext = [grid.xmin, grid.xmin + grid.ncols * grid.cell, grid.ymax - grid.nrows * grid.cell, grid.ymax]
fig, axs = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
panels = [(dem, "terrain elevation [m] (Gazebo mesh)", "Greens"), (cover, "canopy cover [-] (tree inventory)", "Greens"),
          (maps["root_clay"], "root-zone clay [%] (soil pits, IDW)", "Oranges"),
          (scen["traffic"]["root_bulk"], "root-zone bulk-density factor (traffic scenario)", "Oranges")]
for ax, (img, title, cmap) in zip(axs.ravel(), panels):
    im = ax.imshow(img, extent=ext, cmap=cmap)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.plot(route[:, 0], route[:, 1], color="#191919", lw=1.2, ls="--", label="robot route")
    ax.plot(line[:, 0], line[:, 1], color="#257de0", lw=2, label="GPR line")
    ax.set_title(title, loc="left", fontsize=10)
axs[0, 1].scatter(trees.x[inb], trees.y[inb], s=trees.dbh_m[inb] * 40, c="#191919", lw=0)
pits = samples.drop_duplicates("pit")
axs[1, 0].scatter(pits.x, pits.y, marker="s", c="#191919")
for _, r in pits.iterrows():
    axs[1, 0].annotate(r.pit, (r.x, r.y), xytext=(4, 4), textcoords="offset points", fontsize=8)
axs[0, 0].legend(loc="lower left", fontsize=8)
fig.savefig(work / "fig_site.png", dpi=110)
print("written", work / "site.npz", work / "fig_site.png")
