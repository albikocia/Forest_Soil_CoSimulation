# forest_gpr — GPR simulation of the soil below the Lehrforst

TU Wien ACIN Robot Vision project 6, "Forest Soil co-simulation".

The pipeline turns the above-ground simulation (Gazebo Lehrforst world: terrain, tree inventory,
robot route), soil measurements and weather into a daily, spatial soil water balance with **SPHY**.
From that it builds **gprMax** models of the soil along a GPR line for chosen survey dates, with
and without compaction by the robot. It also measures how gprMax's runtime depends on the soil
description.

Design decisions, assumptions and the path from field measurements to the model are explained in
**[docs/DESIGN.md](docs/DESIGN.md)**.

## Results at a glance

All figures are produced by the pipeline and are included in `work/` (run on a Windows laptop;
a Linux cloud run gave bit-for-bit identical B-scans). Soil pits, weather, robot route and GPR line
are synthetic placeholders until site measurements are available, so the numbers demonstrate the
chain rather than predict the Lehrforst. Details: [docs/DESIGN.md](docs/DESIGN.md), sections 6 and 7.

**Six gprMax B-scans** (no robot / with robot wheel tracks × three survey dates, 141 traces each, every
trace a full gprMax run):

![B-scans](work/fig_bscans.png)

* **Water balance:** wetter soil slows the wave, so the reflection of the horizon at ≈ 0.55 m arrives
  later: 17.75 ns on the driest date → 18.39 ns on the wettest.
* **Compaction:** under the wheel tracks (≈ 6.0–6.7 m) the denser, wetter soil delays that reflection
  by 427–454 ps; elsewhere the two scenarios are identical.
* **Roots:** diffraction hyperbolas at 5.5–7.7 m.

![Effects](work/fig_bscan_effects.png)

**gprMax runtime vs soil complexity:** the soil *description* (layers, lateral blocks, roots,
dispersive soil model) does not change the run time; water content, depth, frequency and 3-D do,
because they change the number of cells × time steps. Limiting each trace's model to ±2 m around the
antenna cut one B-scan from ≈ 70 min to ≈ 18 min.

![Benchmark](work/fig_benchmark.png)

Inputs: [site](work/fig_site.png) · [SPHY water balance](work/fig_sphy.png) ·
[gprMax model of the line](work/fig_model_traffic_2026-11-28.png) ·
summary: [docs/Forest_GPR_project_summary.pdf](docs/Forest_GPR_project_summary.pdf)

## Setup (Windows)

Double-click `setup\install.cmd`. It installs everything into your user folder:
* micromamba;
* the environment `forestgpr` (PCRaster, GDAL, NumPy, SciPy, pandas, matplotlib, h5py, netCDF4, pyproj);
* gprMax 4;
* SPHY 3.1.1 into `external\SPHY-master`.

## Run

```
run_pipeline.cmd          (or: run_pipeline.cmd quick  -> only 5 traces per B-scan)
run_benchmark.cmd         gprMax runtime study
```

or step by step in the environment (`micromamba run -n forestgpr python <script>`):

| Step | Script | Output in `work/` |
|---|---|---|
| 1 | `01_prepare_site.py` – terrain, canopy, soil maps, wheel tracks | `site.npz`, `fig_site.png` |
| 2 | `02_run_sphy.py` – SPHY for `baseline` and `traffic` | `sphy_*.npz`, `fig_sphy.png` |
| 3 | `03_build_gprmax.py` – soil columns along the line → gprMax input (one small model per trace) | `gprmax/<scenario>_<date>/traces/t*.in`, `fig_model_*.png` |
| 4 | `04_run_gprmax.py [--jobs N] [--gpu] [--max-traces N]` – gprMax B-scans | `gprmax/*/bscan.npz`, `fig_bscans.png`, `fig_bscan_effects.png` |
| 5 | `05_benchmark_gprmax.py` – runtime vs soil complexity | `benchmark/results.csv`, `fig_benchmark.png` |

All settings are in `config.yaml`.

Cost (gprMax 4.0.2): the full pipeline took 1 h 49 min on a laptop with `--jobs 4` (each B-scan ≈ 18 min);
`run_pipeline.cmd quick` takes ≈ 5 min. See DESIGN.md section 6 for the results and section 7 for what drives gprMax's runtime.

## Layout

```
config.yaml            all parameters
data/lehrforst/        terrain mesh + tree inventory from the Gazebo world (real Lehrforst data)
data/*.csv             soil pits, weather, robot route, GPR line (synthetic placeholders, same format as real data)
forestgpr/site.py      Gazebo world -> DEM, slope, canopy cover, land use, wheel tracks
forestgpr/soil.py      soil pits -> SPHY soil maps; SPHY layer water -> horizon water contents
forestgpr/sphy_io.py   SPHY inputs/config/run/outputs
forestgpr/gpr.py       soil columns -> gprMax input; run gprMax; read B-scans
0*_*.py                the five pipeline steps
ros2/                  ROS2 node that records the robot path from Gazebo odometry
tools/                 generator of the placeholder data
setup/                 Windows installer
```

## Data sources and licences

* Lehrforst terrain mesh and tree positions: from the Gazebo package
  [hcai-lab-vienna/ros_gz_sim](https://github.com/hcai-lab-vienna/ros_gz_sim) (Apache-2.0).
* SPHY: FutureWater, GPL-3.0, <https://sphymodel.com>.
* gprMax: Warren, Giannopoulos & Giannakis, GPL-3.0, <https://gprmax.org>.

## References

Terink et al. (2015) SPHY v2.0, *Geosci. Model Dev.* 8, 2009–2034 · Saxton & Rawls (2006) *Soil Sci.
Soc. Am. J.* 70, 1569–1578 · Peplinski, Ulaby & Dobson (1995) *IEEE TGRS* 33, 803–807 · Warren,
Giannopoulos & Giannakis (2016) gprMax, *Comput. Phys. Commun.* 209, 163–170.
