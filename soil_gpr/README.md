# Forest Soil Co-Simulation with gprMax

**Independent TU Wien Robot Vision project prototype.** It is **not** part of
`Albi_Kocia_Robot_Vision`, nor does it require that forest/Gazebo repository.

The project answers four research questions:

1. **What is the soil made of?** Configurable sand/clay/silt fractions, bulk
   density, particle density, porosity and upper/lower soil horizons.
2. **How much water is present?** Volumetric water content is tracked daily.
   A mass-conserving bucket model tracks rain, runoff, infiltration,
   evaporation/transpiration demand, and deep drainage.
3. **How does soil influence radar?** A CRIM dielectric approximation offers
   a fast *illustrative* preview. Actual GPR response is computed separately
   with gprMax's dispersive Peplinski soil model and FDTD solver.
4. **How does it change over time?** Every simulated day generates a new
   moisture-dependent gprMax `.in` scene. Multiple FDTD output traces can be
   compared to study moisture-dependent radar responses.

## Scientific scope and limitations

- All supplied weather and soil values are **synthetic demonstration data**.
  They are *not measurements* from Lehrforst, the Scout robot or a GPR sensor.
- The bucket model is simplified and not calibrated. No surface-water routing,
  root/soil feedback, temperature effects, hysteresis or lateral groundwater
  dynamics are represented.
- The gprMax scene is a small **15 × 15 × 10 cm** local soil sample, not a
  full 3-D forest. It uses two 3.4 cm and 3.6 cm dielectric regions as
  *scaled representatives* of the deeper hydrological soil horizons.
- `preview_traces/*.csv` are analytic Fresnel/Ricker visualizations only.
  **They are not computed by gprMax** and must not be presented as FDTD results.
- For physically supported conclusions, choose meaningful material properties,
  calibrate against measured soil/rainfall/GPR data, perform mesh/convergence
  checks and validate against experimental results with your supervisor.

## Requirements

- Python **3.12** recommended (3.11–3.13 supported by gprMax 4.0.1).
- For the quick simulation: Python standard library; `matplotlib` is optional
  for a PNG plot.
- For genuine radar simulation: **gprMax 4.0.1** installed in a compatible
  environment. This is a separate installation from the existing ROS Docker.
- Optional: `torch` for a minimal educational surrogate of the *preview*, and
  ROS 2 Jazzy `rclpy`/`std_msgs` for publishing the state to a ROS topic.

## Install on Windows in a fresh virtual environment

Open **PowerShell** in this extracted folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

For actual gprMax FDTD (large, slower simulation):

```powershell
.\.venv\Scripts\python.exe -m pip install gprMax==4.0.1
.\.venv\Scripts\python.exe -m gprMax --help
```

If a compatible wheel is unavailable, follow the official installation guide
instead of forcing a source build. You can use the same project folder from
Ubuntu with a separate Python 3.12 environment if preferred.

## Run the independent soil/hydrology model and generate GPR inputs

From the folder containing this README:

```powershell
.\.venv\Scripts\python.exe -m forest_soil_gpr
```

Results:

```
outputs/example/
  daily_summary.csv                  Daily weather, moisture, dielectric, fluxes
  moisture_and_dielectric.png        Visual comparison (if matplotlib installed)
  preview_traces/day_001.csv         Fast illustrative signal, NOT actual gprMax
  ...
  gprmax_inputs/soil_day_001.in      Real gprMax input model for day 1
  ...
  run_metadata.json                  Provenance and model disclaimers
```

To execute gprMax for the first **two days** (this can take time):

```powershell
.\.venv\Scripts\python.exe -m forest_soil_gpr --run-gprmax --gprmax-days 2
```

The actual gprMax solver generates `.h5` receiver outputs next to the `.in`
files. Compare the genuine simulated responses with:

```powershell
.\.venv\Scripts\python.exe -m forest_soil_gpr.compare_fdtd outputs/example/gprmax_inputs
```

If the field component is unavailable, inspect the `.h5` receiver outputs
and select an available component with `--component`. gprMax's official plot
utility also supports:

```powershell
.\.venv\Scripts\python.exe -m gprMax.toolboxes.Plotting.plot_Ascan outputs/example/gprmax_inputs/soil_day_001.h5
```

## Change soil composition, compaction and rainfall

Edit `scenarios/example_forest.json`:

- `sand` and `clay` are fractions; silt is calculated as `1 - sand - clay`.
- `bulk_density_g_cm3` is a simplified compaction proxy: higher bulk density
  gives lower pore volume for fixed particle density.
- `moisture` is volumetric fraction (e.g., `0.18` means 18% of soil volume).
- `field_capacity`, `wilting_point`, hydraulic conductivity and daily rain/
  potential ET define the water balance. Values must be plausible for the soil.

Run with your own file:

```powershell
.\.venv\Scripts\python.exe -m forest_soil_gpr --scenario scenarios/example_forest.json --output outputs/trial2
```

Compare multiple cases (sandy vs clayey; compacted vs loose; dry vs rainy).
Document which parameters you changed and why.

## Optional ROS 2 and PyTorch

For ROS 2, `forest_soil_gpr/ros_publisher.py` publishes each day as JSON in a
`std_msgs/msg/String` on `/forest_soil/state`. Run in a ROS 2 Jazzy Python
environment, with the project folder accessible:

```bash
python3 -m forest_soil_gpr.ros_publisher --csv outputs/example/daily_summary.csv
```

This publishes synthetic soil states; it does **not** add an actual GPR sensor
to an existing Gazebo world. Gazebo/GPR positioning can be integrated later.

Optional PyTorch educational surrogate:

```bash
python -m pip install torch
python -m forest_soil_gpr.torch_surrogate
```

It approximates the simple CRIM preview for one soil setting; it is explicitly
**not** a learned gprMax/FDTD emulator or experimentally validated ML model.

## Test and provenance

```bash
python -m unittest discover -s tests -v
```

Sources (official):

- gprMax: https://gprmax.org/
- gprMax installation: https://docs.gprmax.com/en/latest/inc_README.html
- Soil Peplinski and fractal box: https://docs.gprmax.com/en/latest/input_hash_cmds.html
- Example heterogeneous soil: https://github.com/gprMax/gprMax/blob/master/user_models/heterogeneous_soil.in
- gprMax output format: https://docs.gprmax.com/en/latest/output.html

**Academic integrity:** Label all outputs as synthetic, disclose numerical
assumptions and do not claim accuracy until FDTD execution and validation are
complete. Attribution is required for dependencies and any copied figures.
