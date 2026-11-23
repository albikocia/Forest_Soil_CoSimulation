# Forest Soil Co-Simulation

TU Wien - Robot Vision Project

## Project Goal

Simulate ground-penetrating radar (GPR) responses beneath
a forest based on soil type, compaction, water balance,
and an above-ground Gazebo simulation.

## Implemented Work

### Soil and Water-Balance Model

- Developed a two-layer Python soil model.
- Considered soil composition, bulk density, porosity,
  and volumetric soil moisture.
- Simulated rainfall, infiltration, evapotranspiration,
  runoff, and drainage.
- Generated a 14-day soil moisture evolution scenario.

### GPR Simulation Using gprMax

- Generated gprMax FDTD simulations for different soil conditions.
- Investigated moisture, soil composition, and bulk density.
- Generated comparison graphs and numerical metrics.
- Completed 42 precomputed regional/day GPR simulations
  covering three soil regions over 14 days.

### Gazebo and ROS 2 Integration

- Used a Gazebo forest environment with a Scout robot.
- Connected robot position information to the soil model
  through ROS 2.
- Selected corresponding precomputed GPR waveforms based
  on the robot position and simulated soil day.
- Tested a Gazebo-clock-driven synthetic weather workflow.

## Validation

- Five Python unit tests passed.
- Completed soil moisture and water-balance experiments.
- Generated gprMax sensitivity graphs.
- Verified GPR waveform selection with 1,559 FDTD
  receiver samples per waveform.
- Successfully tested the integrated weather-soil-GPR
  workflow for three simulated days.

## Repository Structure

- soil_gpr/ - Soil model, gprMax code, scenarios,
  simulation outputs, graphs, and tests.
- gazebo/ - Gazebo forest, Scout robot, ROS 2 integration,
  Docker configuration, and scripts.

## Testing

Run the soil-model tests from the repository root:

    cd soil_gpr
    python3 -m unittest discover -s tests -v

## Gazebo Demonstration

In the configured ROS 2 Jazzy, Gazebo Harmonic,
and Docker environment:

    cd gazebo
    bash scripts/start_forest_soil_demo.sh

The automated demonstration worked in the original
development environment. Reproduction from a fresh
clone has not yet been independently verified.

## Limitations

Weather data are synthetic and synchronized with Gazebo
simulation time.

GPR waveforms are precomputed with gprMax and selected
during simulation rather than recalculated continuously.

The results have not been validated against real
forest measurements.

## Attribution

The Gazebo environment builds upon existing ROS 2 and
Gazebo work from HCAI Lab Vienna:

https://github.com/hcai-lab-vienna/ros_gz_sim

The original license and documentation are preserved in
gazebo/ros_gz_lehrforst_sim/.

The soil, water-balance, and GPR co-simulation components
were developed as part of this project.
