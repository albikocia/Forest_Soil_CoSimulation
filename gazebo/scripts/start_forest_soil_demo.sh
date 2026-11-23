#!/usr/bin/env bash
# Forest Soil Co-Simulation: separate, non-destructive startup helper.
# Place this file inside ~/Gazebo_Environment/scripts/ and run it from WSL.
# It leaves the original Gazebo project and Python sources unchanged.
set -Eeuo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOIL_DIR="$(cd "$PROJECT_DIR/../soil_gpr" && pwd)"
LOG_DIR="${PROJECT_DIR}/logs/forest_soil_demo"
CONTAINERS=(forest-soil-demo-gazebo forest-soil-demo-bridge forest-soil-demo-gpr forest-soil-demo-soil)

cd "$PROJECT_DIR"

if [[ ! -d "$SOIL_DIR/outputs/spatial_soil/fdtd_traces" ]]; then
  echo "ERROR: Prepared regional GPR CSV directory not found: $SOIL_DIR/outputs/spatial_soil/fdtd_traces" >&2
  exit 1
fi
if [[ ! -f "$SOIL_DIR/forest_soil_gpr/ros_spatial_gpr_publisher.py" ]]; then
  echo "ERROR: Spatial GPR publisher is missing in $SOIL_DIR/forest_soil_gpr" >&2
  exit 1
fi
if ! command -v docker >/dev/null 2>&1 || ! docker compose version >/dev/null 2>&1; then
  echo "ERROR: Docker Compose is unavailable. Start Docker Desktop and retry." >&2
  exit 1
fi

case "${1:-start}" in
  status)
    echo "Forest Soil demo containers (if running):"
    docker ps --format 'table {{.Names}}\t{{.Status}}' | grep -E '^NAMES|^forest-soil-demo-' || true
    exit 0
    ;;
  start) ;;
  *)
    echo "Usage: bash scripts/start_forest_soil_demo.sh [start|status]" >&2
    exit 2
    ;;
esac

# Avoid duplicate Gazebo worlds and competing soil/GPR publishers.
if docker ps --format '{{.Names}}' | grep -Eq '^(gazebo_environment-robot-vision-run-|forest-soil-demo-)'; then
  echo "ERROR: An existing Gazebo/ROS2 project container is running." >&2
  echo "Do not run two demos together. Stop the CURRENT demo safely first, then retry." >&2
  echo "This helper did not stop or change any running process." >&2
  exit 1
fi

mkdir -p "$LOG_DIR"
export USER_UID="$(id -u)"
export USER_GID="$(id -g)"
export USER="${USER:-$(id -un)}"
export XAUTHORITY="${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority}"
if command -v xhost >/dev/null 2>&1; then
  xhost +SI:localuser:"$(id -un)" >/dev/null 2>&1 || true
fi

cleanup() {
  trap - EXIT INT TERM
  echo
  echo "Stopping only Forest Soil demo containers (not CVAT or unrelated Docker services)..."
  for name in "${CONTAINERS[@]}"; do
    if docker ps -a --format '{{.Names}}' | grep -Fxq "$name"; then
      docker stop --time 10 "$name" >/dev/null 2>&1 || true
      docker rm -f "$name" >/dev/null 2>&1 || true
    fi
  done
  echo "Demo stopped. Logs remain in: $LOG_DIR"
}
trap cleanup EXIT INT TERM

start_job() {
  local name="$1"
  local log_file="$2"
  shift 2
  "$@" >"$LOG_DIR/$log_file" 2>&1 &
  echo "$name: started; log $LOG_DIR/$log_file"
}

# Original vegetation/Scout launch identified from docker_run_scout_bumper_vegetation.sh.
# The named container lets this helper stop ONLY its own Gazebo instance.
start_job Gazebo gazebo.log \
  docker compose run --rm -T --name forest-soil-demo-gazebo robot-vision \
  bash -lc 'source /opt/ros/jazzy/setup.bash && source /workspace/install/setup.bash && ros2 launch ros_gz_lehrforst_sim scout_bumper_vegetation.launch.xml'

# Run the two ROS nodes from the unchanged project folder mounted read-only.
start_job Robot-soil-bridge bridge.log \
  docker compose run --rm -T --name forest-soil-demo-bridge --user 1002:1002 -e ROS_LOG_DIR=/tmp \
  -e HOME=/tmp -e PYTHONPATH=/soil -v "$SOIL_DIR:/soil:ro" robot-vision \
  bash -lc 'source /opt/ros/jazzy/setup.bash && python3 -m forest_soil_gpr.ros_robot_soil_bridge'

start_job Spatial-GPR-publisher spatial_gpr.log \
  docker compose run --rm -T --name forest-soil-demo-gpr --user 1002:1002 -e ROS_LOG_DIR=/tmp \
  -e HOME=/tmp -e PYTHONPATH=/soil -v "$SOIL_DIR:/soil:ro" robot-vision \
  bash -lc 'source /opt/ros/jazzy/setup.bash && python3 -m forest_soil_gpr.ros_spatial_gpr_publisher'

echo
echo "When the Gazebo window opens, make sure simulation is UNPAUSED (orange pause icon)."
echo "Check that the Scout is visible. If Gazebo failed, inspect: $LOG_DIR/gazebo.log"
read -r -p 'Press Enter AFTER Gazebo is running and unpaused, to start the 14-day soil sequence... ' _

start_job Soil-timeline soil.log \
  docker compose run --rm -T --name forest-soil-demo-soil --user 1002:1002 -e ROS_LOG_DIR=/tmp \
  -e HOME=/tmp -e PYTHONPATH=/soil -v "$SOIL_DIR:/soil:ro" robot-vision \
  bash -lc 'source /opt/ros/jazzy/setup.bash && python3 -m forest_soil_gpr.ros_publisher --csv /soil/outputs/example/daily_summary.csv --seconds-per-day 10'

echo
echo "Demo running. Look for 'Selected ... Day ...' in: $LOG_DIR/spatial_gpr.log"
echo "To watch that log from another WSL terminal: tail -f '$LOG_DIR/spatial_gpr.log'"
echo "Press Ctrl+C HERE to stop ONLY this demo's containers."

# Keep the supervisor active even after the finite soil sequence ends.
while true; do sleep 2; done
