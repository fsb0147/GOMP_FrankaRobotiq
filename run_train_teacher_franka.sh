#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GOMP_DIR="$ROOT/GOMP"
DEFAULT_ISAACLAB_ROOT="$(cd "$ROOT/../../.." && pwd)"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$DEFAULT_ISAACLAB_ROOT}"
if [[ ! -x "$ISAACLAB_ROOT/isaaclab.sh" && -x "$DEFAULT_ISAACLAB_ROOT/isaaclab.sh" ]]; then
  printf 'Ignoring invalid ISAACLAB_ROOT=%s; using %s\n' "$ISAACLAB_ROOT" "$DEFAULT_ISAACLAB_ROOT" >&2
  ISAACLAB_ROOT="$DEFAULT_ISAACLAB_ROOT"
fi
if [[ ! -x "$ISAACLAB_ROOT/isaaclab.sh" ]]; then
  printf 'Error: cannot find executable isaaclab.sh under ISAACLAB_ROOT=%s\n' "$ISAACLAB_ROOT" >&2
  exit 1
fi
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_$$}"
RUN_TMP="$ROOT/.runtime_cache/tmp/$RUN_ID"

mkdir -p \
  "$ROOT/.hf_cache" \
  "$ROOT/.runtime_cache/xdg_cache" \
  "$ROOT/.runtime_cache/xdg_data" \
  "$ROOT/.runtime_cache/xdg_config" \
  "$ROOT/.runtime_cache/omni_user" \
  "$ROOT/.runtime_cache/omni_cache" \
  "$ROOT/.runtime_cache/omni_data" \
  "$ROOT/.runtime_cache/omni_logs" \
  "$RUN_TMP"

export HF_HOME="$ROOT/.hf_cache"
export HUGGINGFACE_HUB_CACHE="$ROOT/.hf_cache/hub"
export XDG_CACHE_HOME="$ROOT/.runtime_cache/xdg_cache"
export XDG_DATA_HOME="$ROOT/.runtime_cache/xdg_data"
export XDG_CONFIG_HOME="$ROOT/.runtime_cache/xdg_config"
export OMNI_USER_DIR="$ROOT/.runtime_cache/omni_user"
export OMNI_CACHE_DIR="$ROOT/.runtime_cache/omni_cache"
export OMNI_DATA_DIR="$ROOT/.runtime_cache/omni_data"
export OMNI_LOG_DIR="$ROOT/.runtime_cache/omni_logs"
export TMPDIR="$RUN_TMP"
export TERM="${TERM:-xterm}"
# Default to the no-mimic Franka/Robotiq USD and the lab table.
# Only finger_joint is actively driven; the original GOMP object set is unchanged.
export GOMP_ROBOT_USD="${GOMP_ROBOT_USD:-/home/shubao/isaaclab510/IsaacLab/test_GOMP/beifen/GOMP_Robotiq/assets/franka_base/gomp_franka_robotiq_8axis_deletemimic.usd}"
export GOMP_ROBOT_ARTICULATION_ROOT="${GOMP_ROBOT_ARTICULATION_ROOT:-/franka}"
export GOMP_ROBOTIQ_HAS_MIMIC="${GOMP_ROBOTIQ_HAS_MIMIC:-0}"
export GOMP_ROBOT_POS="${GOMP_ROBOT_POS:-0.0,0.9525,0.0}"
export GOMP_ROBOT_ROT_WXYZ="${GOMP_ROBOT_ROT_WXYZ:-1.0,0.0,0.0,0.0}"
export GOMP_SINGLE_ARM=1
export GOMP_INIT_POS_CURRICULUM="${GOMP_INIT_POS_CURRICULUM:-1}"
# Object reset centre in the right-arm work area. The reset event derives
# its XY offsets from the configured operating box.
export GOMP_OBJECT_BEGIN_Y="${GOMP_OBJECT_BEGIN_Y:-0.9525}"
export GOMP_TABLE_USD="${GOMP_TABLE_USD:-/home/shubao/share/Franka/base/franka_lab/lab_table.usd}"
export GOMP_TABLE_HEIGHT="${GOMP_TABLE_HEIGHT:-0.116}"
export GOMP_OBJECT_FILE="${GOMP_OBJECT_FILE:-/home/shubao/isaaclab510/IsaacLab/test_GOMP/beifen/GOMP_Robotiq/GOMP/data/GOMP_USD/seen_custom.json}"
export GOMP_ROBOTIQ_CLOSED_POS_DEG="${GOMP_ROBOTIQ_CLOSED_POS_DEG:-46.0}"
export GOMP_ROBOTIQ_STIFFNESS="${GOMP_ROBOTIQ_STIFFNESS:-5000.0}"
export GOMP_ROBOTIQ_DAMPING="${GOMP_ROBOTIQ_DAMPING:-500.0}"
export GOMP_ROBOTIQ_MAX_FORCE="${GOMP_ROBOTIQ_MAX_FORCE:-30.0}"
export GOMP_EE_OFFSET_POS="${GOMP_EE_OFFSET_POS:-0.0,0.0,0.14}"
export GOMP_ALLOW_GRASP_CACHE_FALLBACK="${GOMP_ALLOW_GRASP_CACHE_FALLBACK:-1}"
export GOMP_FORCE_RECOMPUTE_GRASPS="${GOMP_FORCE_RECOMPUTE_GRASPS:-1}"

# Avoid mixing an active conda/venv Python with Isaac Sim's bundled Python.
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_EXE CONDA_PYTHON_EXE VIRTUAL_ENV PYTHONHOME PYTHONPATH

# Prefer the local IsaacLab sources for this workspace even if the kit env has stale editable installs.
export PYTHONPATH="$ISAACLAB_ROOT/source/isaaclab:$ISAACLAB_ROOT/source/isaaclab_rl:$ISAACLAB_ROOT/source/isaaclab_tasks"

# Ensure bundled PyTorch can find its NVIDIA shared libraries inside the Isaac Sim kit environment.
TORCH_SITE_PACKAGES="$ISAACLAB_ROOT/_isaac_sim/kit/python/lib/python3.11/site-packages"
export LD_LIBRARY_PATH="$TORCH_SITE_PACKAGES/triton/backends/nvidia/lib/cupti:$TORCH_SITE_PACKAGES/torch/lib:$TORCH_SITE_PACKAGES/nvidia/cusparselt/lib:$TORCH_SITE_PACKAGES/nvidia/cudnn/lib:$TORCH_SITE_PACKAGES/nvidia/nccl/lib:$TORCH_SITE_PACKAGES/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cd "$GOMP_DIR"

NUM_GPUS="${NUM_GPUS:-1}"
if ! [[ "$NUM_GPUS" =~ ^[0-9]+$ ]] || (( NUM_GPUS < 1 )); then
  printf 'Error: NUM_GPUS must be a positive integer, got: %s\n' "$NUM_GPUS" >&2
  exit 1
fi

DEFAULT_NUM_ENVS="${DEFAULT_NUM_ENVS:-1024}"
if (( NUM_GPUS > 1 )); then
  DEFAULT_NUM_ENVS="${DEFAULT_NUM_ENVS_MULTI:-512}"
fi

ARGS=(
  --task "${TASK:-Isaac-Franka-GOMP-Tea}"
  --num_envs "${NUM_ENVS:-$DEFAULT_NUM_ENVS}"
  --max_iterations "${MAX_ITERATIONS:-15000}"
  --logger "${LOGGER:-tensorboard}"
  --log_project_name "${LOG_PROJECT_NAME:-GOMP}"
  --run_name "${RUN_NAME:-GOMP-Tea}"
  --nvdr_device "${NVDR_DEVICE:-cuda:0}"
)

if [[ "${HEADLESS:-1}" != "0" ]]; then
  ARGS+=(--headless)
fi

if (( NUM_GPUS > 1 )); then
  ARGS+=(--distributed)
  exec "$ISAACLAB_ROOT/isaaclab.sh" -p -m torch.distributed.run \
    --nnodes=1 \
    --nproc_per_node="$NUM_GPUS" \
    --master_port="${MASTER_PORT:-29500}" \
    scripts/train_ppo.py "${ARGS[@]}" "$@"
fi

exec "$ISAACLAB_ROOT/isaaclab.sh" -p scripts/train_ppo.py "${ARGS[@]}" "$@"
