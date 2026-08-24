#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GOMP_DIR="$ROOT/GOMP"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/home/shubao/isaaclab510/IsaacLab}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_$$}"
RUN_TMP="$ROOT/.runtime_cache/tmp/$RUN_ID"

if [[ ! -x "$ISAACLAB_ROOT/isaaclab.sh" ]]; then
  printf 'Error: cannot find executable isaaclab.sh under ISAACLAB_ROOT=%s\n' "$ISAACLAB_ROOT" >&2
  exit 1
fi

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

# Single-process simulation on one selected physical GPU. Clear inherited CUDA
# remapping so Omniverse and CUDA use the same physical GPU IDs.
ENV_ONLY_GPU="${ENV_ONLY_GPU:-0}"
unset CUDA_VISIBLE_DEVICES

export GOMP_ROBOT_USD="${GOMP_ROBOT_USD:-$ROOT/assets/franka_base/gomp_franka_robotiq_8axis_deletemimic.usd}"
export GOMP_ROBOT_ARTICULATION_ROOT="${GOMP_ROBOT_ARTICULATION_ROOT:-/franka}"
export GOMP_ROBOTIQ_HAS_MIMIC="${GOMP_ROBOTIQ_HAS_MIMIC:-0}"
# The second arm is always present on this branch. These variables only set
# its base transform.
export GOMP_SECOND_ROBOT_POS="${GOMP_SECOND_ROBOT_POS:-0.0,0.9525,0.0}"
export GOMP_SECOND_ROBOT_ROT_WXYZ="${GOMP_SECOND_ROBOT_ROT_WXYZ:-1.0,0.0,0.0,0.0}"
export GOMP_TABLE_USD="${GOMP_TABLE_USD:-/home/shubao/share/Franka/base/franka_lab/lab_table.usd}"
export GOMP_TABLE_HEIGHT="${GOMP_TABLE_HEIGHT:-0.116}"
export GOMP_OBJECT_FILE="${GOMP_OBJECT_FILE:-$GOMP_DIR/data/GOMP_USD/seen_custom.json}"
export GOMP_TARGET_POSE_FILE="${GOMP_TARGET_POSE_FILE:-$GOMP_DIR/data/GOMP_USD/target_poses.example.json}"
export GOMP_ROBOTIQ_CLOSED_POS_DEG="${GOMP_ROBOTIQ_CLOSED_POS_DEG:-46.0}"
export GOMP_ROBOTIQ_STIFFNESS="${GOMP_ROBOTIQ_STIFFNESS:-5000.0}"
export GOMP_ROBOTIQ_DAMPING="${GOMP_ROBOTIQ_DAMPING:-500.0}"
export GOMP_ROBOTIQ_MAX_FORCE="${GOMP_ROBOTIQ_MAX_FORCE:-30.0}"
export GOMP_EE_OFFSET_POS="${GOMP_EE_OFFSET_POS:-0.0,0.0,0.14}"
export GOMP_FORCE_RECOMPUTE_GRASPS="${GOMP_FORCE_RECOMPUTE_GRASPS:-0}"
export GOMP_ALLOW_GRASP_CACHE_FALLBACK="${GOMP_ALLOW_GRASP_CACHE_FALLBACK:-0}"
export GOMP_VISUALIZE_OPERATE_RANGE="${GOMP_VISUALIZE_OPERATE_RANGE:-0}"
export GOMP_VISUALIZE_TARGET_POSITION="${GOMP_VISUALIZE_TARGET_POSITION:-0}"
export GOMP_PRINT_EPISODE_RESULTS="${GOMP_PRINT_EPISODE_RESULTS:-0}"

unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_EXE CONDA_PYTHON_EXE VIRTUAL_ENV PYTHONHOME PYTHONPATH
export PYTHONPATH="$ISAACLAB_ROOT/source/isaaclab:$ISAACLAB_ROOT/source/isaaclab_rl:$ISAACLAB_ROOT/source/isaaclab_tasks"

TORCH_SITE_PACKAGES="$ISAACLAB_ROOT/_isaac_sim/kit/python/lib/python3.11/site-packages"
export LD_LIBRARY_PATH="$TORCH_SITE_PACKAGES/triton/backends/nvidia/lib/cupti:$TORCH_SITE_PACKAGES/torch/lib:$TORCH_SITE_PACKAGES/nvidia/cusparselt/lib:$TORCH_SITE_PACKAGES/nvidia/cudnn/lib:$TORCH_SITE_PACKAGES/nvidia/nccl/lib:$TORCH_SITE_PACKAGES/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

ARGS=(
  --task "${TASK:-Isaac-Franka-GOMP-Tea}"
  --num_envs "${NUM_ENVS:-1024}"
  --num_steps "${NUM_STEPS:-0}"
  --seed "${SEED:-123}"
  --action_mode "${ACTION_MODE:-zero}"
  --print_interval "${PRINT_INTERVAL:-100}"
  --device "cuda:$ENV_ONLY_GPU"
)

if [[ "${HEADLESS:-1}" != "0" ]]; then
  ARGS+=(--headless)
fi

printf '[ENV_ONLY] Selected physical GPU: %s; environments: %s; steps: %s; headless: %s\n' \
  "$ENV_ONLY_GPU" "${NUM_ENVS:-1024}" "${NUM_STEPS:-0}" "${HEADLESS:-1}"

cd "$GOMP_DIR"
exec "$ISAACLAB_ROOT/isaaclab.sh" -p scripts/run_env_only.py "${ARGS[@]}" "$@"
