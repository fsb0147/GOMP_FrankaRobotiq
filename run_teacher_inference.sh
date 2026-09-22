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

# Match the current 8-axis no-mimic training environment.
export GOMP_ROBOT_USD="${GOMP_ROBOT_USD:-$ROOT/assets/franka_base/gomp_franka_robotiq_8axis_deletemimic.usd}"
export GOMP_ROBOT_ARTICULATION_ROOT="${GOMP_ROBOT_ARTICULATION_ROOT:-/franka}"
export GOMP_ROBOTIQ_HAS_MIMIC="${GOMP_ROBOTIQ_HAS_MIMIC:-0}"
export GOMP_ROBOT_POS="${GOMP_ROBOT_POS:-0.0,0.9525,0.0}"
export GOMP_ROBOT_ROT_WXYZ="${GOMP_ROBOT_ROT_WXYZ:-1.0,0.0,0.0,0.0}"
export GOMP_TABLE_USD="${GOMP_TABLE_USD:-/home/shubao/share/Franka/base/franka_lab/lab_table.usd}"
export GOMP_TABLE_HEIGHT="${GOMP_TABLE_HEIGHT:-0.116}"
export GOMP_OBJECT_FILE="${GOMP_OBJECT_FILE:-$GOMP_DIR/data/GOMP_USD/seen_custom.json}"
export GOMP_ROBOTIQ_CLOSED_POS_DEG="${GOMP_ROBOTIQ_CLOSED_POS_DEG:-46.0}"
export GOMP_ROBOTIQ_STIFFNESS="${GOMP_ROBOTIQ_STIFFNESS:-5000.0}"
export GOMP_ROBOTIQ_DAMPING="${GOMP_ROBOTIQ_DAMPING:-500.0}"
export GOMP_ROBOTIQ_MAX_FORCE="${GOMP_ROBOTIQ_MAX_FORCE:-30.0}"
export GOMP_EE_OFFSET_POS="${GOMP_EE_OFFSET_POS:-0.0,0.0,0.14}"
export GOMP_FORCE_RECOMPUTE_GRASPS="${GOMP_FORCE_RECOMPUTE_GRASPS:-1}"
export GOMP_ALLOW_GRASP_CACHE_FALLBACK="${GOMP_ALLOW_GRASP_CACHE_FALLBACK:-0}"
export GOMP_PRINT_EPISODE_RESULTS="${GOMP_PRINT_EPISODE_RESULTS:-1}"
export GOMP_VISUALIZE_OPERATE_RANGE="${GOMP_VISUALIZE_OPERATE_RANGE:-1}"
export GOMP_VISUALIZE_TARGET_POSITION="${GOMP_VISUALIZE_TARGET_POSITION:-1}"

HEADLESS="${HEADLESS:-0}"
VIDEO="${VIDEO:-1}"
VIDEO_LENGTH="${VIDEO_LENGTH:-500}"
NUM_ENVS="${NUM_ENVS:-1}"
TASK="${TASK:-Isaac-Franka-GOMP-Tea}"
MODEL_RUN_DIR="${MODEL_RUN_DIR:-$GOMP_DIR/logs/rsl_rl/franka_gomp/2026-07-22_18-14-27_robotiq_independent_goal_mb2_2gpu_1024env_seed123_20000iter}"
CHECKPOINT="${CHECKPOINT:-$MODEL_RUN_DIR/model_7000.pt}"

if [[ -z "${CHECKPOINT:-}" ]]; then
  if [[ ! -d "$MODEL_RUN_DIR" ]]; then
    printf 'Error: model run directory does not exist: %s\n' "$MODEL_RUN_DIR" >&2
    exit 1
  fi
  CHECKPOINT="$(find "$MODEL_RUN_DIR" -maxdepth 1 -type f -name 'model_*.pt' -printf '%p\n' | sort -V | tail -n 1)"
fi
if [[ -z "$CHECKPOINT" || ! -f "$CHECKPOINT" ]]; then
  printf 'Error: no valid model checkpoint found: %s\n' "${CHECKPOINT:-<empty>}" >&2
  printf 'Set CHECKPOINT=/absolute/path/to/model_N.pt to select one explicitly.\n' >&2
  exit 1
fi
CHECKPOINT="$(realpath "$CHECKPOINT")"

ARGS=(
  --task "$TASK"
  --num_envs "$NUM_ENVS"
  --checkpoint "$CHECKPOINT"
  --real-time
  --disable_fabric
)

if [[ "$HEADLESS" != "0" ]]; then
  ARGS+=(--headless)
fi

if [[ "$VIDEO" != "0" ]]; then
  ARGS+=(--video --video_length "$VIDEO_LENGTH")
fi

printf 'Using inference checkpoint: %s\n' "$CHECKPOINT"
printf 'Inference task: %s; environments: %s; headless: %s\n' "$TASK" "$NUM_ENVS" "$HEADLESS"

# Avoid mixing an active conda/venv Python with Isaac Sim's bundled Python.
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_EXE CONDA_PYTHON_EXE VIRTUAL_ENV PYTHONHOME PYTHONPATH

cd "$GOMP_DIR"
exec "$ISAACLAB_ROOT/isaaclab.sh" -p scripts/play_ppo.py "${ARGS[@]}" "$@"
