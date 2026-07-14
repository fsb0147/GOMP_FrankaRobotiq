#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GOMP_DIR="$ROOT/GOMP"
ISAACLAB_ROOT="/home/shubao/isaaclab510/IsaacLab"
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
export GOMP_ROBOT_USD="${GOMP_ROBOT_USD:-$ROOT/franka_urdf2/Franka/Franka.usd}"
export GOMP_ROBOT_ARTICULATION_ROOT="${GOMP_ROBOT_ARTICULATION_ROOT:-/panda_link0}"
export GOMP_FIXED_GRIPPER="${GOMP_FIXED_GRIPPER:-1}"

cd "$GOMP_DIR"

ARGS=(
  --task Isaac-Franka-GOMP-Tea-Unseen \
  --num_envs "${NUM_ENVS:-16}" \
  --checkpoint "$GOMP_DIR/checkpoints/gomp_teacher.pt" \
)

if [[ "${HEADLESS:-1}" != "0" ]]; then
  ARGS+=(--headless)
fi

if [[ "${VIDEO:-1}" != "0" ]]; then
  ARGS+=(--video --video_length "${VIDEO_LENGTH:-200}")
fi

exec "$ISAACLAB_ROOT/isaaclab.sh" -p scripts/play_ppo.py "${ARGS[@]}" "$@"
