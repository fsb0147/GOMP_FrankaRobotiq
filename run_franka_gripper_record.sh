#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAACLAB_ROOT="/home/shubao/isaaclab510/IsaacLab"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_$$}"
RUN_TMP="$ROOT/.runtime_cache/tmp/$RUN_ID"

mkdir -p \
  "$ROOT/.runtime_cache/xdg_cache" \
  "$ROOT/.runtime_cache/xdg_data" \
  "$ROOT/.runtime_cache/xdg_config" \
  "$ROOT/.runtime_cache/omni_user" \
  "$ROOT/.runtime_cache/omni_cache" \
  "$ROOT/.runtime_cache/omni_data" \
  "$ROOT/.runtime_cache/omni_logs" \
  "$RUN_TMP" \
  "$ROOT/logs"

export XDG_CACHE_HOME="$ROOT/.runtime_cache/xdg_cache"
export XDG_DATA_HOME="$ROOT/.runtime_cache/xdg_data"
export XDG_CONFIG_HOME="$ROOT/.runtime_cache/xdg_config"
export OMNI_USER_DIR="$ROOT/.runtime_cache/omni_user"
export OMNI_CACHE_DIR="$ROOT/.runtime_cache/omni_cache"
export OMNI_DATA_DIR="$ROOT/.runtime_cache/omni_data"
export OMNI_LOG_DIR="$ROOT/.runtime_cache/omni_logs"
export TMPDIR="$RUN_TMP"

cd "$ROOT"
exec "$ISAACLAB_ROOT/isaaclab.sh" -p GOMP/scripts/record_franka_gripper.py \
  --usd_path "/home/shubao/share/Franka/base/gomp_franka/gomp_franka.usd" \
  --output "$ROOT/logs/franka_gripper_joint_data_${RUN_ID}.csv" \
  "$@"
