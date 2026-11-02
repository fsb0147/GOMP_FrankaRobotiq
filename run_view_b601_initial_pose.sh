#!/usr/bin/env bash
set -euo pipefail
PREVIEW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DISPLAY="${DISPLAY:-:1}"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-1}"
export GOMP_ROBOT_USD="$PREVIEW_ROOT/GOMP/data/Rebot601/reBot_B601_RS/reBot_B601_RS.usda"
export GOMP_ROBOT_ARTICULATION_ROOT="/Geometry/base_link"
export GOMP_B601_ARM_INIT_RAD="${GOMP_B601_ARM_INIT_RAD:-0,0,0,0,0,0}"
export GOMP_SINGLE_ARM=1
export GOMP_ROBOT_POS="${GOMP_ROBOT_POS:-0.0,0.70,0.0}"
export GOMP_ROBOT_ROT_WXYZ="${GOMP_ROBOT_ROT_WXYZ:-1.0,0.0,0.0,0.0}"
export GOMP_EE_OFFSET_POS="${GOMP_EE_OFFSET_POS:--0.03,0.0,0.0}"
export GOMP_TABLE_USD="${GOMP_TABLE_USD:-$PREVIEW_ROOT/GOMP/data/Rebot601/object_table/object_table.usd}"
export GOMP_TABLE_POS="${GOMP_TABLE_POS:-0.11,0.35,0.01}"
unset GOMP_COMBINED_SCENE_USD
cd "$PREVIEW_ROOT/GOMP"
exec "${ISAACLAB_ROOT:-/home/shubao/isaaclab510/IsaacLab}/isaaclab.sh" -p scripts/view_b601_initial_pose.py --device cuda:0 "$@"
