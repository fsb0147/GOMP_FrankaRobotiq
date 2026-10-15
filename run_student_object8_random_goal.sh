#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GOMP_DIR="$ROOT/GOMP"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/home/shubao/isaaclab510/IsaacLab}"

if [[ ! -x "$ISAACLAB_ROOT/isaaclab.sh" ]]; then
  echo "Cannot find Isaac Lab launcher: $ISAACLAB_ROOT/isaaclab.sh" >&2
  exit 1
fi

CHECKPOINT="${CHECKPOINT:-$GOMP_DIR/logs/rsl_rl/franka_gomp/2026-10-14_16-57-24_B601-Student-Distill-NVDRLocal-Teacher14999-Roll0-Yaw20-192Total-2GPU-20K-Seed123/model_3000.pt}"
if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Student checkpoint not found: $CHECKPOINT" >&2
  echo "Set CHECKPOINT=/absolute/path/to/model_N.pt to choose another checkpoint." >&2
  exit 1
fi

export DISPLAY="${DISPLAY:-:1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NVDR_DEVICE="${NVDR_DEVICE:-cuda:1}"
export GOMP_OBJECT_FILE="$GOMP_DIR/data/GOMP_USD/object_8_single.json"
export GOMP_TARGET_POSE_FILE="${GOMP_TARGET_POSE_FILE:-$GOMP_DIR/data/GOMP_USD/target_poses.example.json}"
export GOMP_NUM_CONFIGURED_TARGET_YAWS="${GOMP_NUM_CONFIGURED_TARGET_YAWS:-20}"
export GOMP_FIXED_OBJECT_INIT_XY=1
export GOMP_LOG_RESET_TARGETS=1
export GOMP_FIXED_ROLL_DEG="${GOMP_FIXED_ROLL_DEG:-0}"
export GOMP_FORCE_RECOMPUTE_GRASPS=0
export GOMP_ALLOW_GRASP_CACHE_FALLBACK=1
export GOMP_INIT_POS_CURRICULUM=0
export GOMP_SINGLE_ARM=1
export GOMP_ROBOT_USD="${GOMP_ROBOT_USD:-$GOMP_DIR/data/Rebot601/reBot_B601_RS/reBot_B601_RS.usda}"
export GOMP_ROBOT_ARTICULATION_ROOT="${GOMP_ROBOT_ARTICULATION_ROOT:-/Geometry/base_link}"
export GOMP_B601_ARM_INIT_RAD="${GOMP_B601_ARM_INIT_RAD:-0,0,0,0,0,0}"
export GOMP_ROBOT_POS="${GOMP_ROBOT_POS:-0.0,0.70,0.0}"
export GOMP_ROBOT_ROT_WXYZ="${GOMP_ROBOT_ROT_WXYZ:-1.0,0.0,0.0,0.0}"
export GOMP_TABLE_USD="${GOMP_TABLE_USD:-$GOMP_DIR/data/Rebot601/object_table/object_table.usd}"
export GOMP_TABLE_POS="${GOMP_TABLE_POS:-0.11,0.35,0.01}"
export GOMP_TABLE_HEIGHT="${GOMP_TABLE_HEIGHT:-0.0}"
export GOMP_OPERATE_RANGE="${GOMP_OPERATE_RANGE:-0.15,0.20,0.60,1.20}"
export GOMP_OBJECT_BEGIN_Y="${GOMP_OBJECT_BEGIN_Y:-0.70}"
export GOMP_EE_OFFSET_POS="${GOMP_EE_OFFSET_POS:--0.03,0.0,0.0}"
export GOMP_VISUALIZE_OPERATE_RANGE="${GOMP_VISUALIZE_OPERATE_RANGE:-1}"
export GOMP_VISUALIZE_TARGET_POSITION="${GOMP_VISUALIZE_TARGET_POSITION:-1}"
export GOMP_PRINT_EPISODE_RESULTS="${GOMP_PRINT_EPISODE_RESULTS:-1}"

VIDEO_DIR="${VIDEO_DIR:-$ROOT/inference_env_videos/Student_Object8_RandomGoal_$(date +%Y%m%d_%H%M%S)}"
NUM_ENVS="${NUM_ENVS:-1}"
SEED="${SEED:-123}"

cd "$GOMP_DIR"
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_EXE CONDA_PYTHON_EXE VIRTUAL_ENV PYTHONHOME PYTHONPATH

echo "Student checkpoint: $CHECKPOINT"
echo "Object dataset: $GOMP_OBJECT_FILE (object id 8)"
echo "Fixed initial XY: (0.50, ${GOMP_OBJECT_BEGIN_Y}); random target XY in ${GOMP_OPERATE_RANGE}"
echo "Per-environment video output: $VIDEO_DIR"

exec "$ISAACLAB_ROOT/isaaclab.sh" -p scripts/play_ppo.py \
  --task Isaac-Franka-GOMP-Stu \
  --num_envs "$NUM_ENVS" \
  --checkpoint "$CHECKPOINT" \
  --seed "$SEED" \
  --record_env_videos \
  --record_env_videos_dir "$VIDEO_DIR" \
  --record_env_video_width 960 \
  --record_env_video_height 540 \
  --record_env_video_fps 10 \
  --record_env_camera_eye 1.4 0.70 1.2 \
  --record_env_camera_target 0.40 0.70 0.15 \
  --real-time
