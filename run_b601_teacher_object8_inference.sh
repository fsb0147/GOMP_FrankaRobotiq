#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GOMP_DIR="$ROOT/GOMP"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/home/shubao/isaaclab510/IsaacLab}"

CHECKPOINT="${CHECKPOINT:-$GOMP_DIR/logs/rsl_rl/franka_gomp/2026-10-13_16-19-13_B601-ActionCurriculum-FromModel23000-ResetStd-Roll0-Yaw20-15K-MB8-Seed123/model_14999.pt}"
OBJECT_FILE="${OBJECT_FILE:-$GOMP_DIR/data/GOMP_USD/object_8_single.json}"
TARGET_POSE_FILE="${TARGET_POSE_FILE:-$GOMP_DIR/data/GOMP_USD/target_poses.example.json}"
NUM_ENVS="${NUM_ENVS:-1}"
SEED="${SEED:-123}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/inference_env_videos/B601_Teacher_Object8_$(date +%Y%m%d_%H%M%S)}"

for required_file in "$ISAACLAB_ROOT/isaaclab.sh" "$CHECKPOINT" "$OBJECT_FILE" "$TARGET_POSE_FILE"; do
  if [[ ! -f "$required_file" ]]; then
    printf 'Required file not found: %s\n' "$required_file" >&2
    exit 1
  fi
done
if [[ ! -x "$ISAACLAB_ROOT/isaaclab.sh" ]]; then
  printf 'Isaac Lab launcher is not executable: %s\n' "$ISAACLAB_ROOT/isaaclab.sh" >&2
  exit 1
fi

export DISPLAY="${DISPLAY:-:1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
# CUDA_VISIBLE_DEVICES remaps the selected physical GPU to logical cuda:0.
export NVDR_DEVICE="${NVDR_DEVICE:-cuda:0}"
# Select a subset for camera ablations; the normal/default run uses all views.
export GOMP_NVDR_CAMERA_IDS="${GOMP_NVDR_CAMERA_IDS:-1,2,3}"
# Optional per-camera translation away from the scene along each optical axis.
export GOMP_NVDR_CAMERA_OUTWARD_M="${GOMP_NVDR_CAMERA_OUTWARD_M:-0.0}"
# This task keeps the Teacher policy/observation keys but replaces only
# object_pcd with the three-camera NVDR-rendered cloud.
export TASK="Isaac-Franka-GOMP-Tea-Action-NVDR"

export GOMP_OBJECT_FILE="$OBJECT_FILE"
export GOMP_TARGET_POSE_FILE="$TARGET_POSE_FILE"
export GOMP_NUM_CONFIGURED_TARGET_YAWS="${GOMP_NUM_CONFIGURED_TARGET_YAWS:-20}"
export GOMP_FIXED_ROLL_DEG="${GOMP_FIXED_ROLL_DEG:-0}"
export GOMP_FORCE_RECOMPUTE_GRASPS=0
export GOMP_ALLOW_GRASP_CACHE_FALLBACK=1
export GOMP_INIT_POS_CURRICULUM=0

# Match the B601 single-arm scene used for training.
export GOMP_ROBOT_USD="${GOMP_ROBOT_USD:-$GOMP_DIR/data/Rebot601/reBot_B601_RS/reBot_B601_RS.usda}"
export GOMP_ROBOT_ARTICULATION_ROOT="${GOMP_ROBOT_ARTICULATION_ROOT:-/Geometry/base_link}"
export GOMP_B601_ARM_INIT_RAD="${GOMP_B601_ARM_INIT_RAD:-0,0,0,0,0,0}"
export GOMP_SINGLE_ARM=1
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
export GOMP_VISUALIZE_STUDENT_CAMERAS="${GOMP_VISUALIZE_STUDENT_CAMERAS:-1}"
export GOMP_STUDENT_CAMERA_FRUSTUM_DEPTH_M="${GOMP_STUDENT_CAMERA_FRUSTUM_DEPTH_M:-1.5}"
export GOMP_PRINT_EPISODE_RESULTS=1

unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_EXE CONDA_PYTHONHOME CONDA_PYTHON_EXE VIRTUAL_ENV PYTHONHOME PYTHONPATH
cd "$GOMP_DIR"
mkdir -p "$OUTPUT_DIR"

printf 'B601 Teacher checkpoint: %s\n' "$CHECKPOINT"
printf 'Task object dataset: %s\n' "$OBJECT_FILE"
printf 'Policy point cloud: NVDR cameras [%s] pooled to object_pcd [512, 3]\n' "$GOMP_NVDR_CAMERA_IDS"
printf 'Camera outward offset: %.3f m along each optical axis\n' "$GOMP_NVDR_CAMERA_OUTWARD_M"
printf 'Camera GUI markers/frustums: %s (frustum depth %.2f m)\n' \
  "$GOMP_VISUALIZE_STUDENT_CAMERAS" "$GOMP_STUDENT_CAMERA_FRUSTUM_DEPTH_M"
printf 'Environments: %s; GUI: enabled unless HEADLESS=1\n' "$NUM_ENVS"
printf 'Per-object video/results: %s\n' "$OUTPUT_DIR"

ARGS=(
  --task "$TASK"
  --num_envs "$NUM_ENVS"
  --checkpoint "$CHECKPOINT"
  --seed "$SEED"
  --record_env_videos
  --record_env_videos_dir "$OUTPUT_DIR"
  --record_env_video_width "${VIDEO_WIDTH:-960}"
  --record_env_video_height "${VIDEO_HEIGHT:-540}"
  --record_env_video_fps "${VIDEO_FPS:-10}"
  --record_env_camera_eye ${VIDEO_CAMERA_EYE:-1.4 0.70 1.2}
  --record_env_camera_target ${VIDEO_CAMERA_TARGET:-0.40 0.70 0.15}
)
if [[ "${HEADLESS:-0}" != "0" ]]; then
  ARGS+=(--headless)
fi

exec "$ISAACLAB_ROOT/isaaclab.sh" -p scripts/play_ppo.py "${ARGS[@]}"
