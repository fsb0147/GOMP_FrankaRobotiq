#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GOMP_DIR="$ROOT/GOMP"
GENERATOR="$GOMP_DIR/scripts/generate_split_spline_trajectory.py"

LEFT_CHECKPOINT="${LEFT_CHECKPOINT:-$GOMP_DIR/logs/rsl_rl/franka_gomp/2026-09-16_19-53-08_SingleArm-Scratch-Roll0-Yaw20-ExpandedRange-MB4-Seed123/model_19999.pt}"
RIGHT_CHECKPOINT="${RIGHT_CHECKPOINT:-$GOMP_DIR/logs/rsl_rl/franka_gomp/2026-09-21_17-49-42_RightArm-Scratch-FullGreenBox-Roll0-Yaw20-EnergyAfterCurr-MB4-Seed123/model_19999.pt}"
OBJECT_FILE="${OBJECT_FILE:-$GOMP_DIR/data/GOMP_USD/object_8_single.json}"
TARGET_POSE_FILE="${TARGET_POSE_FILE:-$GOMP_DIR/data/GOMP_USD/target_poses.example.json}"

DIRECTION="${DIRECTION:-left_to_right}"
if [[ "$DIRECTION" == "right_to_left" ]]; then
  START_XY="${START_XY:-0.5,0.95}"
  CONTROL_1_XY="${CONTROL_1_XY:-0.75,0.82}"
  CONTROL_2_XY="${CONTROL_2_XY:-0.75,0.62}"
  CONTROL_3_XY="${CONTROL_3_XY:-0.25,0.38}"
  CONTROL_4_XY="${CONTROL_4_XY:-0.25,0.13}"
  GOAL_XY="${GOAL_XY:-0.5,0.0}"
elif [[ "$DIRECTION" == "left_to_right" ]]; then
  START_XY="${START_XY:-0.5,0.0}"
  CONTROL_1_XY="${CONTROL_1_XY:-0.25,0.13}"
  CONTROL_2_XY="${CONTROL_2_XY:-0.25,0.38}"
  CONTROL_3_XY="${CONTROL_3_XY:-0.75,0.62}"
  CONTROL_4_XY="${CONTROL_4_XY:-0.75,0.82}"
  GOAL_XY="${GOAL_XY:-0.5,0.95}"
else
  printf 'Error: DIRECTION must be left_to_right or right_to_left, got: %s\n' "$DIRECTION" >&2
  exit 1
fi
HANDOFF_Y="${HANDOFF_Y:-0.47625}"
HANDOFF_RETURN_STEPS="${HANDOFF_RETURN_STEPS:-30}"
HANDOFF_RECEIVER_DELAY_STEPS="${HANDOFF_RECEIVER_DELAY_STEPS:-15}"
SPLINE_SAMPLES="${SPLINE_SAMPLES:-81}"
LEFT_OPERATE_RANGE="${LEFT_OPERATE_RANGE:-0.2,-0.25,0.8,0.6}"
RIGHT_OPERATE_RANGE="${RIGHT_OPERATE_RANGE:-0.2,0.3525,0.8,1.2025}"

GPU_ID="${GPU_ID:-1}"
export DISPLAY="${DISPLAY:-:1}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export NVDR_DEVICE=cuda:0
export NUM_ENVS=1
export HEADLESS="${HEADLESS:-0}"
export VIDEO=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export GOMP_OBJECT_FILE="$OBJECT_FILE"
export GOMP_TARGET_POSE_FILE="$TARGET_POSE_FILE"
export GOMP_FIXED_ROLL_DEG=0
export GOMP_SINGLE_ARM=0
export GOMP_NUM_CONFIGURED_TARGET_YAWS=20
export GOMP_FORCE_RECOMPUTE_GRASPS=0
export GOMP_ALLOW_GRASP_CACHE_FALLBACK=1
export GOMP_VISUALIZE_OPERATE_RANGE=1
export GOMP_VISUALIZE_TARGET_POSITION=1
export GOMP_PRINT_EPISODE_RESULTS=1
export GOMP_PLAY_MAX_STEPS="${GOMP_PLAY_MAX_STEPS:-0}"

RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/trajectory_results/left_right_split_spline_$RUN_STAMP}"
ROUTE_DIR="$OUTPUT_DIR/routes"
VIDEO_DIR="$OUTPUT_DIR/videos"
mkdir -p "$ROUTE_DIR" "$VIDEO_DIR"

for required_file in "$GENERATOR" "$LEFT_CHECKPOINT" "$RIGHT_CHECKPOINT" "$OBJECT_FILE" "$TARGET_POSE_FILE"; do
  if [[ ! -f "$required_file" ]]; then
    printf 'Error: required file does not exist: %s\n' "$required_file" >&2
    exit 1
  fi
done

python3 "$GENERATOR" \
  --start "$START_XY" \
  --control-1 "$CONTROL_1_XY" \
  --control-2 "$CONTROL_2_XY" \
  --control-3 "$CONTROL_3_XY" \
  --control-4 "$CONTROL_4_XY" \
  --goal "$GOAL_XY" \
  --handoff-y "$HANDOFF_Y" \
  --samples "$SPLINE_SAMPLES" \
  --left-bounds "$LEFT_OPERATE_RANGE" \
  --right-bounds "$RIGHT_OPERATE_RANGE" \
  --output-dir "$ROUTE_DIR"

HANDOFF_XY="$(<"$ROUTE_DIR/handoff_xy.txt")"
START_Z="${START_Z:-0.116}"
TRAJECTORY_EPISODES="${TRAJECTORY_EPISODES:-1}"
TRAJECTORY_TIMEOUT_S="${TRAJECTORY_TIMEOUT_S:-90}"
RECORD_VIDEO="${RECORD_VIDEO:-1}"

video_args=()
if [[ "$RECORD_VIDEO" != "0" ]]; then
  video_args=(
    --record_env_videos
    --record_env_video_width "${VIDEO_WIDTH:-960}"
    --record_env_video_height "${VIDEO_HEIGHT:-540}"
    --record_env_video_fps "${VIDEO_FPS:-10}"
  )
fi

export RUN_ID="${RUN_STAMP}_dual_handoff_$$"
export GOMP_ROBOT_POS="0.0,0.0,0.0"
export GOMP_ROBOT_ROT_WXYZ="1.0,0.0,0.0,0.0"
export GOMP_SECOND_ROBOT_POS="0.0,0.9525,0.0"
export GOMP_SECOND_ROBOT_ROT_WXYZ="1.0,0.0,0.0,0.0"
export GOMP_POLICY_CENTER_Y=0.0
export GOMP_OPERATE_RANGE="0.2,-0.25,0.8,1.2025"
export GOMP_OBJECT_INIT_POS="${START_XY},${START_Z}"
export CHECKPOINT="$LEFT_CHECKPOINT"

if [[ "$RECORD_VIDEO" != "0" ]]; then
  video_args+=(--record_env_videos_dir "$VIDEO_DIR")
fi

printf '[HANDOFF] one continuous simulation: left=%s right=%s handoff_y=%s nominal_xy=%s\n' \
  "$LEFT_CHECKPOINT" "$RIGHT_CHECKPOINT" "$HANDOFF_Y" "$HANDOFF_XY"
"$ROOT/run_teacher_inference.sh" \
  --seed "${SEED:-123}" \
  --trajectory_file "$ROUTE_DIR/full_spline.json" \
  --trajectory_log "$OUTPUT_DIR/dual_handoff_trajectory.csv" \
  --trajectory_timeout_s "$TRAJECTORY_TIMEOUT_S" \
  --trajectory_episodes "$TRAJECTORY_EPISODES" \
  --trajectory_seed "${SEED:-123}" \
  --secondary_checkpoint "$RIGHT_CHECKPOINT" \
  --left_policy_center_y 0.0 \
  --right_policy_center_y 0.9525 \
  --dual_handoff_y "$HANDOFF_Y" \
  --dual_handoff_direction "$DIRECTION" \
  --handoff_return_steps "$HANDOFF_RETURN_STEPS" \
  --handoff_receiver_delay_steps "$HANDOFF_RECEIVER_DELAY_STEPS" \
  "${video_args[@]}"

printf '[HANDOFF] complete. Results: %s\n' "$OUTPUT_DIR"
