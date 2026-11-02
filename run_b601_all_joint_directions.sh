#!/usr/bin/env bash
set -euo pipefail
JOINT_TEST_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOINT_TEST_OUTPUT="${OUTPUT_DIR:-$JOINT_TEST_ROOT/inference_env_videos/B601_AllJointDirections_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$JOINT_TEST_OUTPUT"
export DISPLAY="${DISPLAY:-:1}"
export GPU_ID="${GPU_ID:-0}"
export GOMP_B601_ARM_INIT_RAD="0,0,0,0,0,0"
printf 'Videos and logs: %s\n' "$JOINT_TEST_OUTPUT"
for joint_index in ${JOINT_INDICES:-1 2 3 4 5 6}; do
  if [[ ! "$joint_index" =~ ^[1-6]$ ]]; then
    printf 'Invalid joint index: %s\n' "$joint_index" >&2
    exit 1
  fi
  if (( joint_index < ${START_JOINT:-1} )); then
    continue
  fi
  printf 'Starting joint%s\n' "$joint_index"
  bash "$JOINT_TEST_ROOT/run_b601_episode_csv_step.sh" \
    "$JOINT_TEST_ROOT/joint_direction_tests/joint${joint_index}_direction.csv" \
    --auto_play \
    --record_video "$JOINT_TEST_OUTPUT/joint${joint_index}_direction.mp4" \
    --video_fps 30 "$@" \
    2>&1 | tee "$JOINT_TEST_OUTPUT/joint${joint_index}.log"
done
printf 'All six joint tests completed: %s\n' "$JOINT_TEST_OUTPUT"
