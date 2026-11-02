#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export TASK=Isaac-Franka-GOMP-Stu
export GOMP_NUM_CONFIGURED_TARGET_YAWS=20
export GOMP_NVDR_CAMERA_OUTWARD_M=0
export GOMP_VISUALIZE_STUDENT_CAMERAS="${GOMP_VISUALIZE_STUDENT_CAMERAS:-0}"
export GOMP_NVDR_CAMERA_IDS="${GOMP_NVDR_CAMERA_IDS:-1,2}"
unset GOMP_FIXED_OBJECT_INIT_XY
export GOMP_INIT_POS_CURRICULUM=0
export GOMP_PLAY_MAX_STEPS=0
exec python3 run_batched_object_inference.py \
  --objects "$ROOT/GOMP/data/GOMP_USD/seen_student.json" \
  --target-poses "$ROOT/GOMP/data/GOMP_USD/target_poses.example.json" \
  --checkpoint "$ROOT/GOMP/logs/rsl_rl/franka_gomp/2026-10-16_19-51-38_B601-Student-Objects15-RelativeGoalXY-NVDRLocal-Teacher14999-Roll0-Yaw20-128Total-2GPU-20K-Seed123/model_7000.pt" \
  --batch-size 8 --gpus 0,1 \
  --width 960 --height 540 --fps 10 --seed 123 --fixed-roll-deg 0 \
  --record-pointcloud-video \
  --output-dir "${OUTPUT_DIR:-$ROOT/inference_env_videos/Student15_model7000_PointCloud_$(date +%Y%m%d_%H%M%S)}" \
  "$@"
