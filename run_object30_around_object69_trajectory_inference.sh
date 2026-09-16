#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GOMP_DIR="$ROOT/GOMP"
MODEL_RUN_DIR="$GOMP_DIR/logs/rsl_rl/franka_gomp/2026-09-03_20-08-15_AllObjects131-PerObjectRoll-Yaw20-NoEnergy-C1-2048Total-2GPU-40000Iter-MB8-Curr100K300K-Seed123"

# Task object 99 starts at the requested tabletop position.  The reset code
# computes its final root Z from the object's geometry so its lowest point
# rests on the 0.116 m table plane.
export GOMP_OBJECT_FILE="$GOMP_DIR/data/GOMP_USD/object_30_single.json"
export GOMP_OBJECT_INIT_POS="0.29793,0.4214,0.116"
export GOMP_TARGET_POSE_FILE="$GOMP_DIR/data/GOMP_USD/target_poses.example.json"
export GOMP_NUM_CONFIGURED_TARGET_YAWS=20
export GOMP_OBJECT_STATIC_FRICTION=0.7
export GOMP_OBJECT_DYNAMIC_FRICTION=0.7

# Object 69 is a dynamic, collision-enabled obstacle.  It can be pushed by
# object 99 or either arm and is restored to this pose at every episode reset.
export GOMP_OBSTACLE_USD="/home/shubao/OM/Mesh/isaaclab_il/69/isaaclab_il_mesh_69/gomp_isaaclab_il_mesh_69.usd"
export GOMP_OBSTACLE_POS="0.4883,0.44098,0.116"
export GOMP_OBSTACLE_SCALE="1.0,1.0,1.0"
export GOMP_OBSTACLE_ROT_WXYZ="1.0,0.0,0.0,0.0"
export GOMP_OBSTACLE_KINEMATIC=0
export GOMP_OBSTACLE_DENSITY=1000.0

export GOMP_VISUALIZE_OPERATE_RANGE=1
export GOMP_VISUALIZE_TARGET_POSITION=1
export GOMP_PRINT_TARGET_XYZ=1
export GOMP_PLAY_MAX_STEPS="${GOMP_PLAY_MAX_STEPS:-9000}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export NUM_ENVS=1
export VIDEO="${VIDEO:-0}"
export HEADLESS="${HEADLESS:-0}"
export CHECKPOINT="$MODEL_RUN_DIR/model_8000.pt"

TRAJECTORY_FILE="$GOMP_DIR/data/trajectories/object_99_around_object_69_route.json"
TRAJECTORY_LOG="${TRAJECTORY_LOG:-$ROOT/trajectory_results/object_99_around_object_69_model_8000.csv}"

exec "$ROOT/run_teacher_inference.sh" \
  --trajectory_file "$TRAJECTORY_FILE" \
  --trajectory_log "$TRAJECTORY_LOG" \
  --trajectory_timeout_s "${TRAJECTORY_TIMEOUT_S:-90}" \
  --trajectory_episodes "${TRAJECTORY_EPISODES:-10}" \
  --trajectory_seed "${TRAJECTORY_SEED:-123}" \
  "$@"
