#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export GOMP_ROBOT_USD="${GOMP_ROBOT_USD:-/home/shubao/share/Franka/base/gomp_franka.usd}"
export GOMP_ROBOT_ARTICULATION_ROOT="${GOMP_ROBOT_ARTICULATION_ROOT:-/franka}"
export GOMP_TABLE_USD="${GOMP_TABLE_USD:-/home/shubao/share/Franka/base/gomp_table_1.usd}"
export GOMP_TABLE_HEIGHT="${GOMP_TABLE_HEIGHT:-0.0}"
export GOMP_ROBOTIQ_CLOSED_POS_DEG="${GOMP_ROBOTIQ_CLOSED_POS_DEG:-47.0}"

if [[ -n "${GOMP_OBJECT_INIT_POS:-}" ]]; then
  export GOMP_OBJECT_INIT_POS
fi

export HEADLESS="${HEADLESS:-0}"
export VIDEO="${VIDEO:-0}"
export NUM_ENVS="${NUM_ENVS:-1}"

exec "$ROOT/run_teacher_demo.sh" --real-time --disable_fabric "$@"
