#!/usr/bin/env bash
set -euo pipefail
STEP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 1 ]]; then
  printf 'Usage: bash %s /absolute/path/episode_016_commands.csv [--hold_s 0.2]\n' "$0" >&2
  exit 1
fi
STEP_CSV="$(realpath "$1")"
shift
if [[ ! -f "$STEP_CSV" ]]; then
  printf 'CSV not found: %s\n' "$STEP_CSV" >&2
  exit 1
fi
exec bash "$STEP_ROOT/run_view_b601_initial_pose.sh" --episode_csv "$STEP_CSV" "$@"
