#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
CAMERA_OUTWARD_M="${CAMERA_OUTWARD_M:-0.15}"
OUTWARD_TAG="${CAMERA_OUTWARD_M//./p}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/inference_env_videos/B601_Teacher_Object8_CameraAblation_Outward${OUTWARD_TAG}m_$TIMESTAMP}"
RUN_SCRIPT="$ROOT/run_b601_teacher_object8_inference.sh"

if [[ ! -x "$RUN_SCRIPT" ]]; then
  printf 'Inference script not found or not executable: %s\n' "$RUN_SCRIPT" >&2
  exit 1
fi

mkdir -p "$OUTPUT_ROOT"
printf 'Camera ablation output: %s\n' "$OUTPUT_ROOT"
printf 'Moving each active camera outward by %.3f m along its optical axis.\n' "$CAMERA_OUTWARD_M"
printf 'Each single-camera condition evaluates 50 episodes per environment and records video.\n'

run_condition() {
  local name="$1"
  local camera_ids="$2"
  local condition_dir="$OUTPUT_ROOT/$name"
  mkdir -p "$condition_dir"
  printf '\n=== %s | active camera IDs: %s ===\n' "$name" "$camera_ids"
  GOMP_NVDR_CAMERA_IDS="$camera_ids" \
    GOMP_NVDR_CAMERA_OUTWARD_M="$CAMERA_OUTWARD_M" \
    OUTPUT_DIR="$condition_dir" \
    "$RUN_SCRIPT" 2>&1 | tee "$condition_dir/ablation_run.log"
}

# One-view-at-a-time ablation. The same seed/checkpoint/object configuration
# is reused for every condition; each Isaac Sim run is sequential.
run_condition only_camera_1 1
run_condition only_camera_2 2
run_condition only_camera_3 3

python3 - "$OUTPUT_ROOT" "$CAMERA_OUTWARD_M" <<'PY'
import csv
import sys
from pathlib import Path

root = Path(sys.argv[1])
camera_outward_m = sys.argv[2]
conditions = [
    ("only_camera_1", "1"),
    ("only_camera_2", "2"),
    ("only_camera_3", "3"),
]
output_path = root / "camera_ablation_summary.csv"
with output_path.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow([
        "condition", "active_camera_ids", "camera_outward_m",
        "success", "total", "success_rate", "video_dir",
    ])
    for condition, camera_ids in conditions:
        summary = root / condition / "success_summary.csv"
        if not summary.is_file():
            writer.writerow([condition, camera_ids, camera_outward_m, "", "", "", str(root / condition)])
            continue
        with summary.open("r", encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
        successes = sum(int(row["success"]) for row in rows)
        episodes = sum(int(row["total"]) for row in rows)
        rate = successes / episodes if episodes else 0.0
        writer.writerow([
            condition,
            camera_ids,
            camera_outward_m,
            successes,
            episodes,
            f"{rate:.6f}",
            str(root / condition),
        ])
print(f"Camera ablation summary: {output_path}")
PY
