#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUROBO_DIR="$ROOT/.runtime_cache/curobo_v2"
PYTHON="$CUROBO_DIR/.venv/bin/python"
OUTPUT_DIR="$ROOT/.runtime_cache/curobo_v2_validation"
EXPECTED_COMMIT="78fd485fa82d9b9a063fb4985e371814587e666a"

if [[ ! -x "$PYTHON" ]]; then
  printf 'Missing cuRoboV2 virtual environment: %s\n' "$PYTHON" >&2
  exit 1
fi

ACTUAL_COMMIT="$(git -C "$CUROBO_DIR" rev-parse HEAD)"
if [[ "$ACTUAL_COMMIT" != "$EXPECTED_COMMIT" ]]; then
  printf 'cuRoboV2 commit differs from the verified revision:\n  expected: %s\n  actual:   %s\n' \
    "$EXPECTED_COMMIT" "$ACTUAL_COMMIT" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
printf 'cuRoboV2 commit: %s\n' "$ACTUAL_COMMIT"
"$PYTHON" -c 'import curobo, torch; print(f"cuRobo={curobo.__version__} torch={torch.__version__} cuda={torch.cuda.is_available()}"); assert torch.cuda.is_available(), "CUDA is unavailable"'

cd "$CUROBO_DIR"
"$PYTHON" -m curobo.examples.getting_started.motion_planning \
  --mode pose --output-dir "$OUTPUT_DIR" 2>&1 | tee "$OUTPUT_DIR/pose_smoke.log"

if ! rg -q 'Planning succeeded!' "$OUTPUT_DIR/pose_smoke.log"; then
  printf 'Official pose example did not report planning success\n' >&2
  exit 1
fi
if [[ ! -s "$OUTPUT_DIR/motion_plan.pdf" ]]; then
  printf 'Planning finished without a nonempty motion_plan.pdf\n' >&2
  exit 1
fi
printf 'Acceptance output: %s\n' "$OUTPUT_DIR"
