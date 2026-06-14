#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="${EXP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DATASET_DIR="${FLLUMAONE_DATASET_DIR:-$EXP_ROOT/FllumaOne-100K}"

python "$EXP_ROOT/scripts/prepare_text_to_program_data.py" \
  --dataset-dir "$DATASET_DIR" \
  --output-root "$EXP_ROOT/data" \
  --scale full \
  --prompt-mode llm \
  --train-samples 0 \
  --val-samples 0 \
  --test-samples 10000 \
  --seed 20260527
