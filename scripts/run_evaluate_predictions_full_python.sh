#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="${EXP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

python "$EXP_ROOT/scripts/evaluate_predictions.py" \
  --predictions "$EXP_ROOT/outputs/predictions_full_mixed.jsonl" \
  --output-dir "$EXP_ROOT/outputs/evaluation_full_mixed_python"
