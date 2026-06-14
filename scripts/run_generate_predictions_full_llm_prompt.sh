#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="${EXP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

python "$EXP_ROOT/scripts/generate_predictions.py" \
  --model-name Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --adapter-dir "$EXP_ROOT/outputs/qwen25_coder_1_5b_lora_full_mixed" \
  --input-jsonl "$EXP_ROOT/data/full_llm/test.jsonl" \
  --output-jsonl "$EXP_ROOT/outputs/predictions_full_llm_prompt.jsonl" \
  --max-new-tokens 2048 \
  --temperature 0.0 \
  --batch-size 4 \
  --resume
