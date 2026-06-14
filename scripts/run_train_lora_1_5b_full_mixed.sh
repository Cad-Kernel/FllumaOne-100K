#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="${EXP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

python "$EXP_ROOT/scripts/train_text_to_program_lora.py" \
  --model-name Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --train-jsonl "$EXP_ROOT/data/full_mixed/train.jsonl" \
  --val-jsonl "$EXP_ROOT/data/full_mixed/val.jsonl" \
  --output-dir "$EXP_ROOT/outputs/qwen25_coder_1_5b_lora_full_mixed" \
  --max-length 4096 \
  --epochs 1 \
  --per-device-train-batch-size 1 \
  --per-device-eval-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --eval-steps 2000 \
  --save-steps 2000 \
  --logging-steps 50 \
  --max-eval-samples 1000
