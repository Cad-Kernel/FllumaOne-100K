#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="${EXP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

python "$EXP_ROOT/scripts/compare_prompt_source_full.py"
