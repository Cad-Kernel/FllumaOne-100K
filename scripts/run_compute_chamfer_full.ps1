$ErrorActionPreference = "Stop"

$ExperimentRoot = Split-Path -Parent $PSScriptRoot
python (Join-Path $PSScriptRoot "compute_chamfer.py") `
  --dataset-root (Join-Path $ExperimentRoot "FllumaOne-100K") `
  --output-dir (Join-Path $ExperimentRoot "outputs\chamfer_full_mixed") `
  --backend auto `
  --device cuda `
  --chunk-size 512
