$ErrorActionPreference = "Stop"

$ExperimentRoot = Split-Path -Parent $PSScriptRoot
$env:CHAMFER_OUTPUT_DIR = Join-Path $ExperimentRoot "outputs\chamfer_full_mixed"
$env:CHAMFER_LIMIT = "0"
$env:CHAMFER_POINT_COUNT = "2048"
$env:CHAMFER_RESUME = "1"

if (-not $env:FLLUMA_CLI) {
    throw "Set FLLUMA_CLI to the full path of FllumaCLI.exe before running this script."
}

& $env:FLLUMA_CLI (Join-Path $PSScriptRoot "export_generated_pointclouds_flluma.py")
