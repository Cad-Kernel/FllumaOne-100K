$ErrorActionPreference = "Stop"

$ExperimentRoot = Split-Path -Parent $PSScriptRoot

if (-not $env:FLLUMA_CLI) {
    throw "Set FLLUMA_CLI to the full path of FllumaCLI.exe before running this script."
}

$FllumaCli = $env:FLLUMA_CLI
$Script = Join-Path $ExperimentRoot "scripts\evaluate_predictions.py"
$Predictions = Join-Path $ExperimentRoot "outputs\predictions_full_llm_prompt.jsonl"
$OutputDir = Join-Path $ExperimentRoot "outputs\evaluation_full_llm_prompt_flluma"

$env:FLLUMA_EVAL_PREDICTIONS = $Predictions
$env:FLLUMA_EVAL_OUTPUT_DIR = $OutputDir
$env:FLLUMA_EVAL_RUN_FLLUMA = "1"
$env:FLLUMA_EVAL_KEEP_PROGRAMS = "1"

& $FllumaCli $Script
