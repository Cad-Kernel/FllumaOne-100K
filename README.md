# FllumaOne-100K Text-to-Program Baseline

This repository provides the reproducibility package for the text-to-program
LoRA baseline reported with FllumaOne-100K, a code-native multimodal CAD dataset
containing 100,000 kernel-validated procedural CAD samples.

FllumaOne-100K is generated from executable Python CAD programs running inside
Flluma, a Qt/C++ CAD system built on OpenCASCADE. The dataset is designed for
learning editable CAD structure rather than only final shape geometry. It aligns
executable CAD programs, structured feature trees, compact training IR, STEP
geometry, surface point clouds, canonical rendered views, text supervision, and
validation metadata.

This repository does not contain the full FllumaOne-100K dataset, model weights,
generated prediction JSONL files, or per-sample evaluation rows. It contains the
scripts, run commands, configuration details, and lightweight result summaries
needed to reproduce the reported text-to-program baseline.

## Download

The complete FllumaOne-100K archive for review is available here:

**Google Drive:**  
https://drive.google.com/drive/folders/1ksf5CooyMw0oWXue2AYsa1Cu5wrmesnH

The archive contains the full raw dataset, release metadata, schemas,
vocabularies, split files, quality reports, and Parquet training tables.

After the paper is accepted, the dataset landing page will be updated with the
final public archival DOI and any additional mirrors, such as Zenodo or Hugging
Face.

## Repository Contents

```text
.
|-- README.md
|-- requirements.txt
|-- scripts/
|   |-- prepare_text_to_program_data.py
|   |-- train_text_to_program_lora.py
|   |-- generate_predictions.py
|   |-- evaluate_predictions.py
|   |-- compare_experiments.py
|   |-- run_prepare_full_mixed.sh
|   |-- run_train_lora_1_5b_full_mixed.sh
|   |-- run_generate_predictions_full_mixed.sh
|   |-- run_evaluate_predictions_full_python.sh
|   |-- run_evaluate_predictions_full_flluma.ps1
|   |-- run_prepare_full_llm_prompt_test.sh
|   |-- run_generate_predictions_full_llm_prompt.sh
|   |-- run_evaluate_predictions_full_llm_prompt_python.sh
|   |-- run_evaluate_predictions_full_llm_prompt_flluma.ps1
|   |-- compare_prompt_source_full.py
|   |-- run_compare_prompt_source_full.sh
|   |-- export_generated_pointclouds_flluma.py
|   |-- compute_chamfer.py
|   |-- run_export_generated_pointclouds_full.ps1
|   `-- run_compute_chamfer_full.ps1
`-- results/
    |-- training_report.json
    |-- generation_report.json
    |-- evaluation_python_summary.json
    |-- evaluation_flluma_summary.json
    |-- generation_llm_prompt_report.json
    |-- evaluation_llm_prompt_python_summary.json
    |-- evaluation_llm_prompt_flluma_summary.json
    |-- prompt_source_full_comparison.md
    |-- pointcloud_export_summary.json
    |-- chamfer_summary.json
    `-- chamfer_summary.md
```

The `results/` files are lightweight summaries of the reported run. The full
generated predictions and per-row evaluation outputs are intentionally omitted
because they are large and can be regenerated from the released dataset and
scripts.

## Dataset Overview

FllumaOne-100K contains:

- 100,000 kernel-validated CAD samples.
- 80,000 training samples, 10,000 validation samples, and 10,000 test samples.
- Executable Python CAD programs.
- Structured feature-tree JSON files.
- Compact training-oriented intermediate representations.
- STEP geometry exports.
- Surface point clouds in NumPy `.npz` format.
- Eight canonical feature-aware visible-edge renderings per sample.
- Deterministic and LLM-assisted text supervision.
- Validation metadata, hashes, release manifests, and quality reports.
- Parquet tables for direct machine-learning use.

## Raw Sample Structure

The raw dataset is organized into 100 shard directories:

```text
shard_0000/
shard_0001/
...
shard_0099/
```

Each shard contains 1,000 sample directories. A typical sample has the following
structure:

```text
flluma_0000000/
  feature_tree.json
  feature_tree_model.json
  program.py
  training_ir.txt
  metadata.json
  model.step
  point_cloud.npz
  images/
    canonical/
      00_pos_x.png
      01_neg_x.png
      02_pos_y.png
      03_neg_y.png
      04_pos_z_top.png
      05_neg_z_bottom.png
      06_iso_posx_posy_posz.png
      07_iso_negx_negy_posz.png
      manifest.json
  text/
    descriptions.json
    llm_descriptions.jsonl
```

The canonical source for each sample is `feature_tree.json`. The remaining files
are aligned derived views for training, evaluation, inspection, or CAD
interoperability.

## Parquet Training View

The release also includes machine-learning-ready Parquet tables:

```text
parquet/train.parquet
parquet/val.parquet
parquet/test.parquet
```

These tables provide direct access to model-facing CAD representations and text
supervision without requiring users to traverse the raw shard folders.

Example:

```python
import pyarrow.parquet as pq

train = pq.read_table("parquet/train.parquet")
print(train.num_rows)
print(train.column("sample_id")[0].as_py())
print(train.column("training_ir_txt")[0].as_py())
```

The Parquet tables include columns such as:

- `sample_id`
- `category`
- `program_py`
- `feature_tree_json`
- `feature_tree_model_json`
- `training_ir_txt`
- `metadata_json`
- `descriptions_json`
- `image_0` through `image_7`
- `step_path`
- `point_cloud_path`
- `step_sha256`
- `point_cloud_sha256`

Large raw assets such as STEP files and point clouds are referenced by relative
path and SHA-256 hash.

## Supported Dataset Tasks

FllumaOne-100K is intended to support a broad range of editable CAD learning
tasks, including:

- Text-to-CAD generation.
- Image-to-CAD generation.
- Point-cloud-to-CAD reconstruction.
- CAD program synthesis.
- Feature-tree prediction.
- Training-IR generation.
- Cross-modal CAD retrieval.
- B-rep feature extraction.
- Autoregressive design auto-completion.
- Editable reverse engineering.

## Text-to-Program Baseline Task

The baseline in this repository studies text-to-program CAD generation. Given a
natural-language prompt describing a CAD object, the model generates a Python
program using the Flluma API.

Generated programs are evaluated in two stages:

1. Python-level checks: syntax validity, required `part` definition, source-code
   similarity, and operation-sequence metrics.
2. Flluma execution checks: program loading, CAD build success, kernel solid
   validity, and STEP export validity.

The reported baseline uses the official FllumaOne-100K split:

- Train: 80,000 samples
- Validation: 10,000 samples
- Test: 10,000 samples

During training, validation loss is monitored on a 1,000-sample validation subset
for efficiency. The final Python and Flluma execution metrics are computed on
the full 10,000-sample held-out test split.

## Model And Training Configuration

- Base model: `Qwen/Qwen2.5-Coder-1.5B-Instruct`
- Fine-tuning method: LoRA
- Prompt mode: mixed deterministic and LLM descriptions
- Maximum sequence length: 4096
- Epochs: 1
- Learning rate: 2e-4
- LoRA rank: 16
- LoRA alpha: 32
- LoRA dropout: 0.05
- Effective training batch size: 8
- Reported GPU: NVIDIA GeForce RTX 5060 Ti 16GB

See `results/training_report.json` for the recorded run configuration.

## Environment

The reported run used:

- Python 3.12
- PyTorch 2.10.0+cu128
- Transformers 5.5.0
- Datasets 4.3.0
- Accelerate 1.13.0
- PEFT 0.19.1
- Safetensors 0.7.0
- PyArrow 23.0.1

Install the required Python packages with:

```bash
pip install -r requirements.txt
```

The optional Flluma execution evaluation requires a local Flluma CLI build with
embedded Python support.

## Dataset Setup For Reproduction

Download the full FllumaOne-100K release separately. Then either extract it to:

```text
./FllumaOne-100K
```

or set the dataset directory explicitly, for example:

```bash
export FLLUMAONE_DATASET_DIR=./FllumaOne-100K
```

The data-preparation script reads the official split files and sample metadata
from the released dataset and writes task-specific JSONL files under `data/`.

## Reproduction Commands

Prepare the 80k/10k/10k mixed-prompt splits:

```bash
bash scripts/run_prepare_full_mixed.sh
```

Train the LoRA baseline:

```bash
bash scripts/run_train_lora_1_5b_full_mixed.sh
```

Generate predictions on the 10k test split:

```bash
bash scripts/run_generate_predictions_full_mixed.sh
```

Run Python-level evaluation:

```bash
bash scripts/run_evaluate_predictions_full_python.sh
```

Run Flluma execution evaluation from Windows PowerShell:

```powershell
$env:FLLUMA_CLI = ".\FllumaCLI.exe"
powershell -ExecutionPolicy Bypass -File ".\scripts\run_evaluate_predictions_full_flluma.ps1"
```

## Test-Time Prompt-Source Evaluation

The main baseline is trained with mixed deterministic and LLM-enriched prompts.
To probe prompt-source robustness without retraining, the same mixed-trained LoRA
adapter can also be evaluated using only LLM-enriched prompts on the official
10,000-sample test split. This is a test-time prompt-source evaluation, not an
LLM-only training ablation.

Prepare the LLM-only test prompts:

```bash
bash scripts/run_prepare_full_llm_prompt_test.sh
```

Generate predictions with the same mixed-trained adapter:

```bash
bash scripts/run_generate_predictions_full_llm_prompt.sh
```

Run Python-level evaluation:

```bash
bash scripts/run_evaluate_predictions_full_llm_prompt_python.sh
```

Run Flluma execution evaluation from Windows PowerShell:

```powershell
$env:FLLUMA_CLI = ".\FllumaCLI.exe"
powershell -ExecutionPolicy Bypass -File ".\scripts\run_evaluate_predictions_full_llm_prompt_flluma.ps1"
```

Compare the mixed-prompt test result with the LLM-prompt test result:

```bash
bash scripts/run_compare_prompt_source_full.sh
```

## Geometry Similarity Evaluation

Executable validity and STEP export validity show that generated programs can be
run through the CAD kernel, but they do not by themselves measure geometric
similarity to the reference models. To add a geometry-level check, the mixed
baseline is also evaluated with normalized symmetric Chamfer Distance between
generated and reference surface point clouds.

The evaluation uses the generated programs saved by the Flluma execution
evaluator. For each STEP-export-valid prediction, Flluma exports a generated
surface point cloud with 2,048 points. The reference point cloud is loaded from
the released `point_cloud.npz` file. Both clouds are normalized by the reference
point-cloud bounding box before Chamfer Distance is computed, so scale errors in
the generated geometry are not hidden by independent normalization.

Export generated point clouds from Windows PowerShell:

```powershell
$env:FLLUMA_CLI = ".\FllumaCLI.exe"
powershell -ExecutionPolicy Bypass -File ".\scripts\run_export_generated_pointclouds_full.ps1"
```

Compute Chamfer Distance:

```powershell
powershell -ExecutionPolicy Bypass -File ".\scripts\run_compute_chamfer_full.ps1"
```

## Included Result Summaries

- `results/training_report.json`: training configuration and final train/eval loss.
- `results/generation_report.json`: test-set generation configuration and runtime.
- `results/evaluation_python_summary.json`: Python-level evaluation metrics.
- `results/evaluation_flluma_summary.json`: Flluma execution evaluation metrics.
- `results/generation_llm_prompt_report.json`: generation summary for LLM-only test prompts.
- `results/evaluation_llm_prompt_python_summary.json`: Python-level evaluation for LLM-only test prompts.
- `results/evaluation_llm_prompt_flluma_summary.json`: Flluma execution evaluation for LLM-only test prompts.
- `results/prompt_source_full_comparison.md`: side-by-side mixed-prompt versus LLM-prompt test summary.
- `results/pointcloud_export_summary.json`: generated point-cloud export summary for Chamfer evaluation.
- `results/chamfer_summary.json`: normalized Chamfer Distance summary.
- `results/chamfer_summary.md`: paper-ready Chamfer Distance table.

## Reported Full-Test Results

| Metric | Value |
|---|---:|
| Test samples | 10,000 |
| Python syntax-valid rate | 99.98% |
| Required `part` definition rate | 99.98% |
| Flluma load success rate | 99.97% |
| Flluma build success rate | 99.97% |
| Kernel solid-valid rate | 99.14% |
| STEP export-valid rate | 99.14% |
| Mean source-code similarity | 87.34% |
| Operation precision / recall / F1 | 99.97% / 99.95% / 99.96% |
| Operation LCS ratio | 99.94% |

These metrics evaluate executable CAD program generation under the controlled
FllumaOne API and template distribution. They should not be interpreted as a
claim that the model solves open-domain CAD design or exactly recovers every
numeric parameter from the reference program.

The LLM-only test-prompt evaluation reuses the same mixed-trained adapter and
changes only the prompt source at test time. On the 10,000-sample test split, it
achieves 99.98% Python syntax validity, 99.96% Flluma build success, and 99.18%
STEP export validity. See `results/prompt_source_full_comparison.md` for the
side-by-side prompt-source summary.

For geometry similarity, generated point-cloud export succeeds for 9,909 of the
9,914 STEP-export-valid mixed-prompt predictions. On those 9,909 generated and
reference point-cloud pairs, the normalized symmetric Chamfer Distance is:

| Metric | Value |
|---|---:|
| Mean Chamfer Distance | 0.00212409 |
| Median Chamfer Distance | 0.00149057 |
| P90 Chamfer Distance | 0.00350186 |
| P95 Chamfer Distance | 0.00485354 |

## Validation And Integrity

All accepted FllumaOne-100K samples are executed and filtered through the Flluma
CAD runtime and an OpenCASCADE-based geometric kernel. The downloadable dataset
archive includes validation metadata and quality summaries for geometry
validity, export status, feature-tree consistency, hashes, split integrity, and
modality completeness.

Release-level files include:

```text
dataset_manifest.json
quality_report.json
scheduler_report.json
schema/
splits/
vocab/
tools/
```

The baseline scripts use the official split files and do not use test samples
for training.

## License

FllumaOne-100K is released under the Creative Commons Attribution 4.0
International License (CC BY 4.0). See `LICENSE` in the dataset archive for the
full license notice.

The code in this repository is provided for research reproducibility of the
reported baseline.

## Citation

If you use FllumaOne-100K or the text-to-program baseline, please cite the
accompanying paper and the final dataset archive.

```bibtex
@dataset{fllumaone100k2026,
  title  = {FllumaOne-100K: A Code-Native Multimodal CAD Dataset},
  author = {FllumaOne Dataset Authors},
  year   = {2026},
  note   = {Dataset release}
}
```

The final DOI citation will be added after archival publication.

## Known Limitations

FllumaOne-100K is procedurally generated and reflects the template families,
parameter ranges, validation constraints, and API conventions of the Flluma
generation pipeline. It should be treated as a synthetic CAD modeling benchmark
and training corpus rather than as a complete distribution of human-authored
industrial CAD designs.

Text supervision is template-generated and LLM-assisted. It is useful for
text-conditioned CAD learning, but may contain occasional phrasing artifacts or
minor text-CAD consistency issues. Users should audit text fields separately for
applications that require strict natural-language fidelity.

The baseline is intended as a reproducible text-to-program reference experiment.
It does not include model weights, does not claim open-domain CAD design
capability, and should be interpreted together with the dataset construction and
validation protocol.

## Repository Status

This repository is intended as the public reproducibility package for the
FllumaOne-100K text-to-program baseline. During anonymous review, the download
link may point to an anonymized review archive. After acceptance, the repository
will be updated with the final archival DOI, permanent release links, and any
additional loading or evaluation examples.
