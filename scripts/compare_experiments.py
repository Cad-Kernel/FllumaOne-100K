from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path(__file__).resolve().parents[1]


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def collect(root: Path, scale: str) -> dict[str, Any]:
    train = read_json(root / f"outputs/qwen25_coder_1_5b_lora_{scale}_mixed/training_report.json")
    gen = read_json(root / f"outputs/predictions_{scale}_mixed_generation_report.json")
    eval_python = read_json(root / f"outputs/evaluation_{scale}_mixed_python/evaluation_summary.json")
    eval_flluma = read_json(root / f"outputs/evaluation_{scale}_mixed_flluma/evaluation_summary.json")
    evaluation = eval_flluma or eval_python
    return {
        "scale": scale,
        "train_rows": train.get("train_rows"),
        "val_rows": train.get("val_rows"),
        "test_predictions": gen.get("generated_count"),
        "train_loss": train.get("train_loss"),
        "eval_loss": train.get("eval_loss"),
        "syntax_valid_rate": evaluation.get("syntax_valid_rate"),
        "defines_part_rate": evaluation.get("defines_part_rate"),
        "flluma_build_rate": evaluation.get("flluma_build_rate"),
        "solid_valid_rate": evaluation.get("solid_valid_rate"),
        "step_export_valid_rate": evaluation.get("step_export_valid_rate"),
        "mean_operation_f1": evaluation.get("mean_operation_f1"),
        "mean_operation_lcs_ratio": evaluation.get("mean_operation_lcs_ratio"),
        "mean_code_similarity": evaluation.get("mean_code_similarity"),
        "eval_source": "flluma" if eval_flluma else ("python" if eval_python else ""),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect FllumaOne LoRA baseline results into one table.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_ROOT / "outputs/baseline_comparison.csv")
    parser.add_argument("--output-md", type=Path, default=DEFAULT_ROOT / "outputs/baseline_comparison.md")
    parser.add_argument("--scales", nargs="+", default=["sanity", "10k", "full"])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = [collect(args.root, scale) for scale in args.scales]
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    header = "| " + " | ".join(fieldnames) + " |"
    divider = "| " + " | ".join(["---"] * len(fieldnames)) + " |"
    body = ["| " + " | ".join(fmt(row.get(key)) for key in fieldnames) + " |" for row in rows]
    args.output_md.write_text("\n".join([header, divider] + body) + "\n", encoding="utf-8")
    print(args.output_md.read_text(encoding="utf-8"))
    print(f"CSV: {args.output_csv}")
    print(f"Markdown: {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

