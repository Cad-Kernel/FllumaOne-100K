from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import re
import tempfile
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


OP_RE = re.compile(r"\bpart\.([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def syntax_error_message(code: str) -> str | None:
    try:
        ast.parse(code)
        return None
    except SyntaxError as exc:
        return f"{exc.__class__.__name__}: {exc.msg} at line {exc.lineno}"


def defines_part(code: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "part":
                    return True
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "part":
            return True
        if isinstance(node, ast.FunctionDef) and node.name == "build_part":
            return True
    return False


def op_sequence(code: str) -> list[str]:
    return OP_RE.findall(code or "")


def lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            if x == y:
                cur.append(prev[j - 1] + 1)
            else:
                cur.append(max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def operation_metrics(reference: str, generated: str) -> dict[str, Any]:
    ref_ops = op_sequence(reference)
    gen_ops = op_sequence(generated)
    ref_counts: dict[str, int] = {}
    gen_counts: dict[str, int] = {}
    for op in ref_ops:
        ref_counts[op] = ref_counts.get(op, 0) + 1
    for op in gen_ops:
        gen_counts[op] = gen_counts.get(op, 0) + 1
    overlap = sum(min(ref_counts.get(op, 0), gen_counts.get(op, 0)) for op in set(ref_counts) | set(gen_counts))
    precision = overlap / len(gen_ops) if gen_ops else 0.0
    recall = overlap / len(ref_ops) if ref_ops else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    lcs = lcs_len(ref_ops, gen_ops)
    return {
        "reference_operation_count": len(ref_ops),
        "generated_operation_count": len(gen_ops),
        "operation_count_error": len(gen_ops) - len(ref_ops),
        "operation_precision": precision,
        "operation_recall": recall,
        "operation_f1": f1,
        "operation_lcs": lcs,
        "operation_lcs_ratio": lcs / len(ref_ops) if ref_ops else 0.0,
    }


def code_similarity(reference: str, generated: str) -> float:
    return SequenceMatcher(None, reference or "", generated or "").ratio()


def run_flluma_validation(code: str, output_dir: Path, sample_id: str, keep_programs: bool) -> dict[str, Any]:
    result: dict[str, Any] = {
        "flluma_import_ok": False,
        "flluma_load_ok": False,
        "flluma_build_ok": False,
        "solid_valid": False,
        "step_export_ok": False,
        "generated_bbox_size": None,
        "flluma_error": None,
    }
    try:
        from flluma.api import Part, Parameters  # noqa: F401
    except Exception as exc:
        result["flluma_error"] = f"import failed: {exc}"
        return result

    result["flluma_import_ok"] = True
    program_root = output_dir / "generated_programs"
    step_root = output_dir / "generated_step"
    program_root.mkdir(parents=True, exist_ok=True)
    step_root.mkdir(parents=True, exist_ok=True)
    program_path = program_root / f"{sample_id}.py"
    step_path = step_root / f"{sample_id}.step"

    try:
        program_path.write_text(code, encoding="utf-8", newline="\n")
        part = Part.from_program(program_path)
        result["flluma_load_ok"] = True
        part.build()
        result["flluma_build_ok"] = True
        validation = part.validate()
        result["solid_valid"] = bool(validation.get("valid_solid"))
        result["generated_bbox_size"] = validation.get("bbox_size")
        part.export_step(step_path)
        result["step_export_ok"] = step_path.exists() and step_path.stat().st_size > 0
    except Exception as exc:
        result["flluma_error"] = f"{exc.__class__.__name__}: {exc}"
    finally:
        if not keep_programs:
            try:
                program_path.unlink(missing_ok=True)
            except Exception:
                pass
    return result


def summarize(rows: list[dict[str, Any]], started: float, args: argparse.Namespace) -> dict[str, Any]:
    def rate(key: str) -> float:
        return sum(1 for row in rows if row.get(key)) / len(rows) if rows else 0.0

    def mean(key: str) -> float | None:
        values = [float(row[key]) for row in rows if isinstance(row.get(key), (int, float))]
        return sum(values) / len(values) if values else None

    return {
        "predictions": str(args.predictions),
        "output_dir": str(args.output_dir),
        "count": len(rows),
        "run_flluma": bool(args.run_flluma),
        "syntax_valid_rate": rate("syntax_valid"),
        "defines_part_rate": rate("defines_part"),
        "flluma_load_rate": rate("flluma_load_ok"),
        "flluma_build_rate": rate("flluma_build_ok"),
        "solid_valid_rate": rate("solid_valid"),
        "step_export_valid_rate": rate("step_export_ok"),
        "mean_code_similarity": mean("code_similarity"),
        "mean_operation_precision": mean("operation_precision"),
        "mean_operation_recall": mean("operation_recall"),
        "mean_operation_f1": mean("operation_f1"),
        "mean_operation_lcs_ratio": mean("operation_lcs_ratio"),
        "mean_operation_count_error": mean("operation_count_error"),
        "runtime_seconds": round(time.time() - started, 3),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate generated Flluma text-to-program predictions.")
    parser.add_argument("--predictions", type=Path, default=os.environ.get("FLLUMA_EVAL_PREDICTIONS"))
    parser.add_argument("--output-dir", type=Path, default=os.environ.get("FLLUMA_EVAL_OUTPUT_DIR"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--run-flluma",
        action="store_true",
        default=os.environ.get("FLLUMA_EVAL_RUN_FLLUMA", "").lower() in {"1", "true", "yes"},
        help="Execute generated programs with flluma.api.Part.",
    )
    parser.add_argument(
        "--keep-programs",
        action="store_true",
        default=os.environ.get("FLLUMA_EVAL_KEEP_PROGRAMS", "").lower() in {"1", "true", "yes"},
        help="Keep generated temporary program files.",
    )
    args = parser.parse_args()
    if args.predictions is None:
        parser.error("--predictions is required or set FLLUMA_EVAL_PREDICTIONS")
    if args.output_dir is None:
        parser.error("--output-dir is required or set FLLUMA_EVAL_OUTPUT_DIR")
    return args


def main() -> int:
    args = parse_args()
    started = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions = read_jsonl(args.predictions)
    if args.limit > 0:
        predictions = predictions[: args.limit]

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="flluma_eval_") as tmp:
        default_eval_dir = Path(tmp)
        flluma_output_dir = args.output_dir if args.keep_programs else default_eval_dir
        for item in predictions:
            sample_id = str(item.get("sample_id") or "unknown")
            reference = item.get("reference_program") or ""
            generated = item.get("generated_program") or ""
            syntax_error = syntax_error_message(generated)
            row: dict[str, Any] = {
                "sample_id": sample_id,
                "sample_dir": item.get("sample_dir"),
                "prompt_source": item.get("prompt_source"),
                "syntax_valid": syntax_error is None,
                "syntax_error": syntax_error,
                "defines_part": defines_part(generated),
                "code_similarity": code_similarity(reference, generated),
                "generated_program_chars": len(generated),
                "reference_program_chars": len(reference),
            }
            row.update(operation_metrics(reference, generated))
            if args.run_flluma and row["syntax_valid"]:
                row.update(run_flluma_validation(generated, flluma_output_dir, sample_id, args.keep_programs))
            rows.append(row)

    rows_path = args.output_dir / "evaluation_rows.jsonl"
    summary_path = args.output_dir / "evaluation_summary.json"
    csv_path = args.output_dir / "evaluation_rows.csv"
    write_jsonl(rows_path, rows)
    summary = summarize(rows, started, args)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if rows:
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Rows: {rows_path}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    main()
