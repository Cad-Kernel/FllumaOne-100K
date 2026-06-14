from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_summary(name: str) -> dict:
    flluma_path = ROOT / "outputs" / f"evaluation_{name}_flluma" / "evaluation_summary.json"
    python_path = ROOT / "outputs" / f"evaluation_{name}_python" / "evaluation_summary.json"
    path = flluma_path if flluma_path.exists() else python_path
    if not path.exists():
        return {"name": name, "status": "missing"}
    data = json.loads(path.read_text(encoding="utf-8"))
    data["name"] = name
    data["source"] = "flluma" if path == flluma_path else "python"
    return data


def pct(value: float | None) -> str:
    if value is None:
        return ""
    return f"{100.0 * value:.2f}%"


def num(value: float | int | None) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> int:
    rows = [
        ("mixed_test_prompts", read_summary("full_mixed")),
        ("llm_test_prompts", read_summary("full_llm_prompt")),
    ]
    headers = [
        "setting",
        "eval",
        "count",
        "syntax",
        "flluma_build",
        "solid",
        "step",
        "op_f1",
        "code_sim",
    ]
    table = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for setting, row in rows:
        table.append(
            "| "
            + " | ".join(
                [
                    setting,
                    row.get("source", row.get("status", "")),
                    num(row.get("count")),
                    pct(row.get("syntax_valid_rate")),
                    pct(row.get("flluma_build_rate")),
                    pct(row.get("solid_valid_rate")),
                    pct(row.get("step_export_valid_rate")),
                    pct(row.get("mean_operation_f1")),
                    pct(row.get("mean_code_similarity")),
                ]
            )
            + " |"
        )
    output = "\n".join(table) + "\n"
    output_path = ROOT / "outputs" / "prompt_source_full_comparison.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(output, encoding="utf-8")
    print(output)
    print(f"Markdown: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
