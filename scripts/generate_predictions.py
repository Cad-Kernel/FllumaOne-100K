from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


DEFAULT_ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def strip_code_fences(text: str) -> str:
    text = text.strip()
    match = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Flluma Python programs from prepared prompts.")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ROOT / "outputs/qwen25_coder_1_5b_lora_sanity_mixed")
    parser.add_argument("--input-jsonl", type=Path, default=DEFAULT_ROOT / "data/sanity_mixed/test.jsonl")
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_ROOT / "outputs/predictions_sanity_mixed.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-prompt-length", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Append to an existing output file and skip existing sample IDs.")
    parser.add_argument("--bf16", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.time()
    rows = read_jsonl(args.input_jsonl)
    if args.limit > 0:
        rows = rows[: args.limit]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = torch.bfloat16 if args.bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=dtype,
    )
    if args.adapter_dir:
        model = PeftModel.from_pretrained(model, str(args.adapter_dir))
    model.eval()

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_sample_ids: set[str] = set()
    if args.resume and args.output_jsonl.exists():
        with args.output_jsonl.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    existing = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sample_id = existing.get("sample_id")
                if isinstance(sample_id, str):
                    done_sample_ids.add(sample_id)
        rows = [row for row in rows if row.get("sample_id") not in done_sample_ids]

    generated_count = 0
    total_prompt_chars = 0
    total_program_chars = 0
    mode = "a" if args.resume and args.output_jsonl.exists() else "w"
    with args.output_jsonl.open(mode, encoding="utf-8", newline="\n") as handle:
        for start in tqdm(range(0, len(rows), args.batch_size), desc="Generating"):
            batch_rows = rows[start : start + args.batch_size]
            prompts = [row["prompt"] for row in batch_rows]
            total_prompt_chars += sum(len(prompt) for prompt in prompts)
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_prompt_length,
            ).to(model.device)
            generation_kwargs: dict[str, Any] = {
                "max_new_tokens": args.max_new_tokens,
                "do_sample": args.temperature > 0,
                "pad_token_id": tokenizer.eos_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if args.temperature > 0:
                generation_kwargs["temperature"] = args.temperature
                generation_kwargs["top_p"] = args.top_p
            with torch.no_grad():
                output_ids = model.generate(**inputs, **generation_kwargs)
            prompt_width = inputs["input_ids"].shape[1]
            for row, sequence in zip(batch_rows, output_ids):
                new_ids = sequence[prompt_width:]
                generated = strip_code_fences(tokenizer.decode(new_ids, skip_special_tokens=True))
                total_program_chars += len(generated)
                generated_count += 1
                out = {
                    "sample_id": row["sample_id"],
                    "sample_dir": row["sample_dir"],
                    "prompt": row["prompt"],
                    "user_text": row.get("user_text"),
                    "prompt_source": row.get("prompt_source"),
                    "reference_program": row.get("target_program"),
                    "reference_program_path": row.get("reference_program_path"),
                    "reference_feature_tree_path": row.get("reference_feature_tree_path"),
                    "reference_metadata_path": row.get("reference_metadata_path"),
                    "generated_program": generated,
                }
                handle.write(json.dumps(out, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()

    report = {
        "model_name": args.model_name,
        "adapter_dir": str(args.adapter_dir) if args.adapter_dir else None,
        "input_jsonl": str(args.input_jsonl),
        "output_jsonl": str(args.output_jsonl),
        "generated_count": generated_count,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "batch_size": args.batch_size,
        "max_prompt_length": args.max_prompt_length,
        "resume": bool(args.resume),
        "skipped_existing": len(done_sample_ids),
        "runtime_seconds": round(time.time() - started, 3),
        "average_prompt_chars": round(total_prompt_chars / max(1, generated_count), 3),
        "average_generated_program_chars": round(total_program_chars / max(1, generated_count), 3),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    report_path = args.output_jsonl.with_name(args.output_jsonl.stem + "_generation_report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote predictions: {args.output_jsonl}")
    print(f"Generation report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

