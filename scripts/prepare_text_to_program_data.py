from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = EXPERIMENT_ROOT / "FllumaOne-100K"
DEFAULT_OUTPUT_ROOT = EXPERIMENT_ROOT / "data"

SCALES = {
    "sanity": {"train": 1000, "val": 100, "test": 100},
    "10k": {"train": 10000, "val": 1000, "test": 1000},
    "full": {"train": 80000, "val": 10000, "test": 10000},
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl_first(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                return json.loads(line)
    return None


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def read_split(dataset_dir: Path, split_name: str) -> list[str]:
    split_path = dataset_dir / "splits" / f"{split_name}.txt"
    if not split_path.exists():
        raise FileNotFoundError(f"Missing split file: {split_path}")
    return [
        line.strip().replace("\\", "/")
        for line in split_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def deterministic_prompt(descriptions: dict[str, Any]) -> tuple[str, str]:
    instruction_variants = descriptions.get("instruction_variants")
    if isinstance(instruction_variants, list):
        for item in instruction_variants:
            if isinstance(item, dict):
                value = item.get("input")
                if isinstance(value, str) and value.strip():
                    return value.strip(), "descriptions:instruction_variants"

    caption_variants = descriptions.get("caption_variants")
    if isinstance(caption_variants, list):
        captions = [str(item).strip() for item in caption_variants if str(item).strip()]
        if captions:
            return " ".join(captions[:3]), "descriptions:caption_variants"

    facts = descriptions.get("facts") if isinstance(descriptions.get("facts"), dict) else {}
    category = facts.get("display_category") or facts.get("category") or "CAD part"
    feature_count = facts.get("feature_count", "unknown")
    bbox = facts.get("bbox_size") or []
    if len(bbox) == 3:
        bbox_text = " by ".join(str(round(float(v), 3)) for v in bbox)
    else:
        bbox_text = "unknown size"
    return (
        f"Generate an editable {category} CAD model with {feature_count} features "
        f"and an approximate {bbox_text} mm envelope.",
        "descriptions:fallback",
    )


def llm_prompt(sample_dir: Path) -> tuple[str, str] | None:
    llm = read_jsonl_first(sample_dir / "text" / "llm_descriptions.jsonl")
    if not llm:
        return None

    for key in (
        "user_prompt",
        "prompt",
        "retrieval_caption",
        "caption",
        "comprehensive_description",
        "technical_description",
        "description",
    ):
        value = llm.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip(), f"llm:{key}"

    variants = llm.get("user_prompt_variants") or llm.get("prompt_variants")
    if isinstance(variants, list):
        for value in variants:
            if isinstance(value, str) and value.strip():
                return value.strip(), "llm:prompt_variants"
    return None


def pick_prompt(sample_dir: Path, descriptions: dict[str, Any], prompt_mode: str, rng: random.Random) -> tuple[str, str]:
    if prompt_mode == "deterministic":
        return deterministic_prompt(descriptions)
    if prompt_mode == "llm":
        return llm_prompt(sample_dir) or deterministic_prompt(descriptions)
    if prompt_mode == "mixed":
        if rng.random() < 0.5:
            return llm_prompt(sample_dir) or deterministic_prompt(descriptions)
        return deterministic_prompt(descriptions)
    raise ValueError(f"unknown prompt mode: {prompt_mode}")


def make_prompt(user_text: str) -> str:
    return (
        "Generate a Flluma Python CAD program from the following user request.\n"
        "Return only Python code. The code must define a variable named part.\n"
        "Use Parameters() and Part(...). Do not include Markdown fences.\n\n"
        f"User request:\n{user_text.strip()}\n\n"
        "Flluma Python program:"
    )


def build_rows(
    dataset_dir: Path,
    rel_paths: list[str],
    count: int,
    seed: int,
    prompt_mode: str,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    selected = list(rel_paths)
    rng.shuffle(selected)
    if count > 0:
        selected = selected[: min(count, len(selected))]

    rows: list[dict[str, Any]] = []
    skipped = 0
    for rel_path in selected:
        sample_dir = dataset_dir / rel_path
        program_path = sample_dir / "program.py"
        descriptions_path = sample_dir / "text" / "descriptions.json"
        feature_tree_path = sample_dir / "feature_tree.json"
        metadata_path = sample_dir / "metadata.json"
        if not program_path.exists() or not descriptions_path.exists():
            skipped += 1
            continue

        descriptions = read_json(descriptions_path)
        user_text, prompt_source = pick_prompt(sample_dir, descriptions, prompt_mode, rng)
        target_program = program_path.read_text(encoding="utf-8").strip()
        rows.append(
            {
                "sample_id": sample_dir.name,
                "sample_dir": rel_path,
                "prompt": make_prompt(user_text),
                "user_text": user_text,
                "prompt_source": prompt_source,
                "target_program": target_program,
                "reference_program_path": str(program_path),
                "reference_feature_tree_path": str(feature_tree_path) if feature_tree_path.exists() else None,
                "reference_metadata_path": str(metadata_path) if metadata_path.exists() else None,
                "dataset_root": str(dataset_dir),
            }
        )

    if skipped:
        print(f"Skipped {skipped} rows with missing program or description files.")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare FllumaOne text-to-program JSONL splits.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--scale", choices=sorted(SCALES), default="sanity")
    parser.add_argument("--prompt-mode", choices=["deterministic", "llm", "mixed"], default="mixed")
    parser.add_argument("--train-samples", type=int, default=None)
    parser.add_argument("--val-samples", type=int, default=None)
    parser.add_argument("--test-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260527)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    counts = dict(SCALES[args.scale])
    if args.train_samples is not None:
        counts["train"] = args.train_samples
    if args.val_samples is not None:
        counts["val"] = args.val_samples
    if args.test_samples is not None:
        counts["test"] = args.test_samples

    output_dir = args.output_root / f"{args.scale}_{args.prompt_mode}"
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "dataset_dir": str(args.dataset_dir),
        "output_dir": str(output_dir),
        "scale": args.scale,
        "prompt_mode": args.prompt_mode,
        "seed": args.seed,
        "read_only_dataset": True,
        "splits": {},
    }

    for offset, split_name in enumerate(("train", "val", "test")):
        rel_paths = read_split(args.dataset_dir, split_name)
        rows = build_rows(args.dataset_dir, rel_paths, counts[split_name], args.seed + offset, args.prompt_mode)
        output_path = output_dir / f"{split_name}.jsonl"
        write_jsonl(output_path, rows)
        source_counts: dict[str, int] = {}
        for row in rows:
            key = str(row.get("prompt_source", "unknown")).split(":", 1)[0]
            source_counts[key] = source_counts.get(key, 0) + 1
        manifest["splits"][split_name] = {
            "available": len(rel_paths),
            "requested": counts[split_name],
            "written": len(rows),
            "path": str(output_path),
            "prompt_sources": source_counts,
        }
        print(f"{split_name}: wrote {len(rows)} rows to {output_path}")

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


