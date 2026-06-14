from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVAL_ROWS = ROOT / "outputs/evaluation_full_mixed_flluma/evaluation_rows.jsonl"
DEFAULT_PROGRAM_DIR = ROOT / "outputs/evaluation_full_mixed_flluma/generated_programs"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/chamfer_full_mixed"


def env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name, "").strip()
    return Path(value) if value else default


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name, "").strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "y", "on"}


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def export_one(program_path: Path, output_xyz: Path, point_count: int, sampling: str, seed: int) -> dict[str, Any]:
    from flluma.api import Part
    from flluma.api import evaluation

    part = Part.from_program(program_path)
    shape = part.build()
    output_xyz.parent.mkdir(parents=True, exist_ok=True)
    evaluation.export_pointcloud(
        shape,
        output_xyz,
        point_count=point_count,
        normals=False,
        face_ids=False,
        binary=False,
        sampling=sampling,
        format="xyz",
        preserve_small_faces=True,
        min_points_per_face=1,
        random_seed=seed,
    )
    return {
        "pointcloud_exists": output_xyz.exists(),
        "pointcloud_bytes": output_xyz.stat().st_size if output_xyz.exists() else 0,
    }


def main() -> int:
    started = time.time()
    eval_rows = env_path("CHAMFER_EVAL_ROWS", DEFAULT_EVAL_ROWS)
    program_dir = env_path("CHAMFER_PROGRAM_DIR", DEFAULT_PROGRAM_DIR)
    output_dir = env_path("CHAMFER_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)
    point_dir = output_dir / "generated_pointclouds"
    limit = env_int("CHAMFER_LIMIT", 0)
    point_count = env_int("CHAMFER_POINT_COUNT", 2048)
    sampling = os.environ.get("CHAMFER_SAMPLING", "surface_uv")
    seed = env_int("CHAMFER_RANDOM_SEED", 1337)
    resume = env_bool("CHAMFER_RESUME", True)

    output_dir.mkdir(parents=True, exist_ok=True)
    point_dir.mkdir(parents=True, exist_ok=True)

    candidates = []
    for row in read_jsonl(eval_rows):
        if not row.get("step_export_ok"):
            continue
        sample_id = str(row.get("sample_id") or "").strip()
        sample_dir = str(row.get("sample_dir") or "").strip()
        if not sample_id or not sample_dir:
            continue
        candidates.append({"sample_id": sample_id, "sample_dir": sample_dir})
        if limit > 0 and len(candidates) >= limit:
            break

    rows: list[dict[str, Any]] = []
    ok_count = 0
    skipped_count = 0
    for index, item in enumerate(candidates, 1):
        sample_id = item["sample_id"]
        program_path = program_dir / f"{sample_id}.py"
        output_xyz = point_dir / f"{sample_id}.xyz"
        out_row = {
            "sample_id": sample_id,
            "sample_dir": item["sample_dir"],
            "program_path": str(program_path),
            "generated_pointcloud": str(output_xyz),
            "point_count": point_count,
            "ok": False,
            "skipped_existing": False,
            "error": None,
        }
        try:
            if resume and output_xyz.exists() and output_xyz.stat().st_size > 0:
                out_row["ok"] = True
                out_row["skipped_existing"] = True
                out_row["pointcloud_exists"] = True
                out_row["pointcloud_bytes"] = output_xyz.stat().st_size
                skipped_count += 1
            else:
                if not program_path.exists():
                    raise FileNotFoundError(f"missing generated program: {program_path}")
                out_row.update(export_one(program_path, output_xyz, point_count, sampling, seed))
                out_row["ok"] = bool(out_row.get("pointcloud_exists")) and int(out_row.get("pointcloud_bytes") or 0) > 0
            if out_row["ok"]:
                ok_count += 1
        except Exception as exc:
            out_row["error"] = f"{exc.__class__.__name__}: {exc}"
        rows.append(out_row)
        if index % 100 == 0 or index == len(candidates):
            print(f"exported/checkpoint {index}/{len(candidates)} ok={ok_count} skipped={skipped_count}")

    manifest_path = output_dir / "pointcloud_export_manifest.jsonl"
    summary_path = output_dir / "pointcloud_export_summary.json"
    write_jsonl(manifest_path, rows)
    summary = {
        "eval_rows": str(eval_rows),
        "program_dir": str(program_dir),
        "output_dir": str(output_dir),
        "generated_pointcloud_dir": str(point_dir),
        "candidate_step_export_valid": len(candidates),
        "export_ok": ok_count,
        "export_failed": len(candidates) - ok_count,
        "skipped_existing": skipped_count,
        "point_count": point_count,
        "sampling": sampling,
        "random_seed": seed,
        "limit": limit,
        "runtime_seconds": round(time.time() - started, 3),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
