from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = ROOT / "FllumaOne-100K"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/chamfer_full_mixed"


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


def load_reference_npz(path: Path) -> np.ndarray:
    with np.load(path) as data:
        if "points" not in data.files:
            raise KeyError(f"{path} does not contain a 'points' array")
        points = np.asarray(data["points"], dtype=np.float32)
    return clean_points(points)


def load_xyz(path: Path) -> np.ndarray:
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            parts = line.strip().replace(",", " ").split()
            if len(parts) < 3:
                continue
            try:
                rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"no XYZ points found in {path}")
    return clean_points(np.asarray(rows, dtype=np.float32))


def clean_points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"point array must have shape [N, 3], got {points.shape}")
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) == 0:
        raise ValueError("point array is empty after filtering non-finite rows")
    return points


def normalize_by_reference_bbox(ref: np.ndarray, gen: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    lo = ref.min(axis=0)
    hi = ref.max(axis=0)
    center = (lo + hi) * 0.5
    extent = hi - lo
    scale = float(np.max(extent) * 0.5)
    if not math.isfinite(scale) or scale <= 1e-12:
        raise ValueError("reference point cloud has degenerate bounding box")
    return (ref - center) / scale, (gen - center) / scale, scale


def chamfer_torch(ref: np.ndarray, gen: np.ndarray, device: str, chunk_size: int) -> float:
    import torch

    ref_t = torch.from_numpy(ref.astype(np.float32, copy=False)).to(device)
    gen_t = torch.from_numpy(gen.astype(np.float32, copy=False)).to(device)

    def mean_min_squared(a: Any, b: Any) -> Any:
        mins = []
        for start in range(0, a.shape[0], chunk_size):
            chunk = a[start : start + chunk_size]
            distances = torch.cdist(chunk, b, p=2)
            mins.append(torch.amin(distances * distances, dim=1))
        return torch.cat(mins).mean()

    value = 0.5 * (mean_min_squared(ref_t, gen_t) + mean_min_squared(gen_t, ref_t))
    return float(value.detach().cpu().item())


def chamfer_numpy(ref: np.ndarray, gen: np.ndarray, chunk_size: int) -> float:
    def mean_min_squared(a: np.ndarray, b: np.ndarray) -> float:
        mins = []
        for start in range(0, len(a), chunk_size):
            chunk = a[start : start + chunk_size]
            diff = chunk[:, None, :] - b[None, :, :]
            dist2 = np.sum(diff * diff, axis=2)
            mins.append(np.min(dist2, axis=1))
        return float(np.concatenate(mins).mean())

    return 0.5 * (mean_min_squared(ref, gen) + mean_min_squared(gen, ref))


def chamfer_distance(ref: np.ndarray, gen: np.ndarray, backend: str, device: str, chunk_size: int) -> float:
    if backend == "torch":
        return chamfer_torch(ref, gen, device=device, chunk_size=chunk_size)
    if backend == "numpy":
        return chamfer_numpy(ref, gen, chunk_size=chunk_size)
    try:
        return chamfer_torch(ref, gen, device=device, chunk_size=chunk_size)
    except Exception:
        return chamfer_numpy(ref, gen, chunk_size=chunk_size)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summarize(rows: list[dict[str, Any]], started: float, args: argparse.Namespace) -> dict[str, Any]:
    values = [float(row["chamfer_distance"]) for row in rows if row.get("ok") and isinstance(row.get("chamfer_distance"), (int, float))]
    return {
        "dataset_root": str(args.dataset_root),
        "export_manifest": str(args.export_manifest),
        "output_dir": str(args.output_dir),
        "normalization": "reference_bbox",
        "backend": args.backend,
        "device": args.device,
        "count": len(rows),
        "ok_count": len(values),
        "failed_count": len(rows) - len(values),
        "mean_chamfer_distance": float(np.mean(values)) if values else None,
        "median_chamfer_distance": float(np.median(values)) if values else None,
        "p90_chamfer_distance": percentile(values, 90),
        "p95_chamfer_distance": percentile(values, 95),
        "min_chamfer_distance": float(np.min(values)) if values else None,
        "max_chamfer_distance": float(np.max(values)) if values else None,
        "runtime_seconds": round(time.time() - started, 3),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute normalized Chamfer Distance for FllumaOne generated CAD outputs.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--export-manifest", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--backend", choices=["auto", "torch", "numpy"], default="auto")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk-size", type=int, default=512)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.export_manifest is None:
        args.export_manifest = args.output_dir / "pointcloud_export_manifest.jsonl"

    rows: list[dict[str, Any]] = []
    candidates = [row for row in read_jsonl(args.export_manifest) if row.get("ok")]
    if args.limit > 0:
        candidates = candidates[: args.limit]

    for index, item in enumerate(candidates, 1):
        sample_id = str(item.get("sample_id"))
        sample_dir = str(item.get("sample_dir"))
        generated_path = Path(str(item.get("generated_pointcloud")))
        reference_path = args.dataset_root / sample_dir / "point_cloud.npz"
        row: dict[str, Any] = {
            "sample_id": sample_id,
            "sample_dir": sample_dir,
            "reference_pointcloud": str(reference_path),
            "generated_pointcloud": str(generated_path),
            "ok": False,
            "chamfer_distance": None,
            "reference_points": None,
            "generated_points": None,
            "reference_bbox_scale": None,
            "error": None,
        }
        try:
            ref = load_reference_npz(reference_path)
            gen = load_xyz(generated_path)
            ref_n, gen_n, scale = normalize_by_reference_bbox(ref, gen)
            cd = chamfer_distance(ref_n, gen_n, backend=args.backend, device=args.device, chunk_size=args.chunk_size)
            row.update(
                {
                    "ok": True,
                    "chamfer_distance": cd,
                    "reference_points": int(ref.shape[0]),
                    "generated_points": int(gen.shape[0]),
                    "reference_bbox_scale": scale,
                }
            )
        except Exception as exc:
            row["error"] = f"{exc.__class__.__name__}: {exc}"
        rows.append(row)
        if index % 100 == 0 or index == len(candidates):
            ok_count = sum(1 for item in rows if item.get("ok"))
            print(f"chamfer/checkpoint {index}/{len(candidates)} ok={ok_count}")

    rows_path = args.output_dir / "chamfer_rows.jsonl"
    csv_path = args.output_dir / "chamfer_rows.csv"
    summary_path = args.output_dir / "chamfer_summary.json"
    md_path = args.output_dir / "chamfer_summary.md"

    write_jsonl(rows_path, rows)
    fieldnames = list(rows[0].keys()) if rows else []
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize(rows, started, args)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    md = [
        "| Metric | Value |",
        "|---|---:|",
        f"| Evaluated samples | {summary['ok_count']} |",
        f"| Mean Chamfer Distance | {summary['mean_chamfer_distance']:.8f} |" if summary["mean_chamfer_distance"] is not None else "| Mean Chamfer Distance |  |",
        f"| Median Chamfer Distance | {summary['median_chamfer_distance']:.8f} |" if summary["median_chamfer_distance"] is not None else "| Median Chamfer Distance |  |",
        f"| P90 Chamfer Distance | {summary['p90_chamfer_distance']:.8f} |" if summary["p90_chamfer_distance"] is not None else "| P90 Chamfer Distance |  |",
        f"| P95 Chamfer Distance | {summary['p95_chamfer_distance']:.8f} |" if summary["p95_chamfer_distance"] is not None else "| P95 Chamfer Distance |  |",
    ]
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(md_path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
