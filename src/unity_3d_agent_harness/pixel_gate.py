#!/usr/bin/env python3
"""Zero-LLM deterministic pixel pre-gate for automated 3D render pipelines.

Validates candidate RGBA renders before multimodal model review or human QA:
  1. non_blank: rejects fully transparent, black, or flat-uniform frames
  2. resolution_match: enforces exact pixel dimensions against a paired baseline
  3. alpha_halo: O(H*W) 2D prefix-sum local-contrast dark-fringe / dark-border
     detector that catches transparent-edge shader halos while protecting
     legitimate dark hair or dark garments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rgba(
    path: Path | str,
    *,
    include_sha256: bool = True,
    kb_decimals: int = 2,
) -> tuple[np.ndarray, dict]:
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Image not found: {p}")
    with Image.open(p) as im:
        w, h = im.size
        mode = im.mode
        arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    meta: dict = {
        "path": str(p),
        "file": p.name,
        "width": w,
        "height": h,
        "mode": mode,
        "kb": round(p.stat().st_size / 1024.0, kb_decimals),
    }
    if include_sha256:
        meta["sha256"] = sha256_file(p)
    return arr, meta


def compute_pixel_stats(arr: np.ndarray, *, dark_luma_threshold: float = 28.0) -> dict:
    """Compute luminance, alpha masks, and subject bounding-box stats for an RGBA frame."""
    h, w = arr.shape[:2]
    total = max(1, w * h)
    r = arr[:, :, 0].astype(np.float32)
    g = arr[:, :, 1].astype(np.float32)
    b = arr[:, :, 2].astype(np.float32)
    a = arr[:, :, 3]
    luma = 0.299 * r + 0.587 * g + 0.114 * b

    visible_mask = a > 8
    non_black_mask = visible_mask & (luma > 10.0)
    opaque_mask = a >= 250
    semi_mask = (a > 8) & (a < 250)
    transparent_mask = a <= 8
    has_transparency = bool(np.any(a < 250))

    subject_mask = visible_mask if has_transparency else non_black_mask
    ys, xs = np.where(subject_mask)
    if len(xs) > 0:
        bx0, bx1 = int(xs.min()), int(xs.max()) + 1
        by0, by1 = int(ys.min()), int(ys.max()) + 1
        bbox = [bx0, by0, bx1 - bx0, by1 - by0]
        bbox_area_pct = round(((bx1 - bx0) * (by1 - by0)) / total * 100.0, 2)
    else:
        bbox = [0, 0, 0, 0]
        bbox_area_pct = 0.0

    semi_count = int(semi_mask.sum())
    dark_semi_count = int((semi_mask & (luma < dark_luma_threshold)).sum())
    return {
        "width": w,
        "height": h,
        "total": total,
        "luma": luma,
        "alpha": a,
        "visible_mask": visible_mask,
        "non_black_mask": non_black_mask,
        "opaque_mask": opaque_mask,
        "semi_mask": semi_mask,
        "transparent_mask": transparent_mask,
        "has_transparency": has_transparency,
        "non_blank_pct": float(non_black_mask.sum()) / total * 100.0,
        "opaque_pct": float(opaque_mask.sum()) / total * 100.0,
        "semi_count": semi_count,
        "semi_alpha_pct": float(semi_count) / total * 100.0,
        "dark_semi_count": dark_semi_count,
        "bbox": bbox,
        "bbox_area_pct": bbox_area_pct,
    }


def local_masked_mean(
    values: np.ndarray,
    mask: np.ndarray,
    radius: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute O(H*W) local mean of `values` over `mask` within Chebyshev `radius` via 2D prefix sums."""
    if radius < 0:
        raise ValueError(f"radius must be >= 0, got {radius}")
    v = np.where(mask, values.astype(np.float64), 0.0)
    c = mask.astype(np.int32)
    if radius == 0:
        has_ref = c > 0
        return np.where(has_ref, v, 0.0).astype(np.float32), has_ref
    vp = np.pad(v, ((radius + 1, radius), (radius + 1, radius)), mode="constant")
    cp = np.pad(c, ((radius + 1, radius), (radius + 1, radius)), mode="constant")
    vs = vp.cumsum(axis=0).cumsum(axis=1)
    cs = cp.cumsum(axis=0).cumsum(axis=1)
    span = 2 * radius + 1
    win_sum = vs[span:, span:] - vs[:-span, span:] - vs[span:, :-span] + vs[:-span, :-span]
    win_cnt = cs[span:, span:] - cs[:-span, span:] - cs[span:, :-span] + cs[:-span, :-span]
    has_ref = win_cnt > 0
    local_mean = np.where(has_ref, win_sum / np.maximum(1, win_cnt), 0.0)
    return local_mean.astype(np.float32), has_ref


def analyze_rgba(
    arr: np.ndarray,
    *,
    min_non_blank_pct: float = 0.5,
    min_uniform_std: float = 1.5,
    dark_luma_threshold: float = 28.0,
    max_halo_ratio: float = 0.25,
    min_halo_edge_pixels: int = 16,
    bright_ref_luma: float = 60.0,
    min_halo_contrast_drop: float = 32.0,
) -> tuple[dict, dict, dict]:
    st = compute_pixel_stats(arr, dark_luma_threshold=dark_luma_threshold)
    luma = st["luma"]
    a = st["alpha"]
    opaque_mask = st["opaque_mask"]
    semi_mask = st["semi_mask"]
    transparent_mask = st["transparent_mask"]
    has_transparency = st["has_transparency"]

    non_blank_pct = st["non_blank_pct"]
    opaque_pct = st["opaque_pct"]
    semi_count = st["semi_count"]
    semi_alpha_pct = st["semi_alpha_pct"]
    rgb_channel_stds = np.std(arr[:, :, :3], axis=(0, 1), dtype=np.float64)
    rgb_std = float(rgb_channel_stds.max())
    alpha_std = float(np.std(a.astype(np.float32)))
    is_flat_uniform = (rgb_std < min_uniform_std) and (alpha_std < min_uniform_std)

    non_blank_passed = (non_blank_pct >= min_non_blank_pct) and (not is_flat_uniform)
    non_blank_check = {
        "passed": non_blank_passed,
        "non_blank_pct": round(non_blank_pct, 3),
        "min_non_blank_pct": min_non_blank_pct,
        "opaque_pct": round(opaque_pct, 3),
        "rgb_std": round(rgb_std, 3),
        "rgb_channel_stds": [round(float(v), 3) for v in rgb_channel_stds],
        "min_uniform_std": min_uniform_std,
        "is_flat_uniform": is_flat_uniform,
    }

    semi_dark_count = 0
    semi_active = semi_count >= min_halo_edge_pixels
    semi_dark_ratio = 0.0
    if semi_active and bool(opaque_mask.any()):
        local_opaque_luma, has_opaque_ref = local_masked_mean(luma, opaque_mask, radius=2)
        semi_halo_mask = (
            semi_mask
            & (luma < dark_luma_threshold)
            & has_opaque_ref
            & (local_opaque_luma >= bright_ref_luma)
            & ((local_opaque_luma - luma) >= min_halo_contrast_drop)
        )
        semi_dark_count = int(semi_halo_mask.sum())
        semi_dark_ratio = float(semi_dark_count) / float(semi_count)

    border_dark_ratio = 0.0
    border_count = 0
    border_dark_count = 0
    border_active = False
    interior_mean_luma: float | None = None
    if bool(transparent_mask.any()):
        adj_trans = np.zeros_like(transparent_mask)
        adj_trans[1:, :] |= transparent_mask[:-1, :]
        adj_trans[:-1, :] |= transparent_mask[1:, :]
        adj_trans[:, 1:] |= transparent_mask[:, :-1]
        adj_trans[:, :-1] |= transparent_mask[:, 1:]
        border_opaque = opaque_mask & adj_trans
        interior_opaque = opaque_mask & (~adj_trans)
        border_count = int(border_opaque.sum())
        if border_count >= min_halo_edge_pixels and bool(interior_opaque.any()):
            interior_mean_luma = round(float(luma[interior_opaque].mean()), 2)
            local_int_luma, has_int_ref = local_masked_mean(luma, interior_opaque, radius=1)
            border_halo_mask = (
                border_opaque
                & (luma < dark_luma_threshold)
                & has_int_ref
                & (local_int_luma >= bright_ref_luma)
                & ((local_int_luma - luma) >= min_halo_contrast_drop)
            )
            bright_adj_border_count = int((border_opaque & has_int_ref & (local_int_luma >= bright_ref_luma)).sum())
            if bright_adj_border_count > 0:
                border_active = True
                border_dark_count = int(border_halo_mask.sum())
                border_dark_ratio = float(border_dark_count) / float(border_count)

    halo_ratio = max(semi_dark_ratio if semi_active else 0.0, border_dark_ratio if border_active else 0.0)
    alpha_halo_check = {
        "passed": halo_ratio <= max_halo_ratio,
        "skipped": not has_transparency,
        "has_alpha_edges": semi_active or border_active,
        "halo_ratio": round(halo_ratio, 4),
        "max_halo_ratio": max_halo_ratio,
        "semi_pixels": semi_count,
        "semi_dark_pixels": semi_dark_count,
        "semi_dark_ratio": round(semi_dark_ratio, 4),
        "border_opaque_pixels": border_count,
        "border_dark_pixels": border_dark_count,
        "border_dark_ratio": round(border_dark_ratio, 4),
        "interior_mean_luma": interior_mean_luma,
    }

    candidate_stats = {
        "non_blank_pct": round(non_blank_pct, 3),
        "opaque_pct": round(opaque_pct, 3),
        "semi_alpha_pct": round(semi_alpha_pct, 3),
        "rgb_std": round(rgb_std, 3),
        "bbox": st["bbox"],
        "bbox_area_pct": st["bbox_area_pct"],
    }
    return non_blank_check, alpha_halo_check, candidate_stats


def evaluate_frame(
    candidate_path: Path | str,
    *,
    baseline_path: Path | str | None = None,
    min_non_blank_pct: float = 0.5,
    min_uniform_std: float = 1.5,
    dark_luma_threshold: float = 28.0,
    max_halo_ratio: float = 0.25,
) -> dict:
    cand_p = Path(candidate_path).resolve()
    cand_arr, cand_meta = load_rgba(cand_p)
    cand_h, cand_w = cand_arr.shape[:2]

    base_meta = None
    if baseline_path is not None:
        _, base_meta = load_rgba(Path(baseline_path).resolve())

    non_blank_check, alpha_halo_check, cand_stats = analyze_rgba(
        cand_arr,
        min_non_blank_pct=min_non_blank_pct,
        min_uniform_std=min_uniform_std,
        dark_luma_threshold=dark_luma_threshold,
        max_halo_ratio=max_halo_ratio,
    )

    fail_reasons: list[str] = []
    if not non_blank_check["passed"]:
        if non_blank_check["non_blank_pct"] < min_non_blank_pct:
            fail_reasons.append(
                f"blank_render: non_blank_pct={non_blank_check['non_blank_pct']}% < {min_non_blank_pct}%"
            )
        else:
            fail_reasons.append(
                f"blank_flat_uniform: rgb_std={non_blank_check['rgb_std']} < {min_uniform_std}"
            )

    res_mismatch = base_meta is not None and (cand_w, cand_h) != (base_meta["width"], base_meta["height"])
    res_check = {
        "passed": not res_mismatch,
        "skipped": base_meta is None,
        "candidate": [cand_w, cand_h],
        "baseline": [base_meta["width"], base_meta["height"]] if base_meta else None,
    }
    if res_mismatch and base_meta is not None:
        fail_reasons.append(
            f"resolution_mismatch: baseline={base_meta['width']}x{base_meta['height']} vs candidate={cand_w}x{cand_h}"
        )

    if not alpha_halo_check["passed"]:
        fail_reasons.append(
            f"alpha_dark_halo: halo_ratio={alpha_halo_check['halo_ratio']} > {max_halo_ratio} "
            f"(semi={alpha_halo_check['semi_dark_ratio']}, border={alpha_halo_check['border_dark_ratio']})"
        )

    checks = {
        "non_blank": non_blank_check,
        "resolution_match": res_check,
        "alpha_halo": alpha_halo_check,
    }
    passed = all(c["passed"] for c in checks.values())
    return {
        "ok": True,
        "pass": passed,
        "llm_tokens_used": 0,
        "candidate": str(cand_p),
        "checks": checks,
        "metrics": {
            "candidate": {**cand_meta, **cand_stats},
            "baseline": base_meta,
        },
        "fail_reasons": fail_reasons,
    }


def evaluate_batch(jobs: Sequence[dict], defaults: dict | None = None) -> dict:
    if not isinstance(jobs, (list, tuple)) or len(jobs) == 0:
        raise ValueError("Batch mode requires a non-empty 'jobs' list")
    opts = defaults if isinstance(defaults, dict) else {}
    results: list[dict] = []
    failures: list[dict] = []
    for idx, job in enumerate(jobs):
        if not isinstance(job, dict) or not job.get("candidate"):
            raise ValueError(f"Batch job #{idx} missing 'candidate' path")
        job_id = str(job.get("id") or Path(str(job["candidate"])).name)
        verdict = evaluate_frame(
            job["candidate"],
            baseline_path=job.get("baseline"),
            min_non_blank_pct=float(job.get("min_non_blank_pct", opts.get("min_non_blank_pct", 0.5))),
            min_uniform_std=float(job.get("min_uniform_std", opts.get("min_uniform_std", 1.5))),
            dark_luma_threshold=float(job.get("dark_luma_threshold", opts.get("dark_luma_threshold", 28.0))),
            max_halo_ratio=float(job.get("max_halo_ratio", opts.get("max_halo_ratio", 0.25))),
        )
        entry = {
            "id": job_id,
            "pass": verdict["pass"],
            "candidate": verdict["candidate"],
            "fail_reasons": verdict["fail_reasons"],
            "checks": verdict["checks"],
        }
        results.append(entry)
        if not verdict["pass"]:
            failures.append(entry)
    return {
        "ok": True,
        "pass": len(failures) == 0,
        "llm_tokens_used": 0,
        "checked": len(results),
        "passed_count": len(results) - len(failures),
        "failed_count": len(failures),
        "failures": failures,
        "results": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-LLM deterministic pixel pre-gate for 3D renders")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--candidate", help="Evaluate a single candidate RGBA render")
    group.add_argument("--batch-stdin", action="store_true", help="Read JSON {jobs:[...]} from stdin")
    parser.add_argument("--baseline", help="Optional baseline render for resolution parity check")
    parser.add_argument("--max-halo-ratio", type=float, default=0.25)
    try:
        args = parser.parse_args(argv)
        if args.batch_stdin:
            req = json.load(sys.stdin)
            jobs = req.get("jobs") if isinstance(req, dict) else req
            defaults = req.get("defaults") if isinstance(req, dict) else None
            verdict = evaluate_batch(jobs, defaults=defaults)
        else:
            verdict = evaluate_frame(
                args.candidate,
                baseline_path=args.baseline,
                max_halo_ratio=args.max_halo_ratio,
            )
        print(json.dumps(verdict, ensure_ascii=False, indent=2))
        return 0 if verdict["pass"] else 1
    except Exception as exc:
        err = {"ok": False, "pass": False, "llm_tokens_used": 0, "error": str(exc)}
        print(json.dumps(err, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
