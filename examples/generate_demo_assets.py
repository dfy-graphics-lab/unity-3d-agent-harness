#!/usr/bin/env python3
"""Generate procedural 3D cel-shaded demo assets, gate report, and visual boards.

Zero external assets or copyrighted models: all 3 test renders are synthesized
deterministically from signed-distance fields (SDF) + analytic 3D cel-shading
using NumPy and Pillow, then verified end-to-end through
``unity_3d_agent_harness.pixel_gate`` and ``unity_3d_agent_harness.board``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unity_3d_agent_harness import board, pixel_gate  # noqa: E402

DEMO_REL_PATHS = {
    "baseline": "examples/renders/baseline_clean_alpha.png",
    "defect": "examples/renders/defect_dark_alpha_halo.png",
    "control": "examples/renders/control_dark_hair_ok.png",
}

COMPARISON_LABELS = [
    "PASS: Clean Alpha",
    "FAIL: Dark Alpha-Halo",
    "PASS: Dark Hair (No False Pos)",
]

EDGE_CROP_LABELS = [
    "Baseline Edge (4x)",
    "Alpha-Halo Fringe (4x) - Blocked",
]


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """Polynomial smooth minimum for organic SDF blending."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def _sd_circle(x: np.ndarray, y: np.ndarray, cx: float, cy: float, r: float) -> np.ndarray:
    return np.hypot(x - cx, y - cy) - r


def _sd_ellipse(x: np.ndarray, y: np.ndarray, cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
    px = (x - cx) / rx
    py = (y - cy) / ry
    k0 = np.hypot(px, py)
    k1 = np.hypot(px / rx, py / ry)
    safe_k1 = np.where(k1 > 1e-6, k1, 1.0)
    return np.where(k1 > 1e-6, k0 * (k0 - 1.0) / safe_k1, -min(rx, ry))


def _sd_capsule(
    x: np.ndarray,
    y: np.ndarray,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    r: float,
) -> np.ndarray:
    pax = x - ax
    pay = y - ay
    bax = bx - ax
    bay = by - ay
    denom = max(1e-6, bax * bax + bay * bay)
    h = np.clip((pax * bax + pay * bay) / denom, 0.0, 1.0)
    return np.hypot(pax - bax * h, pay - bay * h) - r


def _sd_rounded_box(
    x: np.ndarray,
    y: np.ndarray,
    cx: float,
    cy: float,
    hx: float,
    hy: float,
    r: float,
) -> np.ndarray:
    qx = np.abs(x - cx) - (hx - r)
    qy = np.abs(y - cy) - (hy - r)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside - r


def _build_bust_fields(size: int = 320) -> dict[str, np.ndarray]:
    """Compute SDF, 3D analytic normals, and material masks for a stylized 3D bust."""
    s = size / 320.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    x = xx / s
    y = yy / s

    # 1. Stylized head + sleek bob/twin-lock hair silhouette
    d_head = _sd_circle(x, y, 160.0, 116.0, 52.0)
    d_crown = _sd_ellipse(x, y, 160.0, 98.0, 57.0, 44.0)
    d_lock_l = _sd_capsule(x, y, 112.0, 106.0, 102.0, 152.0, 14.5)
    d_lock_r = _sd_capsule(x, y, 208.0, 106.0, 218.0, 152.0, 14.5)
    d_hair_sil = _smin(_smin(d_head, d_crown, 14.0), _smin(d_lock_l, d_lock_r, 8.0), 11.0)

    # 2. Smooth neck + sculpted rounded shoulders / bust torso (no waist pinch)
    d_neck = _sd_capsule(x, y, 160.0, 160.0, 160.0, 198.0, 15.5)
    d_bust_dome = _sd_ellipse(x, y, 160.0, 240.0, 82.0, 52.0)
    d_bust_base = _sd_rounded_box(x, y, 160.0, 250.0, 74.0, 38.0, 28.0)
    d_bust = _smin(_smin(d_bust_dome, d_bust_base, 16.0), d_neck, 12.0)

    # Full unified character silhouette SDF (in output pixels)
    sdf = _smin(d_hair_sil, d_bust, 8.0) * s

    # Smooth 3D analytic normals: blend spherical head, cylindrical neck, and elliptical torso
    # without using interior SDF ridge gradients (eliminates midline crease artifacts).
    gy, gx = np.gradient(sdf)
    grad_mag = np.hypot(gx, gy) + 1e-6
    edge_nx = gx / grad_mag
    edge_ny = gy / grad_mag

    head_w = _smoothstep(172.0, 148.0, y)
    torso_w = _smoothstep(178.0, 202.0, y)
    neck_w = np.clip(1.0 - head_w - torso_w, 0.0, 1.0)

    hx = np.clip((x - 160.0) / 62.0, -0.95, 0.95)
    hy = np.clip((y - 110.0) / 62.0, -0.95, 0.95)
    nkx = np.clip((x - 160.0) / 24.0, -0.92, 0.92)
    nky = np.zeros_like(nkx)
    tx = np.clip((x - 160.0) / 92.0, -0.95, 0.95)
    ty = np.clip((y - 238.0) / 70.0, -0.95, 0.95)

    dome_nx = head_w * hx + neck_w * nkx + torso_w * tx
    dome_ny = head_w * hy + neck_w * nky + torso_w * ty

    # Only pull normals toward SDF contour right near the outer rim (never in the interior)
    rim_blend = _smoothstep(-14.0 * s, -1.5 * s, sdf)
    nx = dome_nx * (1.0 - 0.38 * rim_blend) + edge_nx * (0.38 * rim_blend)
    ny = dome_ny * (1.0 - 0.38 * rim_blend) + edge_ny * (0.38 * rim_blend)
    xy_sq = np.clip(nx * nx + ny * ny, 0.0, 0.92)
    nz = np.sqrt(1.0 - xy_sq)
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx, ny, nz = nx / n_len, ny / n_len, nz / n_len

    # Stylized dual-tone material zones:
    # - Curved headband/visor arc across upper head
    d_visor = np.abs(_sd_ellipse(x, y, 160.0, 118.0, 56.0, 25.0)) - 7.5
    visor_mask = _smoothstep(2.0, -2.0, d_visor) * _smoothstep(106.0, 96.0, y) * _smoothstep(54.0, 74.0, y)

    # - Sculpted shawl/tunic across shoulders with clean ivory V-collar
    collar_cut = (y - 195.0) - 0.65 * np.abs(x - 160.0)
    tunic_mask = _smoothstep(-2.5, 2.5, collar_cut) * _smoothstep(184.0, 198.0, y)
    accent_mask = np.clip(np.maximum(visor_mask, tunic_mask), 0.0, 1.0)

    # Interior chest medallion (deep inside silhouette)
    d_emblem = _sd_circle(x, y, 160.0, 236.0, 12.5)
    emblem_mask = _smoothstep(1.8, -1.8, d_emblem)

    # Warm sculpted face area (lower front head)
    d_face = _sd_ellipse(x, y, 160.0, 129.0, 35.0, 31.0)
    face_mask = _smoothstep(2.5, -2.5, d_face) * _smoothstep(99.0, 110.0, y)

    return {
        "sdf": sdf,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "accent_mask": accent_mask,
        "emblem_mask": emblem_mask,
        "face_mask": face_mask,
        "s": np.array([s], dtype=np.float32),
    }


def render_demo_variant(variant: str, size: int = 320) -> np.ndarray:
    """Render one of ``baseline``, ``defect``, or ``control`` as an RGBA uint8 array."""
    if variant not in ("baseline", "defect", "control"):
        raise ValueError(f"Unknown demo variant: {variant!r}")

    f = _build_bust_fields(size=size)
    sdf = f["sdf"]
    nx, ny, nz = f["nx"], f["ny"], f["nz"]
    accent = f["accent_mask"]
    emblem = f["emblem_mask"]
    face = f["face_mask"]
    s = float(f["s"][0])

    # Key directional light (upper-left-front) + view vector (0, 0, 1)
    lx, ly, lz = -0.46, -0.56, 0.689
    ndotl = nx * lx + ny * ly + nz * lz

    # Soft 2-band anime cel-shading ramp
    cel_main = _smoothstep(-0.10, 0.22, ndotl)
    cel_hi = _smoothstep(0.55, 0.78, ndotl)

    # Blinn-Phong glossy specular lobe
    hx, hy, hz = lx, ly, lz + 1.0
    h_len = float(np.sqrt(hx * hx + hy * hy + hz * hz))
    ndoth = np.maximum(0.0, nx * (hx / h_len) + ny * (hy / h_len) + nz * (hz / h_len))
    spec = np.power(ndoth, 34.0)

    # Cool Fresnel rim highlight along the 3D contour
    rim = np.power(np.clip(1.0 - nz, 0.0, 1.0), 2.2) * _smoothstep(-0.15, 0.55, nx * 0.65 - ny * 0.55)

    if variant in ("baseline", "defect"):
        # Sculpted ivory porcelain primary + sea-blue stylized cel accent (no flat white blowout)
        lit_primary = np.array([236.0, 230.0, 222.0], dtype=np.float32)
        shd_primary = np.array([178.0, 194.0, 214.0], dtype=np.float32)
        lit_accent = np.array([92.0, 178.0, 234.0], dtype=np.float32)
        shd_accent = np.array([48.0, 114.0, 176.0], dtype=np.float32)
        face_tint = np.array([244.0, 224.0, 210.0], dtype=np.float32)
        emblem_rgb = np.array([242.0, 240.0, 234.0], dtype=np.float32)

        base_lit = lit_primary * (1.0 - accent[..., None]) + lit_accent * accent[..., None]
        base_shd = shd_primary * (1.0 - accent[..., None]) + shd_accent * accent[..., None]
        base_lit = base_lit * (1.0 - 0.55 * face[..., None]) + face_tint * (0.55 * face[..., None])

        rgb = base_shd + (base_lit - base_shd) * (0.22 + 0.78 * cel_main[..., None])
        rgb += np.array([12.0, 13.0, 15.0], dtype=np.float32) * cel_hi[..., None]
        rgb += np.array([34.0, 38.0, 44.0], dtype=np.float32) * spec[..., None]
        rgb += np.array([24.0, 42.0, 58.0], dtype=np.float32) * rim[..., None]
        rgb = rgb * (1.0 - 0.80 * emblem[..., None]) + emblem_rgb * (0.80 * emblem[..., None])
    else:
        # Control: genuine dark obsidian hair + midnight-indigo garment.
        # Keep perimeter local opaque luma < 50 so local-contrast halo detection
        # proves zero false positives on legitimate dark-toned subjects.
        lit_primary = np.array([28.0, 33.0, 52.0], dtype=np.float32)
        shd_primary = np.array([15.0, 18.0, 32.0], dtype=np.float32)
        lit_accent = np.array([22.0, 30.0, 58.0], dtype=np.float32)
        shd_accent = np.array([13.0, 18.0, 34.0], dtype=np.float32)

        base_lit = lit_primary * (1.0 - accent[..., None]) + lit_accent * accent[..., None]
        base_shd = shd_primary * (1.0 - accent[..., None]) + shd_accent * accent[..., None]
        rgb = base_shd + (base_lit - base_shd) * (0.24 + 0.76 * cel_main[..., None])

        # Glossy indigo specular sheen kept strictly in the interior (away from outer perimeter)
        interior_mask = _smoothstep(-5.0 * s, -15.0 * s, sdf)
        rgb += np.array([30.0, 40.0, 68.0], dtype=np.float32) * (spec * interior_mask)[..., None]
        rgb += np.array([10.0, 14.0, 26.0], dtype=np.float32) * (rim * 0.50)[..., None]

        # Subtle cool indigo chest medallion in the center
        emblem_rgb = np.array([62.0, 78.0, 122.0], dtype=np.float32)
        rgb = rgb * (1.0 - 0.85 * emblem[..., None]) + emblem_rgb * (0.85 * emblem[..., None])

    # Smooth anti-aliased straight-alpha silhouette edge (~2.4 px transition band)
    aa_inner = -1.1 * s
    aa_outer = 1.3 * s
    alpha_f = _smoothstep(aa_outer, aa_inner, sdf)
    alpha_u8 = np.clip(np.rint(alpha_f * 255.0), 0, 255).astype(np.uint8)

    if variant == "defect":
        # Simulate Unity Linear/Premultiplied black alpha-halo fringe along semi-transparent edge:
        # RGB gets crushed toward black (5, 7, 11) across the AA fringe while opaque interior stays bright.
        semi_mask = (alpha_u8 > 0) & (alpha_u8 < 250)
        a_norm = alpha_u8.astype(np.float32) / 255.0
        halo_rgb = np.array([5.0, 7.0, 11.0], dtype=np.float32)
        # Strong dark premultiplied crush across the entire semi-transparent band (luma < 22)
        keep = 0.08 * np.power(a_norm, 2.4)
        crushed = rgb * keep[..., None] + halo_rgb * (1.0 - keep[..., None])
        rgb = np.where(semi_mask[..., None], crushed, rgb)

    # Zero RGB strictly outside visible silhouette for clean PNG compression
    rgb = np.where((alpha_u8 > 0)[..., None], rgb, 0.0)
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    rgba[:, :, 3] = alpha_u8
    return rgba


def _save_rgba(arr: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(arr, mode="RGBA")
    board.atomic_save_png(im, path)
    return path


def _sanitize_paths(obj: Any, path_map: dict[str, str]) -> Any:
    """Replace absolute temporary/local filesystem paths with stable POSIX relative paths."""
    if isinstance(obj, dict):
        return {k: _sanitize_paths(v, path_map) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_paths(v, path_map) for v in obj]
    if isinstance(obj, str):
        return path_map.get(obj, obj)
    return obj


def _assert_no_local_paths(serialized_json: str) -> None:
    forbidden = (":\\", "/Users/", "/home/", "\\Users\\")
    for token in forbidden:
        if token in serialized_json:
            raise AssertionError(f"Sanitized JSON still contains local path token {token!r}")


def generate_demo_pipeline(
    *,
    docs_assets_dir: Path,
    sample_json_path: Path,
    work_dir: Path | None = None,
    size: int = 320,
) -> dict[str, Any]:
    """Synthesize demo renders, run pixel_gate verification, and write boards + JSON."""
    tmp_ctx = tempfile.TemporaryDirectory(prefix="u3d_demo_") if work_dir is None else None
    try:
        active_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir)
        active_dir.mkdir(parents=True, exist_ok=True)

        paths = {
            "baseline": _save_rgba(render_demo_variant("baseline", size=size), active_dir / "baseline_clean_alpha.png"),
            "defect": _save_rgba(render_demo_variant("defect", size=size), active_dir / "defect_dark_alpha_halo.png"),
            "control": _save_rgba(render_demo_variant("control", size=size), active_dir / "control_dark_hair_ok.png"),
        }

        jobs = [
            {
                "id": "baseline_clean_alpha",
                "candidate": str(paths["baseline"]),
                "baseline": str(paths["baseline"]),
            },
            {
                "id": "defect_dark_alpha_halo",
                "candidate": str(paths["defect"]),
                "baseline": str(paths["baseline"]),
            },
            {
                "id": "control_dark_hair_ok",
                "candidate": str(paths["control"]),
                "baseline": str(paths["baseline"]),
            },
        ]
        batch_verdict = pixel_gate.evaluate_batch(jobs)
        defect_verdict = pixel_gate.evaluate_frame(paths["defect"], baseline_path=paths["baseline"])

        by_id = {entry["id"]: entry for entry in batch_verdict["results"]}
        base_res = by_id["baseline_clean_alpha"]
        defect_res = by_id["defect_dark_alpha_halo"]
        ctrl_res = by_id["control_dark_hair_ok"]

        # Empirical pixel_gate assertions
        assert base_res["pass"] is True, f"Baseline failed unexpectedly: {base_res}"
        assert base_res["checks"]["alpha_halo"]["halo_ratio"] == 0.0, (
            f"Expected baseline halo_ratio == 0.0, got {base_res['checks']['alpha_halo']}"
        )
        assert defect_res["pass"] is False, f"Defect passed unexpectedly: {defect_res}"
        assert defect_res["checks"]["alpha_halo"]["passed"] is False, (
            f"Expected defect alpha_halo.passed == False, got {defect_res['checks']['alpha_halo']}"
        )
        assert any("alpha_dark_halo" in r for r in defect_res["fail_reasons"]), (
            f"Expected 'alpha_dark_halo' in fail_reasons, got {defect_res['fail_reasons']}"
        )
        assert ctrl_res["pass"] is True, f"Control dark hair failed unexpectedly: {ctrl_res}"
        assert ctrl_res["checks"]["alpha_halo"]["passed"] is True, (
            f"Expected control alpha_halo.passed == True, got {ctrl_res['checks']['alpha_halo']}"
        )

        # Build sanitized JSON report with stable relative POSIX paths only
        path_map: dict[str, str] = {}
        for key, local_p in paths.items():
            rel = DEMO_REL_PATHS[key]
            path_map[str(local_p)] = rel
            path_map[str(local_p.resolve())] = rel

        report = {
            "schema": "unity-3d-agent-harness.pixel_gate.demo/v1",
            "description": (
                "Deterministic zero-LLM pixel pre-gate sample output generated by "
                "examples/generate_demo_assets.py across Baseline, Alpha-Halo Defect, "
                "and Dark-Hair Control renders."
            ),
            "batch_verdict": _sanitize_paths(batch_verdict, path_map),
            "defect_frame_verdict": _sanitize_paths(defect_verdict, path_map),
        }
        serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        _assert_no_local_paths(serialized)
        sample_json_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_json = sample_json_path.parent / f".{sample_json_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            tmp_json.write_bytes(serialized.encode("utf-8"))
            os.replace(tmp_json, sample_json_path)
        finally:
            if tmp_json.exists():
                tmp_json.unlink()

        # 1. Three-panel comparison board on checkerboard background
        docs_assets_dir.mkdir(parents=True, exist_ok=True)
        comparison_out = docs_assets_dir / "demo_comparison_board.png"
        comp_meta = board.build_grid(
            [paths["baseline"], paths["defect"], paths["control"]],
            comparison_out,
            labels=COMPARISON_LABELS,
            cols=3,
            bg="checker",
        )

        # 2. 4x zoomed edge ROI comparison (upper-right bright contour of head/crown)
        s = size / 320.0
        roi_box = (
            int(round(182 * s)),
            int(round(52 * s)),
            int(round(68 * s)),
            int(round(68 * s)),
        )
        base_crop_path = active_dir / "crop_baseline_4x.png"
        defect_crop_path = active_dir / "crop_defect_4x.png"
        board.crop_roi(paths["baseline"], base_crop_path, roi_box, scale=4)
        board.crop_roi(paths["defect"], defect_crop_path, roi_box, scale=4)

        edge_crop_out = docs_assets_dir / "demo_edge_crop_4x.png"
        crop_meta = board.build_grid(
            [base_crop_path, defect_crop_path],
            edge_crop_out,
            labels=EDGE_CROP_LABELS,
            cols=2,
            bg="checker",
        )

        return {
            "ok": True,
            "report": report,
            "comparison_board": comp_meta,
            "edge_crop_4x": crop_meta,
            "sample_json": str(sample_json_path),
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Synthesize procedural demo renders, verify with pixel_gate, and export visual boards."
    )
    parser.add_argument(
        "--docs-assets-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "assets",
        help="Output directory for demo PNG boards (default: docs/assets)",
    )
    parser.add_argument(
        "--sample-json",
        type=Path,
        default=REPO_ROOT / "examples" / "sample_gate_failure.json",
        help="Output path for sanitized pixel_gate JSON report",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Optional directory to keep intermediate 320x320 single-frame PNGs (defaults to temp dir)",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=320,
        help="Square render resolution in pixels (default: 320)",
    )
    args = parser.parse_args(argv)
    summary = generate_demo_pipeline(
        docs_assets_dir=args.docs_assets_dir,
        sample_json_path=args.sample_json,
        work_dir=args.work_dir,
        size=args.size,
    )
    print(
        json.dumps(
            {
                "ok": summary["ok"],
                "comparison_board": summary["comparison_board"],
                "edge_crop_4x": summary["edge_crop_4x"],
                "sample_json": summary["sample_json"],
                "batch_summary": {
                    "pass": summary["report"]["batch_verdict"]["pass"],
                    "checked": summary["report"]["batch_verdict"]["checked"],
                    "passed_count": summary["report"]["batch_verdict"]["passed_count"],
                    "failed_count": summary["report"]["batch_verdict"]["failed_count"],
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
