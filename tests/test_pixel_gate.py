"""Unit and CLI tests for unity_3d_agent_harness.pixel_gate."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from unity_3d_agent_harness import pixel_gate


def _save_rgba(path: Path, arr: np.ndarray) -> Path:
    Image.fromarray(arr.astype(np.uint8), mode="RGBA").save(path, format="PNG")
    return path


def _clean_character(w: int = 128, h: int = 128, body_rgb: tuple[int, int, int] = (225, 200, 185)) -> np.ndarray:
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    y0, y1 = max(2, int(round(h * 20 / 128))), min(h - 2, int(round(h * 108 / 128)))
    x0, x1 = max(2, int(round(w * 32 / 128))), min(w - 2, int(round(w * 96 / 128)))
    arr[y0:y1, x0:x1] = (*body_rgb, 255)
    arr[y0 - 1, x0:x1] = (*body_rgb, 140)
    arr[y1, x0:x1] = (*body_rgb, 140)
    arr[y0:y1, x0 - 1] = (*body_rgb, 140)
    arr[y0:y1, x1] = (*body_rgb, 140)
    ay0, ay1 = int(round(h * 36 / 128)), int(round(h * 60 / 128))
    ax0, ax1 = int(round(w * 44 / 128)), int(round(w * 84 / 128))
    arr[ay0:ay1, ax0:ax1] = (85, 180, 235, 255)
    return arr


def test_clean_render_passes_with_baseline(tmp_path: Path) -> None:
    base = _save_rgba(tmp_path / "base.png", _clean_character())
    cand = _save_rgba(tmp_path / "cand.png", _clean_character())

    res = pixel_gate.evaluate_frame(cand, baseline_path=base)
    assert res["ok"] is True
    assert res["pass"] is True
    assert res["llm_tokens_used"] == 0
    assert res["fail_reasons"] == []
    assert res["checks"]["alpha_halo"]["halo_ratio"] == 0.0


def test_blank_and_flat_uniform_renders_fail(tmp_path: Path) -> None:
    transparent = _save_rgba(tmp_path / "transparent.png", np.zeros((64, 64, 4), dtype=np.uint8))
    flat = _save_rgba(tmp_path / "flat.png", np.full((64, 64, 4), (210, 210, 210, 255), dtype=np.uint8))

    r1 = pixel_gate.evaluate_frame(transparent)
    r2 = pixel_gate.evaluate_frame(flat)
    assert r1["pass"] is False and any("blank_render" in s for s in r1["fail_reasons"])
    assert r2["pass"] is False and any("blank_flat_uniform" in s for s in r2["fail_reasons"])


def test_resolution_mismatch_fails(tmp_path: Path) -> None:
    base = _save_rgba(tmp_path / "base.png", _clean_character(128, 128))
    cand = _save_rgba(tmp_path / "cand.png", _clean_character(96, 96))

    res = pixel_gate.evaluate_frame(cand, baseline_path=base)
    assert res["pass"] is False
    assert res["checks"]["resolution_match"]["passed"] is False


def test_dark_alpha_halo_blocked_while_dark_hair_passes(tmp_path: Path) -> None:
    # Bright subject with a dark semi-transparent fringe should fail.
    halo_arr = _clean_character(128, 128, body_rgb=(235, 210, 195))
    halo_arr[19, 32:96] = (4, 4, 4, 140)
    halo_arr[108, 32:96] = (4, 4, 4, 140)
    halo_arr[20:108, 31] = (4, 4, 4, 140)
    halo_arr[20:108, 96] = (4, 4, 4, 140)
    halo_path = _save_rgba(tmp_path / "halo.png", halo_arr)
    res_halo = pixel_gate.evaluate_frame(halo_path)
    assert res_halo["pass"] is False
    assert res_halo["checks"]["alpha_halo"]["passed"] is False

    # Genuine dark garment/hair with matching dark semi-transparent edge should pass.
    dark_arr = _clean_character(128, 128, body_rgb=(22, 24, 30))
    dark_path = _save_rgba(tmp_path / "dark_hair.png", dark_arr)
    res_dark = pixel_gate.evaluate_frame(dark_path)
    assert res_dark["pass"] is True
    assert res_dark["checks"]["alpha_halo"]["passed"] is True


def test_batch_cli_stdin_exit_codes(tmp_path: Path) -> None:
    cand = _save_rgba(tmp_path / "ok.png", _clean_character())
    payload = json.dumps({"jobs": [{"id": "front", "candidate": str(cand)}]})
    proc = subprocess.run(
        [sys.executable, "-m", "unity_3d_agent_harness.pixel_gate", "--batch-stdin"],
        input=payload,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    body = json.loads(proc.stdout)
    assert body["pass"] is True
    assert body["checked"] == 1
