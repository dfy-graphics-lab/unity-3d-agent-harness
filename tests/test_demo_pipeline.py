"""End-to-end tests for the procedural demo asset generator and committed artifacts."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_SCRIPT = REPO_ROOT / "examples" / "generate_demo_assets.py"
SAMPLE_JSON = REPO_ROOT / "examples" / "sample_gate_failure.json"
DOCS_ASSETS = REPO_ROOT / "docs" / "assets"

_ABS_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|/Users/|/home/|/tmp/|\\Users\\)")


def _load_demo_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("generate_demo_assets", DEMO_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _assert_sanitized_json_text(raw_text: str) -> None:
    match = _ABS_PATH_RE.search(raw_text)
    assert match is None, f"Unexpected local/absolute path token found in JSON: {match.group(0)!r}"


def test_demo_pipeline_end_to_end_in_tmp_path(tmp_path: Path) -> None:
    demo = _load_demo_module()
    assets_dir = tmp_path / "assets"
    sample_out = tmp_path / "sample_gate_failure.json"

    summary = demo.generate_demo_pipeline(
        docs_assets_dir=assets_dir,
        sample_json_path=sample_out,
    )
    assert summary["ok"] is True

    batch = summary["report"]["batch_verdict"]
    assert batch["ok"] is True
    assert batch["pass"] is False
    assert batch["llm_tokens_used"] == 0
    assert batch["checked"] == 3
    assert batch["passed_count"] == 2
    assert batch["failed_count"] == 1

    by_id = {entry["id"]: entry for entry in batch["results"]}
    assert by_id["baseline_clean_alpha"]["pass"] is True
    assert by_id["baseline_clean_alpha"]["checks"]["alpha_halo"]["halo_ratio"] == 0.0

    assert by_id["defect_dark_alpha_halo"]["pass"] is False
    assert by_id["defect_dark_alpha_halo"]["checks"]["alpha_halo"]["passed"] is False
    assert any("alpha_dark_halo" in r for r in by_id["defect_dark_alpha_halo"]["fail_reasons"])

    assert by_id["control_dark_hair_ok"]["pass"] is True
    assert by_id["control_dark_hair_ok"]["checks"]["alpha_halo"]["passed"] is True
    assert by_id["control_dark_hair_ok"]["checks"]["alpha_halo"]["halo_ratio"] == 0.0

    comp_png = assets_dir / "demo_comparison_board.png"
    crop_png = assets_dir / "demo_edge_crop_4x.png"
    assert sorted(p.name for p in assets_dir.iterdir()) == [
        "demo_comparison_board.png",
        "demo_edge_crop_4x.png",
    ]
    for png, min_w, min_h in ((comp_png, 960, 320), (crop_png, 500, 280)):
        assert png.is_file() and png.stat().st_size > 0
        with Image.open(png) as im:
            assert im.width >= min_w and im.height >= min_h
            assert im.mode == "RGBA"

    raw_json = sample_out.read_text(encoding="utf-8")
    _assert_sanitized_json_text(raw_json)
    assert str(tmp_path) not in raw_json
    parsed = json.loads(raw_json)
    assert parsed["batch_verdict"]["failed_count"] == 1
    assert parsed["defect_frame_verdict"]["pass"] is False


def test_committed_sample_gate_failure_json_and_boards() -> None:
    assert SAMPLE_JSON.is_file(), f"Missing committed sample JSON: {SAMPLE_JSON}"
    raw_text = SAMPLE_JSON.read_text(encoding="utf-8")
    _assert_sanitized_json_text(raw_text)

    data = json.loads(raw_text)
    batch = data["batch_verdict"]
    assert batch["checked"] == 3
    assert batch["passed_count"] == 2
    assert batch["failed_count"] == 1
    assert batch["pass"] is False

    by_id = {entry["id"]: entry for entry in batch["results"]}
    assert by_id["baseline_clean_alpha"]["pass"] is True
    assert by_id["baseline_clean_alpha"]["candidate"] == "examples/renders/baseline_clean_alpha.png"
    assert by_id["defect_dark_alpha_halo"]["pass"] is False
    assert by_id["defect_dark_alpha_halo"]["candidate"] == "examples/renders/defect_dark_alpha_halo.png"
    assert any("alpha_dark_halo" in r for r in by_id["defect_dark_alpha_halo"]["fail_reasons"])
    assert by_id["control_dark_hair_ok"]["pass"] is True
    assert by_id["control_dark_hair_ok"]["candidate"] == "examples/renders/control_dark_hair_ok.png"

    defect_frame = data["defect_frame_verdict"]
    assert defect_frame["pass"] is False
    assert defect_frame["candidate"] == "examples/renders/defect_dark_alpha_halo.png"
    assert defect_frame["metrics"]["candidate"]["path"] == "examples/renders/defect_dark_alpha_halo.png"
    assert defect_frame["metrics"]["baseline"]["path"] == "examples/renders/baseline_clean_alpha.png"

    for name, min_w, min_h in (
        ("demo_comparison_board.png", 960, 320),
        ("demo_edge_crop_4x.png", 500, 280),
    ):
        png = DOCS_ASSETS / name
        assert png.is_file() and png.stat().st_size > 0
        with Image.open(png) as im:
            assert im.width >= min_w and im.height >= min_h
