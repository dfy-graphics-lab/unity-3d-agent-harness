"""Unit tests for unity_3d_agent_harness.board."""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from unity_3d_agent_harness import board


def test_build_grid_and_crop_roi(tmp_path: Path) -> None:
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    Image.new("RGBA", (64, 64), (200, 120, 120, 255)).save(a)
    Image.new("RGBA", (64, 64), (100, 180, 240, 255)).save(b)

    out_grid = tmp_path / "grid.png"
    res = board.build_grid([a, b], out_grid, labels=["Base", "Cand"], cols=2, bg="checker")
    assert res["ok"] is True
    assert out_grid.is_file()
    with Image.open(out_grid) as im:
        assert im.width > 128 and im.height > 64

    out_crop = tmp_path / "crop.png"
    crop_res = board.crop_roi(a, out_crop, (10, 10, 20, 20), scale=2)
    assert crop_res["ok"] is True
    assert crop_res["width"] == 40 and crop_res["height"] == 40
