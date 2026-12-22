#!/usr/bin/env python3
"""Lossless multi-angle PNG comparison board and 1:1 ROI crop builder."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import uuid
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont


def atomic_save_png(im: Image.Image, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        im.save(tmp, format="PNG", compress_level=6)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _make_bg(width: int, height: int, mode: str) -> Image.Image:
    if mode == "light":
        return Image.new("RGBA", (width, height), (238, 241, 246, 255))
    if mode == "checker":
        tile = 16
        img = Image.new("RGBA", (width, height), (195, 195, 195, 255))
        draw = ImageDraw.Draw(img)
        for y in range(0, height, tile):
            for x in range(0, width, tile):
                if ((x // tile) + (y // tile)) % 2 == 0:
                    draw.rectangle([x, y, x + tile - 1, y + tile - 1], fill=(230, 230, 230, 255))
        return img
    return Image.new("RGBA", (width, height), (22, 26, 34, 255))


def build_grid(
    inputs: Sequence[Path | str],
    out_path: Path | str,
    *,
    labels: Sequence[str] | None = None,
    cols: int = 3,
    pad: int = 12,
    caption_h: int = 28,
    bg: str = "dark",
) -> dict:
    if not inputs:
        raise ValueError("build_grid requires at least one input image")
    imgs = [Image.open(Path(p)).convert("RGBA") for p in inputs]
    try:
        cell_w = max(im.width for im in imgs)
        cell_h = max(im.height for im in imgs)
        cols = max(1, min(cols, len(imgs)))
        rows = math.ceil(len(imgs) / cols)
        total_w = pad + cols * (cell_w + pad)
        total_h = pad + rows * (cell_h + caption_h + pad)
        canvas = _make_bg(total_w, total_h, bg)
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()
        text_color = (20, 24, 30, 255) if bg in ("light", "checker") else (232, 237, 245, 255)

        for idx, im in enumerate(imgs):
            r, c = divmod(idx, cols)
            x = pad + c * (cell_w + pad)
            y = pad + r * (cell_h + caption_h + pad)
            label = labels[idx] if labels and idx < len(labels) else Path(inputs[idx]).stem
            draw.text((x + 4, y + 6), label, fill=text_color, font=font)
            offset_x = x + (cell_w - im.width) // 2
            offset_y = y + caption_h + (cell_h - im.height) // 2
            canvas.alpha_composite(im, (offset_x, offset_y))

        dest = Path(out_path).resolve()
        atomic_save_png(canvas, dest)
        return {"ok": True, "out": str(dest), "count": len(imgs), "width": total_w, "height": total_h}
    finally:
        for im in imgs:
            im.close()


def crop_roi(
    input_path: Path | str,
    out_path: Path | str,
    box: tuple[int, int, int, int],
    *,
    scale: int = 1,
) -> dict:
    x, y, w, h = box
    if w <= 0 or h <= 0 or scale < 1:
        raise ValueError("ROI width/height must be positive and scale >= 1")
    with Image.open(Path(input_path)).convert("RGBA") as im:
        x0 = max(0, min(im.width - 1, x))
        y0 = max(0, min(im.height - 1, y))
        x1 = max(x0 + 1, min(im.width, x + w))
        y1 = max(y0 + 1, min(im.height, y + h))
        cropped = im.crop((x0, y0, x1, y1))
        if scale > 1:
            cropped = cropped.resize((cropped.width * scale, cropped.height * scale), Image.Resampling.NEAREST)
        dest = Path(out_path).resolve()
        atomic_save_png(cropped, dest)
        return {"ok": True, "out": str(dest), "width": cropped.width, "height": cropped.height}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lossless 3D render comparison board builder")
    sub = parser.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("grid")
    g.add_argument("--inputs", required=True, help="Comma-separated PNG paths")
    g.add_argument("--labels", help="Comma-separated labels")
    g.add_argument("--out", required=True)
    g.add_argument("--cols", type=int, default=3)
    g.add_argument("--bg", choices=("dark", "light", "checker"), default="dark")

    c = sub.add_parser("crop")
    c.add_argument("--input", required=True)
    c.add_argument("--box", required=True, help="x,y,w,h in pixels")
    c.add_argument("--scale", type=int, default=1)
    c.add_argument("--out", required=True)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "grid":
            ins = [p.strip() for p in args.inputs.split(",") if p.strip()]
            lbls = [s.strip() for s in args.labels.split(",")] if args.labels else None
            res = build_grid(ins, args.out, labels=lbls, cols=args.cols, bg=args.bg)
        else:
            vals = tuple(int(v.strip()) for v in args.box.split(","))
            if len(vals) != 4:
                raise ValueError("--box expects x,y,w,h")
            res = crop_roi(args.input, args.out, vals, scale=args.scale)
        print(json.dumps(res, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
