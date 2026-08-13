"""文字 → 24×24 像素图（fusion-pixel-font 点阵字体）。

字体文件（TTF）请从以下地址手动下载，放到项目根目录：
  https://github.com/TakWolf/fusion-pixel-font/releases/latest
  需要：fusion-pixel-12px-monospaced-zh_hans.ttf
        fusion-pixel-10px-monospaced-zh_hans.ttf
        fusion-pixel-8px-monospaced-zh_hans.ttf

若字体缺失，回退 Pillow 默认字体（效果差）。
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.palette import Palette

GRID_SIZE = 24
_FONT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = os.path.join(_FONT_DIR, f"font_{size}px.ttf")
    if os.path.exists(path) and os.path.getsize(path) > 100:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    # 回退 PIL 默认字体（位图字体，效果尚可）
    return ImageFont.load_default()


def text_to_image(text: str, palette: Palette) -> np.ndarray:
    """文字转为 24×24 颜色索引矩阵。

    字号按字数自动选择：≤2 字用 12px，3-4 字用 10px，>4 字用 8px。
    单字居中，多字自动折行（每行字数 = 24 // 字号）。
    """
    length = len(text)
    if length <= 2:
        font_size = 12
    elif length <= 4:
        font_size = 10
    else:
        font_size = 8

    font = _load_font(font_size)
    if isinstance(font, ImageFont.ImageFont) and not any(
        os.path.exists(os.path.join(_FONT_DIR, f"font_{s}px.ttf"))
        for s in (12, 10, 8)
    ):
        print("  [提示] 未找到像素字体，使用默认字体（效果较差）")
        print("  下载 fusion-pixel-font TTF 到项目根目录可获更好效果:")
        print("  https://github.com/TakWolf/fusion-pixel-font/releases/latest")
    chars_per_row = 24 // font_size

    # 计算布局
    rows: list[str] = []
    i = 0
    while i < length:
        rows.append(text[i : i + chars_per_row])
        i += chars_per_row

    # 渲染到 24×24 白色画布
    img = Image.new("RGB", (GRID_SIZE, GRID_SIZE), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    total_h = len(rows) * font_size
    start_y = (GRID_SIZE - total_h) // 2

    for ri, row_text in enumerate(rows):
        row_w = len(row_text) * font_size
        start_x = (GRID_SIZE - row_w) // 2
        for ci, ch in enumerate(row_text):
            x = start_x + ci * font_size
            y = start_y + ri * font_size
            # 逐字绘制（点阵字体每个字符严格占 font_size×font_size）
            draw.text((x, y - 1), ch, fill=(0, 0, 0), font=font)

    grid = np.asarray(img, dtype=np.uint8)
    return palette.grid_indices(grid)
