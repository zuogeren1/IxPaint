"""图片 → 调色板颜色映射。

输入图片须 ≤ 24×24（更大图片请先用其他工具缩放）。
小于 24×24 的图片居中放置于 24×24 白色画布上，不缩放。
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from core.palette import Palette

GRID_SIZE = 24


def load_and_map(img_path: str, palette: Palette) -> np.ndarray:
    """读取图片（≤ 24×24）并映射到调色板，返回 (24,24) 颜色索引矩阵。

    小于 24×24 的图片居中放置，周围填充白色（画布默认色）。
    """
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    if w > GRID_SIZE or h > GRID_SIZE:
        raise ValueError(
            f"图片尺寸须 ≤ {GRID_SIZE}x{GRID_SIZE}（当前 {w}x{h}），请先用其他工具缩放"
        )
    if (w, h) == (GRID_SIZE, GRID_SIZE):
        grid = np.asarray(img, dtype=np.uint8)
    else:
        # 居中放置于 24×24 白色画布
        canvas = Image.new("RGB", (GRID_SIZE, GRID_SIZE), (255, 255, 255))
        ox, oy = (GRID_SIZE - w) // 2, (GRID_SIZE - h) // 2
        canvas.paste(img, (ox, oy))
        grid = np.asarray(canvas, dtype=np.uint8)
    return palette.grid_indices(grid)
