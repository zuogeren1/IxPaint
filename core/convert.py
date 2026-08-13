"""图片 → 调色板颜色映射。

输入图片须 ≤ 24×24（更大图片请用 scale_to_grid / load_and_map_scaled 缩放，
GUI 已内置；CLI 仍要求预缩放）。
小于 24×24 的图片居中放置于 24×24 白色画布上，不缩放。
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from core.palette import Palette

GRID_SIZE = 24


def scale_to_grid(
    img: Image.Image,
    size: int = GRID_SIZE,
    fit: str = "contain",
    resample: int = Image.NEAREST,
) -> Image.Image:
    """把任意尺寸图片缩放为 size×size 的 RGB 图像。

    fit="contain": 保持宽高比缩放（短边填满 size）后居中贴白色底；
    fit="stretch": 直接拉伸填满整个 size×size。
    resample: Image.NEAREST（像素画硬边）或 Image.LANCZOS（照片平滑）。
    """
    img = img.convert("RGB")
    if fit == "stretch":
        return img.resize((size, size), resample)
    w, h = img.size
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    img = img.resize((nw, nh), resample)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(img, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def _palette_image(palette: Palette) -> Image.Image:
    """调色板 → P 模式调色板图（供 PIL quantize 用，索引 0..N-1 对应 40 色）。"""
    n = len(palette.colors)
    pal = Image.new("P", (n, 1))
    flat = [v for rgb in palette.colors for v in rgb]
    pal.putpalette(flat + [0] * (768 - len(flat)))  # 256*3 = 768
    return pal


def _quantize_to_palette(grid_img: Image.Image, palette: Palette, size: int) -> np.ndarray:
    """Floyd-Steinberg 抖动量化到调色板，返回 (size,size) 索引矩阵。

    抖动用误差扩散产生中间色层次（像素画观感更细腻，模拟更多颜色）。
    """
    q = grid_img.quantize(palette=_palette_image(palette),
                          dither=Image.FLOYDSTEINBERG)
    return np.asarray(q, dtype=np.int32).reshape(size, size)


def map_scaled_image(
    img: Image.Image,
    palette: Palette,
    size: int = GRID_SIZE,
    fit: str = "contain",
    resample: int = Image.NEAREST,
    dither: bool = False,
) -> np.ndarray:
    """缩放后的 RGB 图 → 调色板映射，返回 (size,size) 颜色索引矩阵。

    dither=True 用 Floyd-Steinberg 抖动量化（产生中间色层次）；
    dither=False 用最近色映射（KD-Tree）。
    """
    grid_img = scale_to_grid(img, size, fit, resample)
    if dither:
        return _quantize_to_palette(grid_img, palette, size)
    grid = np.asarray(grid_img, dtype=np.uint8)
    return palette.grid_indices(grid)


def load_and_map_scaled(
    img_path: str,
    palette: Palette,
    size: int = GRID_SIZE,
    fit: str = "contain",
    resample: int = Image.NEAREST,
    dither: bool = False,
) -> np.ndarray:
    """任意尺寸图片 → 缩放 → 调色板映射，返回 (size,size) 颜色索引矩阵。

    供 GUI 预览使用（CLI 的 load_and_map 仍要求 ≤ 24×24 预缩放）。
    """
    img = Image.open(img_path).convert("RGB")
    return map_scaled_image(img, palette, size, fit, resample, dither)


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
