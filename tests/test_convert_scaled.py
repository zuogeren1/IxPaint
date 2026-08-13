"""GUI 预览核心：scale_to_grid / load_and_map_scaled 单测。

运行: python tests/test_convert_scaled.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.convert import GRID_SIZE, load_and_map_scaled, scale_to_grid
from core.palette import Palette

PAL = Palette.from_hex_list([
    "#212121", "#adadad", "#e1ded6", "#ffffff",
    "#d32f36", "#9c0a00", "#d60c4a", "#e6968d",
    "#fe9875", "#f7d0c0", "#fcefea", "#fbf6e8",
    "#dcd2c8", "#e2ceab", "#d56322", "#d48c42",
    "#f29900", "#f9c933", "#fce499", "#b3b47a",
    "#c1d972", "#6c6e00", "#b19155", "#a98f74",
    "#aa9228", "#3f2b12", "#74491f", "#534658",
    "#2a2446", "#394599", "#5a459d", "#baa3d7",
    "#b6bcdf", "#a9acbe", "#63abb9", "#b4d2dc",
    "#91d8e6", "#47aea0", "#b6d3c8", "#273864",
])

FAILS = []


def check(name, cond, extra=""):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name} {extra}")
    if not cond:
        FAILS.append(name)


def temp_png(rgb: np.ndarray) -> str:
    fd, path = tempfile.mkstemp(suffix=".png")
    import os

    os.close(fd)
    Image.fromarray(np.ascontiguousarray(rgb)).save(path)
    return path


def test_scale_contain_aspect():
    print("== scale_to_grid contain 保比例 ==")
    img = Image.new("RGB", (48, 24), (255, 0, 0))  # 2:1 横图
    out = scale_to_grid(img, 24, fit="contain", resample=Image.NEAREST)
    a = np.asarray(out)
    check("输出尺寸 24x24", a.shape == (24, 24, 3), str(a.shape))
    # 2:1 → 24x12 红色横条居中，上下白底
    check("横条高 12", np.all(a[:6] == 255) and np.all(a[6:18] == (255, 0, 0)) and np.all(a[18:] == 255))
    # 竖图 1:2
    img = Image.new("RGB", (24, 48), (0, 0, 255))
    out = scale_to_grid(img, 24, fit="contain", resample=Image.NEAREST)
    a = np.asarray(out)
    check("竖条宽 12 居中", np.all(a[:, :6] == 255) and np.all(a[:, 6:18] == (0, 0, 255)) and np.all(a[:, 18:] == 255))


def test_scale_stretch():
    print("== scale_to_grid stretch 拉伸 ==")
    img = Image.new("RGB", (48, 24), (255, 255, 0))
    out = scale_to_grid(img, 24, fit="stretch", resample=Image.NEAREST)
    a = np.asarray(out)
    check("拉伸后全黄", a.shape == (24, 24, 3) and np.all(a == (255, 255, 0)))


def test_lanczos_size():
    print("== lanczos 采样尺寸 ==")
    img = Image.new("RGB", (37, 61), (10, 20, 30))
    out = scale_to_grid(img, 24, fit="stretch", resample=Image.LANCZOS)
    check("lanczos 输出 24x24", np.asarray(out).shape == (24, 24, 3))


def test_load_and_map_scaled():
    print("== load_and_map_scaled 全链路 ==")
    # 纯红 48x24 → contain → 红色区域应映射到调色板最接近的红色索引
    path = temp_png(np.full((24, 48, 3), (255, 0, 0), dtype=np.uint8))
    idx = load_and_map_scaled(path, PAL, 24, fit="contain", resample=Image.NEAREST)
    check("输出 (24,24) int", idx.shape == (24, 24) and idx.dtype.kind == "i")
    red_idx = PAL.nearest_index((255, 0, 0))
    center = idx[12, 12]
    check("中心格映射到最近红色", int(center) == red_idx, f"got {center}")
    check("使用色数有限", len(set(int(v) for v in idx.reshape(-1))) <= len(PAL))
    # 白色区域（contain 白底）应映射白色索引
    white_idx = PAL.nearest_index((255, 255, 255))
    check("顶部白底映射白色", int(idx[0, 0]) == white_idx, f"got {idx[0, 0]}")
    import os

    os.remove(path)


def test_stretch_deterministic():
    print("== 确定性 ==")
    path = temp_png((np.random.RandomState(0).rand(30, 40, 3) * 255).astype(np.uint8))
    a = load_and_map_scaled(path, PAL, 24, fit="stretch", resample=Image.NEAREST)
    b = load_and_map_scaled(path, PAL, 24, fit="stretch", resample=Image.NEAREST)
    check("两次结果一致", np.array_equal(a, b))
    import os

    os.remove(path)


if __name__ == "__main__":
    test_scale_contain_aspect()
    test_scale_stretch()
    test_lanczos_size()
    test_load_and_map_scaled()
    test_stretch_deterministic()
    print()
    if FAILS:
        print(f"失败 {len(FAILS)} 项: {FAILS}")
        sys.exit(1)
    print("全部通过")
