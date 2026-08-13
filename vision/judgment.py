"""共享判定逻辑：颜色近似、格子采样、调色板色块定位。

driver.py（运行判定）与 debug.py（调试对照）必须使用同一套判定实现，
避免各自维护一份导致阈值漂移。本模块是唯一来源。
"""
from __future__ import annotations

from vision.locate import _sample_color


def color_close(a: tuple[int, int, int], b: tuple[int, int, int], tol: int = 18) -> bool:
    """颜色近似判断（欧氏距离 ≤ tol）。"""
    return sum((x - y) ** 2 for x, y in zip(a, b)) <= tol * tol


def _cell_sample_points(
    canvas, offx: int, offy: int, r: int, c: int,
) -> list[tuple[int, int]]:
    """格子 5 点采样坐标：中心 + 四角插值。"""
    x0 = canvas.left + (canvas.right - canvas.left) * c / canvas.cols - offx
    y0 = canvas.top + (canvas.bottom - canvas.top) * r / canvas.rows - offy
    x1 = canvas.left + (canvas.right - canvas.left) * (c + 1) / canvas.cols - offx
    y1 = canvas.top + (canvas.bottom - canvas.top) * (r + 1) / canvas.rows - offy
    return [
        (int((x0 + x1) / 2), int((y0 + y1) / 2)),
        (int(x0 * 0.75 + x1 * 0.25), int(y0 * 0.75 + y1 * 0.25)),
        (int(x0 * 0.25 + x1 * 0.75), int(y0 * 0.75 + y1 * 0.25)),
        (int(x0 * 0.75 + x1 * 0.25), int(y0 * 0.25 + y1 * 0.75)),
        (int(x0 * 0.25 + x1 * 0.75), int(y0 * 0.25 + y1 * 0.75)),
    ]


def sample_cell_points(shot, canvas, offx: int, offy: int, r: int, c: int) -> list[tuple[int, int, int]]:
    """采样格子颜色：中心 + 四角 5 点，返回全部 RGB 列表。"""
    return [
        (int(bgr[2]), int(bgr[1]), int(bgr[0]))
        for px, py in _cell_sample_points(canvas, offx, offy, r, c)
        for bgr in [_sample_color(shot, px, py, radius=2)]
    ]


def sample_cell_best(
    shot, canvas, offx: int, offy: int, r: int, c: int, target: tuple[int, int, int],
) -> tuple[list[tuple[int, int, int]], tuple[int, int] | None]:
    """5 点采样并返回 (pts, 距 target 最近的采样点坐标)（调试标注用）。"""
    points = _cell_sample_points(canvas, offx, offy, r, c)
    pts = [
        (int(bgr[2]), int(bgr[1]), int(bgr[0]))
        for px, py in points
        for bgr in [_sample_color(shot, px, py, radius=2)]
    ]
    if not pts:
        return [], None
    best = min(range(len(pts)), key=lambda i: sum((a - b) ** 2 for a, b in zip(pts[i], target)))
    return pts, points[best]


def find_swatch_rect(
    pal, target_rgb: tuple[int, int, int], offx: int = 0, offy: int = 0, tol: int = 18,
) -> tuple[int, int, int, int] | None:
    """在调色板网格中找目标色色块，返回其屏幕矩形 (left, top, right, bottom)。

    未找到返回 None（调用方据此清除红框/提示滚动）。
    """
    for row, row_cells in enumerate(pal.grid):
        for (px, py), bgr in zip(row_cells, pal.colors[row]):
            if bgr is not None and color_close((bgr[2], bgr[1], bgr[0]), target_rgb, tol):
                sw, sh = pal.swatch_w, pal.swatch_h
                return (px + offx - sw // 2, py + offy - sh // 2,
                        px + offx + sw // 2, py + offy + sh // 2)
    return None
