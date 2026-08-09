"""调试模式：运行时输出标注截图 + 每格采样数据，用于排查填格检测误判。

每帧保存：标注 JPEG(frame_*) + 原始帧 JPEG(raw_*) + 同名 JSON(每格三方采样对照)。
按时间间隔（默认 1s）或判定状态变化保存。

用法：python cli.py <图片> --debug [--debug-every 0.5]
"""
from __future__ import annotations

import json
import os
import time

import cv2
import numpy as np

from vision.locate import _sample_color, sample_cell_from_nav

# 与 vision/driver.py 判定参数保持一致的复刻（_color_close tol=18），仅供对照
_TOL = 18


def _color_close(a: tuple, b: tuple, tol: int = _TOL) -> bool:
    return sum((x - y) ** 2 for x, y in zip(a, b)) <= tol * tol


def _kind(rgb, tgt, default) -> str:
    """复刻 driver 的绿/黄/红判定（单点，同参数，仅供对照）。"""
    if rgb is None:
        return "yellow"
    if _color_close(rgb, tgt):
        return "green"
    if _color_close(rgb, default):
        return "yellow"
    return "red"


def _kind_pts(pts, tgt, default, tol=_TOL) -> str:
    """5 点任一票制判定（与 driver.canvas_kind 同步）：任一点接近目标色→green，
    任一点接近默认色→yellow，否则 red。浅色未画格子的暗像素（网格线/阴影）
    不再把格子误判为错误色。tol 为动态容差（画布涂色偏差 ~19）。"""
    if not pts:
        return "yellow"
    if any(_color_close(p, tgt, tol=tol) for p in pts):
        return "green"
    if any(_color_close(p, default) for p in pts):
        return "yellow"
    return "red"


_RING = {"green": (0, 180, 0), "yellow": (0, 255, 255), "red": (0, 0, 255)}


class DebugRecorder:
    """调试记录器：record() 保存一帧标注图 + 采样数据 JSON。

    canvas/nav_rect 必须与 driver 判定使用的是同一份（同帧、同来源），
    保证标注与采样位置 = driver 实际所见，而不是"正确位置"。
    """

    def __init__(self, out_dir: str, every_sec: float = 1.0, max_frames: int = 3000,
                 colors: list | None = None):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir = out_dir
        self.every_sec = every_sec
        self.max_frames = max_frames
        self.colors = colors or []          # 调色板颜色（grid_targets 的索引 → RGB）
        # 动态判定容差表（与 driver.palette.safe_tol 一致：min(24, 最近邻居*0.6)）
        self._tols = {}
        for i, c in enumerate(self.colors):
            d = min((sum((x - y) ** 2 for x, y in zip(c, o)) ** 0.5
                     for j, o in enumerate(self.colors) if j != i),
                    default=float("inf"))
            self._tols[i] = min(24.0, d * 0.6)
        self._last_time = 0.0
        self._last_snapshot = None
        self._n = 0
        print(f"[debug] 调试输出: {out_dir} (每 {every_sec}s 或判定变化时保存一帧)")

    # ---------------- 采样（与 driver._sample_cell_best 同公式，额外返回最佳采样点坐标） ----------------

    def _sample_canvas_cell(self, shot, canvas, offx, offy, r, c, tgt):
        """复刻 driver._sample_cell_points 的 5 点采样。

        返回 (5 点 RGB 列表, 最佳采样点坐标)。判定用列表（任一票制，与
        driver.canvas_kind 同步），标注用最佳点位置与最近目标色的点。
        """
        x0 = canvas.left + (canvas.right - canvas.left) * c / canvas.cols - offx
        y0 = canvas.top + (canvas.bottom - canvas.top) * r / canvas.rows - offy
        x1 = canvas.left + (canvas.right - canvas.left) * (c + 1) / canvas.cols - offx
        y1 = canvas.top + (canvas.bottom - canvas.top) * (r + 1) / canvas.rows - offy
        points = [
            (int((x0 + x1) / 2), int((y0 + y1) / 2)),
            (int(x0 * 0.75 + x1 * 0.25), int(y0 * 0.75 + y1 * 0.25)),
            (int(x0 * 0.25 + x1 * 0.75), int(y0 * 0.75 + y1 * 0.25)),
            (int(x0 * 0.75 + x1 * 0.25), int(y0 * 0.25 + y1 * 0.75)),
            (int(x0 * 0.25 + x1 * 0.75), int(y0 * 0.25 + y1 * 0.75)),
        ]
        pts = []
        best_d, best, best_pt = float("inf"), None, None
        for px, py in points:
            bgr = _sample_color(shot, px, py, radius=2)
            rgb = (int(bgr[2]), int(bgr[1]), int(bgr[0]))
            pts.append(rgb)
            d = sum((a - b) ** 2 for a, b in zip(rgb, tgt))
            if d < best_d:
                best_d, best, best_pt = d, rgb, (px, py)
        return pts, best_pt

    def _nav_point(self, nav_rect, r, c, size: int = 24) -> tuple[int, int]:
        """导航器采样点坐标（与 sample_cell_from_nav 同公式，标注用）。"""
        nl, nt, nr, nb = nav_rect
        cell_w = (nr - nl) / size
        cell_h = (nb - nt) / size
        cx = (c + 0.5) * cell_w
        cy = (r + 0.5) * cell_h
        off = 0.3  # 边缘格子偏移（与 locate.py 一致）
        if r == 0:
            cy += cell_h * off
        elif r == size - 1:
            cy -= cell_h * off
        if c == 0:
            cx += cell_w * off
        elif c == size - 1:
            cx -= cell_w * off
        return int(nl + cx), int(nt + cy)

    # ---------------- 节流 ----------------

    def _due(self, greens, stills, reds) -> bool:
        if self._n >= self.max_frames:
            return False
        snap = (frozenset(greens), frozenset(stills), frozenset(reds))
        changed = snap != self._last_snapshot
        due = (time.time() - self._last_time >= self.every_sec) or changed
        if due:
            self._last_time = time.time()
            self._last_snapshot = snap
        return due

    # ---------------- 主入口 ----------------

    def record(self, shot, canvas, nav_rect, grid_targets, target_rgb, default_rgb,
               greens, stills, reds, offx, offy, frame_no) -> None:
        """记录一帧。参数与 driver.wait_for_group_filled 循环内同基准。"""
        if not self._due(greens, stills, reds):
            return
        self._n += 1
        n = self._n
        if n > self.max_frames:
            return

        driver_kind = {}
        for r, c in greens:
            driver_kind[(r, c)] = "green"
        for r, c in stills:
            driver_kind[(r, c)] = "yellow"
        for r, c in reds:
            driver_kind[(r, c)] = "red"

        annot = shot.copy()
        if canvas is not None:
            x0 = int(canvas.left - offx); y0 = int(canvas.top - offy)
            x1 = int(canvas.right - offx); y1 = int(canvas.bottom - offy)
            cv2.rectangle(annot, (x0, y0), (x1, y1), (255, 255, 0), 2)  # 画布=青色
        if nav_rect is not None:
            cv2.rectangle(annot, (nav_rect[0], nav_rect[1]),
                          (nav_rect[2], nav_rect[3]), (255, 0, 255), 2)  # 导航器=品红

        cells = {}
        for (r, c), tgt_idx in grid_targets.items():
            tgt = self.colors[tgt_idx] if self.colors else target_rgb
            nav_rgb = canvas_rgb = None
            nav_pt = canvas_pt = None
            if nav_rect is not None:
                nav_rgb = sample_cell_from_nav(shot, nav_rect, r, c)
                nav_pt = self._nav_point(nav_rect, r, c)
            if canvas is not None:
                canvas_pts, canvas_pt = self._sample_canvas_cell(shot, canvas, offx, offy, r, c, tgt)
                canvas_rgb = min(canvas_pts, key=lambda p: sum((a - b) ** 2 for a, b in zip(p, tgt))) \
                    if canvas_pts else None
            nk = _kind(nav_rgb, tgt, default_rgb)
            ck = _kind_pts(canvas_pts if canvas_pts else [], tgt, default_rgb,
                           self._tols.get(tgt_idx, _TOL))
            dk = driver_kind.get((r, c), "yellow")
            cells[f"{r},{c}"] = {
                "nav_rgb": list(nav_rgb) if nav_rgb else None,
                "canvas_rgb": list(canvas_rgb) if canvas_rgb else None,
                "nav_kind": nk, "canvas_kind": ck, "driver_kind": dk,
            }
            # 标注：采样色点（方=导航器、圆=画布最佳点）+ 判定环
            # 黑描边保证任何背景可见（白色采样点在白色画布/缩略图上不可见）
            if nav_pt is not None and nav_rgb is not None:
                cv2.drawMarker(annot, nav_pt, (0, 0, 0), cv2.MARKER_SQUARE, 7, 1)  # 黑轮廓
                cv2.circle(annot, nav_pt, 3, (int(nav_rgb[2]), int(nav_rgb[1]), int(nav_rgb[0])), -1)
                cv2.circle(annot, nav_pt, 5, _RING[nk], 1)  # 导航器判定小环
            if canvas_pt is not None and canvas_rgb is not None:
                rgb_pt = (int(canvas_rgb[2]), int(canvas_rgb[1]), int(canvas_rgb[0]))
                cv2.circle(annot, canvas_pt, 8, rgb_pt, -1)
                cv2.circle(annot, canvas_pt, 8, (0, 0, 0), 1)  # 黑描边
            if canvas is not None:
                cc = canvas.cell_center(r, c)
                cx, cy = int(cc[0] - offx), int(cc[1] - offy)
                # 目标色小块（5×5，黑描边）：该格"应该是什么颜色"，一眼对比画布实际内容
                tgt_bgr = (tgt[2], tgt[1], tgt[0])
                cv2.rectangle(annot, (cx - 3, cy - 3), (cx + 3, cy + 3), tgt_bgr, -1)
                cv2.rectangle(annot, (cx - 3, cy - 3), (cx + 3, cy + 3), (0, 0, 0), 1)
                cv2.circle(annot, (cx, cy), 11, _RING[dk], 2)  # 判定环（driver 结果）
                if dk == "red":
                    # 错误格：画整个格子的红框，误判高发区要一眼可见
                    x0 = int(canvas.left - offx + (canvas.right - canvas.left) * c / canvas.cols)
                    y0 = int(canvas.top - offy + (canvas.bottom - canvas.top) * r / canvas.rows)
                    x1 = int(canvas.left - offx + (canvas.right - canvas.left) * (c + 1) / canvas.cols)
                    y1 = int(canvas.top - offy + (canvas.bottom - canvas.top) * (r + 1) / canvas.rows)
                    cv2.rectangle(annot, (x0, y0), (x1, y1), (0, 0, 255), 2)

        # 顶栏信息（cv2 不支持中文，用 ASCII）
        g = len(greens); y = len(stills); rds = len(reds)
        tgt_hex = f"#{target_rgb[0]:02x}{target_rgb[1]:02x}{target_rgb[2]:02x}"
        txt = f"frame {frame_no} | tgt {tgt_hex} | G{g} Y{y} R{rds} | off {offx},{offy}"
        txt2 = "sq=nav | dot=canvas | small block=target rgb | ring=driver | red box=error"
        for (line, yy) in ((txt, 24), (txt2, 44)):
            cv2.putText(annot, line, (12, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(annot, line, (12, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

        name = f"frame_{frame_no:06d}"
        cv2.imwrite(os.path.join(self.out_dir, name + ".jpg"), annot,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        # 原始帧（无标注）——标注会打断网格线/边框贯穿线，原始帧用于复现定位检测
        cv2.imwrite(os.path.join(self.out_dir, f"raw_{frame_no:06d}.jpg"), shot,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        with open(os.path.join(self.out_dir, name + ".json"), "w", encoding="utf-8") as f:
            json.dump({
                "frame": frame_no,
                "target_rgb": list(target_rgb),
                "default_rgb": list(default_rgb),
                "canvas": None if canvas is None else {
                    "left": canvas.left, "top": canvas.top,
                    "right": canvas.right, "bottom": canvas.bottom,
                    "rows": canvas.rows, "cols": canvas.cols},
                "nav_rect": list(nav_rect) if nav_rect is not None else None,
                "off": [offx, offy],
                "driver": {"green": [list(p) for p in greens],
                           "yellow": [list(p) for p in stills],
                           "red": [list(p) for p in reds]},
                "cells": cells,
            }, f, separators=(",", ":"))

        # 控制台输出：判定分歧格（nav 与 canvas 两路不一致、或 driver 判红）
        diffs = []
        for key, d in cells.items():
            if d["driver_kind"] == "red" or d["nav_kind"] != d["canvas_kind"]:
                diffs.append((key, d))
        for key, d in diffs[:20]:
            print(f"  [debug] f{frame_no} ({key}) "
                  f"nav={d['nav_kind']}{d['nav_rgb']} canvas={d['canvas_kind']}{d['canvas_rgb']} "
                  f"driver={d['driver_kind']} tgt={tgt_hex}")
        if len(diffs) > 20:
            print(f"  [debug] ... 另有 {len(diffs) - 20} 格分歧")

    def finish(self) -> None:
        print(f"[debug] 完成: {self._n} 帧已保存到 {self.out_dir}")
