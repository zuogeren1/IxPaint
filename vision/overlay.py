"""屏幕叠加层（引导式绘制的可视化指引）。

全屏半透明置顶窗口，显示：
1. 24×24 目标图案底图（对齐游戏画布位置）
2. 当前颜色在调色板的色块位置（高亮框）
3. 画布上需要填当前颜色的格子（高亮框）

鼠标穿透：WS_EX_TRANSPARENT，不挡游戏操作。

用法（主线程驱动，无需 mainloop 线程）：
    ov = Overlay(...)
    ov.set_state(0, [(0,0),...])   # 任意线程入队
    ov.update()                     # 主流程每步调用，消费队列+刷新窗口
    ov.close()
"""
from __future__ import annotations

import ctypes
import queue
import tkinter as tk

HL_PALETTE = "#ff4444"  # 调色板当前色高亮（红框）
HL_CELL = "#ffff00"     # 画布目标格子高亮（黄框）
FRAME_CANVAS = "#00e5ff"  # 画布定位框（青色）
FRAME_PALETTE = "#00ff88"  # 调色板定位框（绿色，区别于画布青色/红框）

# 透明 key 色：背景设为此色 → 完全透明（非画布区域透明，截图不污染游戏画面）
# 注意：不能与调色板任何颜色/高亮色相同（调色板无 #010101）
KEY_COLOR = "#010101"

_STATE_QUEUE: queue.Queue = queue.Queue()


class Overlay:
    """全屏半透明叠加层（tkinter，主线程驱动）。"""

    def __init__(
        self,
        screen_w: int,
        screen_h: int,
        canvas_rect: tuple[int, int, int, int],  # (left, top, right, bottom)
        palette_rect: tuple[int, int, int, int] | None,  # (left, top, right, bottom)
        base_image_path: str | None = None,  # 24×24 目标图案放大图（可选）
        alpha: float = 0.45,
    ):
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.canvas_rect = canvas_rect
        self.palette_rect = palette_rect
        self._closed = False

        self.root = tk.Tk()
        self.root.overrideredirect(True)  # 无边框
        self.root.attributes("-topmost", True)
        # 背景色设为透明 key 色 → 非绘制区域完全透明（不污染游戏画面截图）
        self.root.attributes("-transparentcolor", KEY_COLOR)
        self.root.attributes("-alpha", 1.0)
        self.root.geometry(f"{screen_w}x{screen_h}+0+0")
        self.root.configure(bg=KEY_COLOR)

        self.cv = tk.Canvas(self.root, width=screen_w, height=screen_h,
                            highlightthickness=0, bg=KEY_COLOR)
        self.cv.pack()

        # 底图（目标图案放大图）
        self._bg_img = None
        if base_image_path:
            try:
                self._bg_img = tk.PhotoImage(file=base_image_path)
                self.cv.create_image(canvas_rect[0], canvas_rect[1],
                                     anchor="nw", image=self._bg_img)
            except Exception:
                pass

        self._cell_px = max(1, (canvas_rect[2] - canvas_rect[0]) // 24)
        # 画布边框（青色描边 + 四角标记，确认识别位置与游戏画布是否对齐）
        self.cv.create_rectangle(canvas_rect[0], canvas_rect[1], canvas_rect[2], canvas_rect[3],
                                 outline=FRAME_CANVAS, width=2, tags="frame")
        for (fx, fy) in ((0, 0), (1, 0), (0, 1), (1, 1)):
            cx = canvas_rect[0] if fx == 0 else canvas_rect[2]
            cy = canvas_rect[1] if fy == 0 else canvas_rect[3]
            d = 12
            self.cv.create_line(cx - d * (1 if fx else -1), cy, cx, cy, width=4, fill=FRAME_CANVAS, tags="frame")
            self.cv.create_line(cx, cy - d * (1 if fy else -1), cx, cy, width=4, fill=FRAME_CANVAS, tags="frame")

        # 调色板定位框（绿色，显示程序识别到的调色板区域，排查定位偏差）
        if palette_rect:
            self._draw_palette_frame(palette_rect)

        self.root.update()  # 先创建窗口
        self._set_click_through()  # 再设穿透样式（窗口未创建时设置会被覆盖）
        self.root.update()

    # ---------------- 窗口属性 ----------------

    def _set_click_through(self):
        """WS_EX_TRANSPARENT：鼠标穿透（点击落到下层游戏窗口）。"""
        try:
            user32 = ctypes.windll.user32
            # tkinter 的 winfo_id 返回内部 frame 窗口，取真正的顶层窗口
            hwnd = user32.GetAncestor(self.root.winfo_id(), 2)  # GA_ROOT
            if not hwnd:
                hwnd = self.root.winfo_id()
            style = user32.GetWindowLongW(hwnd, -20)  # GWL_EXSTYLE
            style |= 0x00000020  # WS_EX_TRANSPARENT
            user32.SetWindowLongW(hwnd, -20, style)
            # 刷新窗口样式使其立即生效
            user32.SetWindowPos(hwnd, 0, 0, 0, 0, 0,
                                0x0001 | 0x0002 | 0x0020 | 0x0040)  # NOSIZE|NOMOVE|FRAMECHANGED|NOACTIVATE
            # 保持置顶
            user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0001 | 0x0002)  # HWND_TOPMOST
        except Exception:
            pass

    # ---------------- 状态更新（任意线程入队） ----------------

    def _del_tag(self, tag: str):
        """删除指定标签的所有元素（供外部清理用）。"""
        self.cv.delete(tag)

    def set_state(self, color_index: int, cells: list[tuple[int, int]]):
        """更新当前颜色高亮。cells = 画布上需要填该颜色的格子 (r, c)。"""
        _STATE_QUEUE.put(("state", color_index, cells))

    def set_cells_state(self, states: dict):
        """更新格子状态高亮：{'green': [(r,c),...], 'yellow': [...], 'red': [...]}。"""
        _STATE_QUEUE.put(("cells_state", states))

    def set_palette_highlight(self, rect: tuple[int, int, int, int] | None):
        """动态设置调色板红框位置（滚动后色块移动，红框跟随）。None 清除。"""
        _STATE_QUEUE.put(("pal_hl", rect))

    def set_palette_frame(self, rect: tuple[int, int, int, int] | None):
        """动态设置调色板定位框（绿色，每次定位后刷新）。None 清除。"""
        _STATE_QUEUE.put(("pal_frame", rect))

    def set_targets(self, grid_targets: dict, palette_colors: list):
        """在每格中心画一小块该格目标色。grid_targets = {(r,c): 调色板索引}。"""
        _STATE_QUEUE.put(("targets", grid_targets, palette_colors))

    def set_notice(self, text: str | None):
        """在画布顶部显示提示文字（None 清除）。"""
        _STATE_QUEUE.put(("notice", text))

    def set_verify_errors(self, errors: dict):
        """高亮校验错误：errors = {color_index: [(r,c),...]}。空 dict 清除。"""
        _STATE_QUEUE.put(("verify_errors", errors))

    def set_progress(self, text: str | None):
        """在画布底部显示进度文字（None 清除）。"""
        _STATE_QUEUE.put(("progress", text))

    def close(self):
        _STATE_QUEUE.put(("close",))

    def update(self):
        """主流程每步调用：消费队列 + 刷新窗口事件。"""
        if self._closed:
            return
        try:
            while True:
                item = _STATE_QUEUE.get_nowait()
                if item[0] == "close":
                    self.root.destroy()
                    self._closed = True
                    return
                if item[0] == "targets":
                    _, grid_targets, palette_colors = item
                    self._draw_targets(grid_targets, palette_colors)
                elif item[0] == "state":
                    _, color_index, cells = item
                    self._draw(color_index, cells)
                elif item[0] == "cells_state":
                    self._draw_cells_state(item[1])
                elif item[0] == "pal_hl":
                    self._draw_palette_highlight(item[1])
                elif item[0] == "pal_frame":
                    self._draw_palette_frame(item[1])
                elif item[0] == "verify_errors":
                    self._draw_verify_errors(item[1])
                elif item[0] == "notice":
                    self._draw_notice(item[1])
                elif item[0] == "progress":
                    self._draw_progress(item[1])
        except queue.Empty:
            pass
        self.root.update()

    # ---------------- 绘制 ----------------

    def _draw_targets(self, grid_targets: dict, palette_colors: list):
        """每格中心画一小块目标色（纯色填充 + 黑描边）。

        cell_px 约 42px，块大小取 ~10px——看得清目标色但不遮挡画布内容。
        白色格子（默认色）跳过不画——减少视觉噪音。
        """
        self.cv.delete("targets")
        left, top, _, _ = self.canvas_rect
        block = max(4, self._cell_px // 5)
        for (r, c), idx in grid_targets.items():
            hex_rgb = palette_colors[idx]
            if hex_rgb == "#ffffff":
                continue  # 白色默认色格子不画
            cx = left + (c + 0.5) * self._cell_px
            cy = top + (r + 0.5) * self._cell_px
            x0, y0 = cx - block, cy - block
            x1, y1 = cx + block, cy + block
            self.cv.create_rectangle(x0, y0, x1, y1, fill=hex_rgb,
                                     outline="#000000", width=1, tags="targets")

    def _draw(self, color_index: int, cells: list[tuple[int, int]]):
        self.cv.delete("hl")  # 清掉旧高亮

        # 画布目标格子高亮（黄框）
        left, top, _, _ = self.canvas_rect
        for (r, c) in cells:
            x0, y0 = left + c * self._cell_px, top + r * self._cell_px
            self.cv.create_rectangle(x0, y0, x0 + self._cell_px, y0 + self._cell_px,
                                     outline=HL_CELL, width=2, tags="hl")

    def _draw_cells_state(self, states: dict):
        """格子状态高亮：黄=未画, 绿=已画正确, 红=错误。"""
        self.cv.delete("cs")
        left, top, _, _ = self.canvas_rect
        colors = {
            "yellow": "#ffff00",
            "green": "#00ff66",
            "red": "#ff3333",
        }
        for kind, cells in states.items():
            col = colors.get(kind)
            if not col:
                continue
            for (r, c) in cells:
                x0, y0 = left + c * self._cell_px, top + r * self._cell_px
                self.cv.create_rectangle(x0, y0, x0 + self._cell_px, y0 + self._cell_px,
                                         outline=col, width=3, tags="cs")

    def _draw_palette_highlight(self, rect: tuple[int, int, int, int] | None):
        """调色板红框（动态位置，滚动后跟随色块移动）。

        只描边不填充——填充会污染色块中心采样（截图颜色匹配）。
        """
        self.cv.delete("pal_hl")
        if rect:
            x0, y0, x1, y1 = rect
            # 粗边框（双层：外红内黄增强显眼度，中心采样不受影响）
            self.cv.create_rectangle(x0 - 2, y0 - 2, x1 + 2, y1 + 2,
                                     outline="#ff2222", width=7, tags="pal_hl")
            self.cv.create_rectangle(x0 + 2, y0 + 2, x1 - 2, y1 - 2,
                                     outline="#ff8800", width=3, tags="pal_hl")

    def _draw_palette_frame(self, rect: tuple[int, int, int, int] | None):
        """调色板定位框（绿色）：程序识别到的调色板区域，排查定位偏差。

        只描边不填充（填充会污染截图颜色匹配）。与画布青色框、红框高亮区分。
        """
        self.cv.delete("pal_frame")
        if rect:
            x0, y0, x1, y1 = rect
            self.cv.create_rectangle(x0 - 2, y0 - 2, x1 + 2, y1 + 2,
                                     outline=FRAME_PALETTE, width=3, tags="pal_frame")

    def _draw_notice(self, text: str | None):
        """画布顶部提示（小字，如：请滚动调色板）。"""
        self.cv.delete("notice")
        if text:
            _, top, _, _ = self.canvas_rect
            self.cv.create_text(
                (self.canvas_rect[0] + self.canvas_rect[2]) // 2, top - 18,
                text=text, fill="#ff4444",
                font=("Microsoft YaHei", 18, "bold"), tags="notice",
            )

    def _draw_verify_errors(self, errors: dict):
        """校验错误高亮：错误格红框+叉号。"""
        self.cv.delete("verify")
        if not errors:
            return
        left, top, _, _ = self.canvas_rect
        for cells in errors.values():
            for (r, c) in cells:
                x0 = left + c * self._cell_px
                y0 = top + r * self._cell_px
                x1 = x0 + self._cell_px
                y1 = y0 + self._cell_px
                self.cv.create_rectangle(x0, y0, x1, y1,
                    outline="#ff0000", width=3, tags="verify")
                self.cv.create_line(x0+2, y0+2, x1-2, y1-2,
                    fill="#ff0000", width=2, tags="verify")
                self.cv.create_line(x1-2, y0+2, x0+2, y1-2,
                    fill="#ff0000", width=2, tags="verify")

    def _draw_progress(self, text: str | None):
        """画布底部进度文字。"""
        self.cv.delete("progress")
        if text:
            _, _, _, bottom = self.canvas_rect
            self.cv.create_text(
                (self.canvas_rect[0] + self.canvas_rect[2]) // 2, bottom + 18,
                text=text, fill="#ffff00",
                font=("Microsoft YaHei", 18, "bold"), tags="progress",
            )
