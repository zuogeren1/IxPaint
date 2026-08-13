"""游戏窗口捕获与画布/调色板定位、填格进度检测。"""
from __future__ import annotations

import time

import numpy as np
from core.palette import Palette
from vision.capture import ScreenCapture
from vision.locate import CanvasInfo, PaletteInfo, find_canvas, find_navigator, find_palette
from vision.locate import sample_cell_from_nav, _sample_color
from vision.win32 import find_game_window_by_process, set_dpi_aware

def _color_close(a: tuple[int, int, int], b: tuple[int, int, int], tol: int = 24) -> bool:
    """颜色近似判断（欧氏距离 ≤ tol）。"""
    return sum((x - y) ** 2 for x, y in zip(a, b)) <= tol * tol



def _sample_cell_points(
    shot: np.ndarray,
    cur: CanvasInfo,
    offx: int,
    offy: int,
    r: int,
    c: int,
) -> list[tuple[int, int, int]]:
    """采样格子颜色：中心 + 四角 5 点，返回全部 RGB 列表。"""
    x0 = cur.left + (cur.right - cur.left) * c / cur.cols - offx
    y0 = cur.top + (cur.bottom - cur.top) * r / cur.rows - offy
    x1 = cur.left + (cur.right - cur.left) * (c + 1) / cur.cols - offx
    y1 = cur.top + (cur.bottom - cur.top) * (r + 1) / cur.rows - offy
    points = [
        (int((x0 + x1) / 2), int((y0 + y1) / 2)),
        (int(x0 * 0.75 + x1 * 0.25), int(y0 * 0.75 + y1 * 0.25)),
        (int(x0 * 0.25 + x1 * 0.75), int(y0 * 0.75 + y1 * 0.25)),
        (int(x0 * 0.75 + x1 * 0.25), int(y0 * 0.25 + y1 * 0.75)),
        (int(x0 * 0.25 + x1 * 0.75), int(y0 * 0.25 + y1 * 0.75)),
    ]
    out = []
    for px, py in points:
        bgr = _sample_color(shot, px, py, radius=2)
        out.append((int(bgr[2]), int(bgr[1]), int(bgr[0])))
    return out



class Driver:
    """组合定位与点击，提供「选色 → 填格」两步操作。"""

    def __init__(
        self,
        palette: Palette,
        cfg: dict,
        capture: ScreenCapture | None = None,
        debug=None,  # DebugRecorder（vision/debug.py），调试模式记录每帧判定证据
    ):
        set_dpi_aware()  # 统一物理像素坐标
        self.palette = palette
        self.cfg = cfg
        self.cap = capture or ScreenCapture()
        self.debug = debug
        self._frame_no = 0
        self.columns = cfg["palette"]["columns"]
        # 游戏窗口按进程名匹配
        self.window_process = cfg.get("window_process") or "Arknights.exe"
        # 画布位置缓存：调色板定位需要限定搜索区域（画布右侧）
        self._canvas: CanvasInfo | None = None
        # 导航器区域缓存（画布缩略图，边框 #19fcff）
        self._nav_rect: tuple | None = None
        # 导航器→画布偏移关系（首次同时定位成功时记录；边框被遮挡时用导航器推导）
        self._nav_canvas_rel: tuple | None = None

    # ---------------- 定位 ----------------

    @property
    def _known_rgb(self) -> list[tuple[int, int, int]]:
        return list(self.palette.colors)

    def _grab_with_canvas(self) -> tuple[np.ndarray, tuple[int, int]]:
        """截取游戏窗口区域（WGC 优先，OBS 式内容纯净；失败回退 mss 全屏）。

        返回 (截图, 屏幕偏移)。
        """
        hwnd = find_game_window_by_process(self.window_process)
        if hwnd is not None:
            try:
                shot, offset = self.cap.grab_window(hwnd)
                if shot is not None and shot.size > 0:
                    return shot, offset
            except Exception:
                pass
        return self.cap.grab_full(), (0, 0)

    def _offset_canvas(self, canvas: CanvasInfo | None, offx: int, offy: int) -> CanvasInfo | None:
        if canvas is None:
            return None
        return CanvasInfo(
            left=canvas.left + offx, top=canvas.top + offy,
            right=canvas.right + offx, bottom=canvas.bottom + offy,
            rows=canvas.rows, cols=canvas.cols,
            h_lines=[y + offy for y in canvas.h_lines],
            v_lines=[x + offx for x in canvas.v_lines],
            cell_w=canvas.cell_w, cell_h=canvas.cell_h,
        )

    def _offset_palette(self, pal: PaletteInfo | None, offx: int, offy: int) -> PaletteInfo | None:
        if pal is None:
            return None
        from vision.locate import PaletteInfo

        return PaletteInfo(
            grid=[[(x + offx, y + offy) for (x, y) in row] for row in pal.grid],
            colors=pal.colors, swatch_w=pal.swatch_w, swatch_h=pal.swatch_h,
        )

    def _locate_canvas(self, shot: np.ndarray, offx: int, offy: int) -> CanvasInfo | None:
        """定位画布：边框定位优先；失败用导航器推导（边框被光标遮挡时）。"""
        canvas = self._offset_canvas(find_canvas(shot), offx, offy)
        nav = find_navigator(shot)
        if nav is not None:
            self._nav_rect = nav
            if canvas is not None:
                # 记录导航器→画布关系（左上角偏移 + 画布尺寸）
                self._nav_canvas_rel = (
                    nav[0], nav[1], canvas.left, canvas.top,
                    canvas.right - canvas.left, canvas.bottom - canvas.top,
                )
            elif self._nav_canvas_rel is not None:
                # 边框被遮挡（如光标）→ 用导航器推导画布位置
                nl, nt, cl, ct, cw, ch = self._nav_canvas_rel
                dx, dy = cl - nl, ct - nt
                left, top = nav[0] + dx, nav[1] + dy
                canvas = CanvasInfo(
                    left=left, top=top, right=left + cw, bottom=top + ch,
                    rows=24, cols=24,
                    h_lines=[top + i * ch / 24 for i in range(25)],
                    v_lines=[left + i * cw / 24 for i in range(25)],
                )
        return canvas

    def locate(self) -> tuple[CanvasInfo | None, PaletteInfo | None]:
        """截取游戏窗口并定位画布与调色板（坐标已转屏幕坐标）。"""
        shot, (offx, offy) = self._grab_with_canvas()
        canvas = self._locate_canvas(shot, offx, offy)
        self._canvas = canvas
        palette = self._offset_palette(self._locate_palette(shot), offx, offy)
        return canvas, palette

    def _locate_palette(self, shot: np.ndarray) -> PaletteInfo | None:
        """定位调色板：优先在画布右侧区域搜索，避免全屏 UI 噪声。"""
        if self._canvas is not None:
            return find_palette(shot, self._canvas, known_rgb=self._known_rgb)
        return find_palette(shot, None, known_rgb=self._known_rgb)


    def _visible_row_range(self, palette_info: PaletteInfo | None) -> tuple[int, int] | None:
        """采样当前可见色块颜色，与已知调色板比对，返回 (起始行, 结束行) 索引。

        逐行扫描：跳过缺块行（None）与噪声行（命中 < 2 块），
        找第一个「≥2 块颜色与调色板连续行匹配」的行作为可见起始行。
        """
        if palette_info is None or not palette_info.colors:
            return None
        for r, row_colors in enumerate(palette_info.colors):
            # 收集该行非 None 的 (列, BGR)
            hits = [(c, bgr) for c, bgr in enumerate(row_colors) if bgr is not None]
            if len(hits) < 2:
                continue
            # 用第一个命中色在调色板里定位候选行
            c0, bgr0 = hits[0]
            rgb0 = (int(bgr0[2]), int(bgr0[1]), int(bgr0[0]))
            for i, pal_color in enumerate(self.palette.colors):
                if not _color_close(pal_color, rgb0, tol=20):
                    continue
                row = i // self.columns
                if row * self.columns + c0 != i:
                    continue  # 列位置必须一致
                # 验证该行其余命中列
                if all(
                    _color_close(
                        self.palette.colors[row * self.columns + c],
                        (int(bgr[2]), int(bgr[1]), int(bgr[0])),
                        tol=20,
                    )
                    for (c, bgr) in hits
                ):
                    return row, row + palette_info.rows - 1
        return None

    def _refresh_palette(self) -> PaletteInfo | None:
        """截取游戏窗口定位调色板（坐标转屏幕），并刷新滚动悬停位置。"""
        shot, (offx, offy) = self._grab_with_canvas()
        # 画布位置也顺带刷新（游戏窗口可能移动）
        canvas = self._locate_canvas(shot, offx, offy)
        if canvas is not None:
            self._canvas = canvas
        pal = self._offset_palette(self._locate_palette(shot), offx, offy)
        return pal

    def wait_for_group_filled(
        self,
        canvas: CanvasInfo,
        cells: list[tuple[int, int]],
        target_rgb: tuple[int, int, int],
        timeout: float = 600.0,
        progress_cb=None,
        color_index: int | None = None,
        scroll_notice_cb=None,
        palette_pos_cb=None,
        state_cb=None,
        grid_targets: dict = None,
        default_rgb: tuple[int, int, int] = (255, 255, 255),
    ) -> bool:
        """整组扫描：轮询当前颜色簇格子状态（用户可自由点击任意顺序）。

        全部填满 → 返回 True，调用方切换下一颜色。
        progress_cb(done, total): 进度回调（可选）。
        color_index: 同时监控调色板可见性——目标颜色不在可见范围时
            通过 scroll_notice_cb(visible: bool) 通知调用方（True=可见，False=需滚动）。
        state_cb(states): 每轮回调格子状态 {'green': [...], 'yellow': [...], 'red': [...]}。
            green=当前簇已画正确, yellow=当前簇未画, red=全画布错误颜色。
        grid_targets: {(r,c): target_rgb} 全画布每格目标色（错误检测用）。

        采样策略：导航器缩略图采样（不受画布光标遮挡）——错误高亮安全。
        """
        remaining = set(cells)
        cur_cells = set(cells)
        total = len(cells)
        last_done = 0
        warned_scroll = False
        target_row = (color_index // self.columns) if color_index is not None else None
        target_col = (color_index % self.columns) if color_index is not None else None
        deadline = time.time() + timeout
        while remaining and time.time() < deadline:
            shot, (offx, offy) = self._grab_with_canvas()
            # 动态重定位画布（窗口可能被拖动/缩放）
            cur = find_canvas(shot)
            if cur is None:
                cur = canvas
            elif self._canvas is not None and max(
                abs(cur.left - self._canvas.left),
                abs(cur.top - self._canvas.top),
                abs(cur.right - self._canvas.right),
                abs(cur.bottom - self._canvas.bottom),
            ) > 25:
                # 定位异常（边框线误检/网格线被大面积内容覆盖导致偏移）→ 用缓存位置
                # （绘制过程中游戏窗口不动，画布位置恒定）。任意边界偏差都视为异常，
                # 只查 left 会漏掉 top/right/bottom 单边偏移的误定位。
                cur = self._canvas
            else:
                self._canvas = cur
            # 导航器（画布缩略图，不受光标遮挡）
            nav_rect = find_navigator(shot) if self._nav_rect is None else self._nav_rect
            if nav_rect is None:
                nav_rect = find_navigator(shot)
                self._nav_rect = nav_rect
            # 判定：导航器缩略图判"是否画了"（不受光标遮挡）。
            # 非白=已填(green)，白=未画(yellow)。不做颜色验证，不判错误(red)。
            # TODO: 未来加回错误检测（需要校准画布涂色偏差和相近色容差）。
            nav_white_tol = 22  # 导航器初筛(缩略图模糊宽容),画布二次确认兜底
            edge = {0, 23}

            def canvas_white(r, c) -> bool:
                pts = _sample_cell_points(shot, cur, offx, offy, r, c)
                return any(_color_close(p, default_rgb, tol=18) for p in pts)

            greens, still = [], []
            for (r, c) in cur_cells:
                if nav_rect is not None and r not in edge and c not in edge:
                    nav_rgb = sample_cell_from_nav(shot, nav_rect, r, c)
                    if not _color_close(nav_rgb, (255, 255, 255), tol=nav_white_tol):
                        # 导航器判已填 → 画布二次确认(缩略图模糊可能把相邻格颜色渗入白格)
                        if not canvas_white(r, c):
                            greens.append((r, c))
                        else:
                            still.append((r, c))
                    else:
                        still.append((r, c))
                else:
                    # 边缘格 / 无导航器 → 画布判白兜底
                    if canvas_white(r, c):
                        still.append((r, c))
                    else:
                        greens.append((r, c))
            remaining = set(still)
            done = len(greens)
            if done != last_done:
                if progress_cb:
                    progress_cb(done, total)
                last_done = done

            if state_cb:
                state_cb({"green": greens, "yellow": still, "red": []})

            # 调色板可见性监控 + 红框位置动态更新（滚动后色块移动）
            if color_index is not None:
                pal = self._locate_palette(shot)
                visible = False
                if pal is not None:
                    # 直接采样找目标色块（比行范围匹配可靠，滚动后亦然）
                    found = None
                    for r, row in enumerate(pal.grid):
                        for c, (px, py) in enumerate(row):
                            bgr = pal.colors[r][c]
                            if bgr is not None and _color_close(
                                (bgr[2], bgr[1], bgr[0]), target_rgb, tol=18
                            ):
                                found = (px, py)
                                break
                        if found:
                            break
                    if found:
                        visible = True
                        if palette_pos_cb:
                            px, py = found
                            sw, sh = pal.swatch_w, pal.swatch_h
                            palette_pos_cb((px + offx - sw // 2, py + offy - sh // 2,
                                            px + offx + sw // 2, py + offy + sh // 2))
                if not visible and palette_pos_cb:
                    palette_pos_cb(None)  # 未找到清除红框
                if not visible and not warned_scroll:
                    if scroll_notice_cb:
                        scroll_notice_cb(False)
                    warned_scroll = True
                elif visible and warned_scroll:
                    if scroll_notice_cb:
                        scroll_notice_cb(True)
                    warned_scroll = False

            # 调试模式：记录本帧（同一 shot/cur/nav_rect 与判定结果，标注=driver 所见）
            if self.debug is not None:
                try:
                    self.debug.record(
                        shot, cur, nav_rect, grid_targets, target_rgb, default_rgb,
                        greens, still, reds, offx, offy, self._frame_no,
                    )
                except Exception as e:
                    print(f"[debug] 记录失败: {e}")
                self._frame_no += 1

            if remaining:
                time.sleep(0.05)
        return not remaining

    def verify_and_wait(
        self,
        canvas: CanvasInfo,
        grid_targets: dict,
        default_rgb: tuple[int, int, int] = (255, 255, 255),
        palette_pos_cb=None,
        state_cb=None,
    ) -> None:
        """全部绘制完成后持续轮询校验，高亮错误格+调色板，直到 Enter。

        每 0.5s 刷新一次，调色板位置实时跟踪。state_cb 接收错误格字典。
        """
        print("  校验中（按 Enter 结束）...")
        edge = {0, 23}

        import threading
        done = threading.Event()

        def wait_key():
            try:
                input()
            except Exception:
                pass
            done.set()

        t = threading.Thread(target=wait_key, daemon=True)
        t.start()

        while not done.is_set():
            shot, (offx, offy) = self._grab_with_canvas()
            cur = find_canvas(shot)
            if cur is None:
                cur = canvas
            nav_rect = self._nav_rect or find_navigator(shot)

            errors: dict[int, list[tuple[int, int]]] = {}
            for (r, c), tgt_idx in grid_targets.items():
                tgt_rgb = self.palette.colors[tgt_idx]
                if r in edge or c in edge or nav_rect is None:
                    pts = _sample_cell_points(shot, cur, offx, offy, r, c)
                    t_tol = int(self.palette.safe_tol(tgt_rgb, tgt_idx))
                    if t_tol >= 12 and not any(
                        _color_close(p, tgt_rgb, tol=t_tol) for p in pts
                    ):
                        if tgt_rgb != default_rgb or not any(
                            _color_close(p, default_rgb, tol=18) for p in pts
                        ):
                            errors.setdefault(tgt_idx, []).append((r, c))
                else:
                    nav_rgb = sample_cell_from_nav(shot, nav_rect, r, c)
                    if _color_close(nav_rgb, (255, 255, 255), tol=22):
                        if tgt_rgb != default_rgb:
                            errors.setdefault(tgt_idx, []).append((r, c))
                        continue
                    pts = _sample_cell_points(shot, cur, offx, offy, r, c)
                    t_tol = int(self.palette.safe_tol(tgt_rgb, tgt_idx))
                    if t_tol >= 12 and not any(
                        _color_close(p, tgt_rgb, tol=t_tol) for p in pts
                    ):
                        errors.setdefault(tgt_idx, []).append((r, c))

            if state_cb:
                state_cb(errors)

            # 调色板红框实时跟踪（取第一个错误色）
            if palette_pos_cb and errors:
                first_idx = next(iter(errors))
                tgt_rgb = self.palette.colors[first_idx]
                pal = self._locate_palette(shot)
                if pal is not None:
                    found = None
                    for r, row in enumerate(pal.grid):
                        for c, (px, py) in enumerate(row):
                            bgr = pal.colors[r][c]
                            if bgr is not None and _color_close(
                                (bgr[2], bgr[1], bgr[0]), tgt_rgb, tol=18
                            ):
                                found = (px, py, pal.swatch_w, pal.swatch_h)
                                break
                        if found:
                            break
                    if found:
                        px, py, sw, sh = found
                        palette_pos_cb((px + offx - sw // 2, py + offy - sh // 2,
                                        px + offx + sw // 2, py + offy + sh // 2))
                    else:
                        palette_pos_cb(None)

            time.sleep(0.5)

        if state_cb:
            state_cb({})  # 清除高亮
        if palette_pos_cb:
            palette_pos_cb(None)

    # ---------------- 填格 ----------------
