"""游戏窗口捕获与画布/调色板定位、填格进度检测。"""
from __future__ import annotations

import time

import numpy as np
from core.palette import Palette
from vision.capture import ScreenCapture
from vision.locate import CanvasInfo, PaletteInfo, find_canvas, find_navigator, find_palette
from vision.locate import find_palette_frame, sample_cell_from_nav
from vision.judgment import color_close, find_swatch_rect, sample_cell_points
from vision.win32 import find_game_window_by_process, set_dpi_aware


def cell_filled(shot, canvas, nav_rect, offx: int, offy: int, r: int, c: int,
                default_rgb: tuple[int, int, int] = (255, 255, 255)) -> bool:
    """单格判定：该格是否已填色。

    导航器缩略图采样优先（不受画布光标遮挡）：非白=已填；但缩略图模糊可能
    把相邻格颜色渗入白格 → 非白时画布 5 点白色检查兜底（任一接近默认色=未填）。
    边缘格（缩略图内容被边框裁剪）/无导航器 → 画布判白兜底。
    与 wait_for_group_filled 的逐格判定逻辑一致，供自动填色复用。
    """
    edge_r, edge_c = {0, canvas.rows - 1}, {0, canvas.cols - 1}

    def canvas_white() -> bool:
        pts = sample_cell_points(shot, canvas, offx, offy, r, c)
        return any(color_close(p, default_rgb, tol=18) for p in pts)

    if nav_rect is not None and r not in edge_r and c not in edge_c:
        nav_rgb = sample_cell_from_nav(shot, nav_rect, r, c)
        if not color_close(nav_rgb, (255, 255, 255), tol=22):
            return not canvas_white()
        return False
    return not canvas_white()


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
        # 调色盘面板区域缓存（find_palette_frame 边框定位结果，滚动不变）
        self._palette_frame: tuple | None = None
        # 最近一次截图偏移（shot 坐标 → 屏幕坐标）
        self._last_off: tuple[int, int] = (0, 0)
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
                    self._last_off = offset
                    return shot, offset
            except Exception:
                pass
        self._last_off = (0, 0)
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
        """定位调色板：优先在画布右侧区域搜索，避免全屏 UI 噪声。

        边框优先：调色盘面板边框（顶 #2c2c2c / 底 #2a2a2a）恒定不变，
        滚动只裁切内容色块——先用 find_palette_frame 定位面板区域（并缓存，
        滚动后顶/底行色块被裁剪导致轮廓法失败时用缓存区域兜底），再在区域内
        找色块网格（区域内放宽尺寸，容忍裁剪的半截色块）。
        """
        # 1. 定位/刷新面板边框（缓存存在时优先，面板位置滚动后不变）
        frame = self._palette_frame or find_palette_frame(shot, self._canvas)
        if frame is not None:
            self._palette_frame = frame
        # 2. 区域内找色块（缓存帧失败时回退无区域全搜）
        for f in (frame, None):
            pal = find_palette(shot, self._canvas, known_rgb=self._known_rgb, frame=f)
            if pal is not None:
                return pal
        return None

    def palette_frame_screen(self) -> tuple[int, int, int, int] | None:
        """调色盘面板边框（屏幕坐标）——frame 是 shot 坐标，须加最近偏移。"""
        fr = self._palette_frame
        if fr is None:
            return None
        ox, oy = self._last_off
        return (fr[0] + ox, fr[1] + oy, fr[2] + ox, fr[3] + oy)

    def palette_visible_range(self, pal: PaletteInfo | None) -> tuple[int, int] | None:
        """可见色块行 → 调色板绝对行号 (起始, 结束)。

        每行用第一个命中色在已知调色板中定位绝对行号（列位置须一致），
        供自动填色判断目标色块在可见区域上方还是下方（决定滚动方向）。
        """
        if pal is None:
            return None
        rows = []
        for row_colors in pal.colors:
            for c, bgr in enumerate(row_colors):
                if bgr is None:
                    continue
                rgb = (int(bgr[2]), int(bgr[1]), int(bgr[0]))
                for i, pc in enumerate(self.palette.colors):
                    if color_close(pc, rgb, tol=20) and i % self.columns == c:
                        rows.append(i // self.columns)
                        break
                break  # 每行只需第一个命中色定位绝对行号
        if not rows:
            return None
        return min(rows), max(rows)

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
            greens, still = [], []
            for (r, c) in cur_cells:
                if cell_filled(shot, cur, nav_rect, offx, offy, r, c, default_rgb):
                    greens.append((r, c))
                else:
                    still.append((r, c))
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
                rect = find_swatch_rect(pal, target_rgb, offx, offy) if pal is not None else None
                visible = rect is not None
                if palette_pos_cb:
                    palette_pos_cb(rect)  # None=未找到清除红框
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
                        greens, still, [], offx, offy, self._frame_no,
                    )
                except Exception as e:
                    print(f"[debug] 记录失败: {e}")
                self._frame_no += 1

            if remaining:
                time.sleep(0.05)
        return not remaining

    def _verify_frame(self, shot, cur, nav_rect, grid_targets, default_rgb, offx=0, offy=0):
        """单帧校验：返回错误格字典 {color_index: [(r,c),...]}（空=全对）。"""
        edge = {0, 23}
        errors: dict[int, list[tuple[int, int]]] = {}
        for (r, c), tgt_idx in grid_targets.items():
            tgt_rgb = self.palette.colors[tgt_idx]
            if r in edge or c in edge or nav_rect is None:
                pts = sample_cell_points(shot, cur, offx, offy, r, c)
                t_tol = int(self.palette.safe_tol(tgt_rgb, tgt_idx))
                if t_tol >= 12 and not any(
                    color_close(p, tgt_rgb, tol=t_tol) for p in pts
                ):
                    if tgt_rgb != default_rgb or not any(
                        color_close(p, default_rgb, tol=18) for p in pts
                    ):
                        errors.setdefault(tgt_idx, []).append((r, c))
            else:
                nav_rgb = sample_cell_from_nav(shot, nav_rect, r, c)
                if color_close(nav_rgb, (255, 255, 255), tol=22):
                    if tgt_rgb != default_rgb:
                        errors.setdefault(tgt_idx, []).append((r, c))
                    continue
                pts = sample_cell_points(shot, cur, offx, offy, r, c)
                t_tol = int(self.palette.safe_tol(tgt_rgb, tgt_idx))
                if t_tol >= 12 and not any(
                    color_close(p, tgt_rgb, tol=t_tol) for p in pts
                ):
                    errors.setdefault(tgt_idx, []).append((r, c))
        return errors

    def verify_pass(
        self,
        canvas: CanvasInfo,
        grid_targets: dict,
        default_rgb: tuple[int, int, int] = (255, 255, 255),
        palette_pos_cb=None,
        state_cb=None,
    ):
        """单轮校验。返回：{} 通过 | errors 未通过（已高亮~1s，交修复） | None 用户 Enter 中止。

        每 0.5s 一帧；连续 2 帧无错误 → 通过；检测到错误 → 高亮展示约 1s 后
        返回错误列表（cli 据此自动修复后重新校验）；按 Enter 返回 None 中止。
        """
        print("  校验中（错误将自动修复，按 Enter 可中止）...")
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

        clean_frames = 0
        while True:
            shot, (offx, offy) = self._grab_with_canvas()
            cur = find_canvas(shot) or canvas
            nav_rect = self._nav_rect or find_navigator(shot)
            errors = self._verify_frame(shot, cur, nav_rect, grid_targets, default_rgb)
            if state_cb:
                state_cb(errors)
            # 调色板红框实时跟踪（取第一个错误色）
            if errors and palette_pos_cb:
                first_idx = next(iter(errors))
                tgt_rgb = self.palette.colors[first_idx]
                pal = self._locate_palette(shot)
                palette_pos_cb(find_swatch_rect(pal, tgt_rgb, offx, offy)
                               if pal is not None else None)
            if not errors:
                clean_frames += 1
                if clean_frames >= 2:
                    return {}
            else:
                clean_frames = 0
                time.sleep(0.8)  # 高亮展示约 1s，让 cli 看到错误后自动修复
                return errors
            if done.is_set():
                return None  # 用户按 Enter 中止
            time.sleep(0.5)

    def verify_and_wait(
        self,
        canvas: CanvasInfo,
        grid_targets: dict,
        default_rgb: tuple[int, int, int] = (255, 255, 255),
        palette_pos_cb=None,
        state_cb=None,
    ) -> None:
        """全部绘制完成后持续轮询校验，高亮错误格+调色板。

        每 0.5s 刷新一次，调色板位置实时跟踪。state_cb 接收错误格字典。
        **校验通过（连续 2 帧无错误）自动结束**；有错误时持续轮询显示，
        可按 Enter 提前中止（或修完再等自动通过）。
        """
        print("  校验中（全部通过后自动结束，按 Enter 可中止）...")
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

        clean_frames = 0
        while not done.is_set():
            shot, (offx, offy) = self._grab_with_canvas()
            cur = find_canvas(shot)
            if cur is None:
                cur = canvas
            nav_rect = self._nav_rect or find_navigator(shot)

            errors = self._verify_frame(shot, cur, nav_rect, grid_targets, default_rgb, offx, offy)

            if state_cb:
                state_cb(errors)

            # 调色板红框实时跟踪（取第一个错误色）
            if palette_pos_cb and errors:
                first_idx = next(iter(errors))
                tgt_rgb = self.palette.colors[first_idx]
                pal = self._locate_palette(shot)
                palette_pos_cb(find_swatch_rect(pal, tgt_rgb, offx, offy)
                               if pal is not None else None)

            if not errors:
                clean_frames += 1
                if clean_frames >= 2:
                    print("  校验通过，自动结束")
                    break  # 连续 2 帧无错误 → 自动结束
            else:
                clean_frames = 0  # 还有错误 → 继续轮询
            time.sleep(0.5)

        if state_cb:
            state_cb({})  # 清除高亮
        if palette_pos_cb:
            palette_pos_cb(None)

    # ---------------- 填格 ----------------
