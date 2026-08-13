"""自动填色：程序自动滚动调色板选色 + 点击填格，全程无需人工。

配合 vision/input.py（SendInput 后端，游戏以管理员运行时本程序也须管理员）
与 vision/driver.py。填格阶段不做逐格验证（点击后不轮询判定，速度优先）；
全部画完后由 cli.py 统一调 verify_and_wait 校验。
"""
from __future__ import annotations

import ctypes
import time

from vision.input import stop_key_pressed
from vision.judgment import color_close, find_swatch_rect, sample_cell_points
from vision.locate import find_navigator
from vision.win32 import bring_to_front, find_game_window_by_process


class StopRequested(KeyboardInterrupt):
    """用户按 F8 请求停止自动填色（复用 cli 的 Ctrl+C 清理路径）。"""


class AutoFiller:
    """自动填色编排：遍历绘制计划，逐组选色 + 逐格点击填充。"""

    def __init__(self, driver, mouse, canvas, plan, cfg,
                 progress_cb=None, color_cb=None, palette_frame_cb=None,
                 screen=(0, 0)):
        self.driver = driver
        self.mouse = mouse
        self.canvas = canvas          # 屏幕坐标画布（定位结果）
        self.plan = plan
        self.cfg = cfg.get("input", {})
        self.columns = cfg["palette"]["columns"]
        self.progress_cb = progress_cb or (lambda done, total: None)
        self.color_cb = color_cb or (lambda idx: None)  # 切换颜色组回调（打印提示）
        self.palette_frame_cb = palette_frame_cb or (lambda rect: None)  # 调色板定位框刷新
        sw, sh = screen
        # 点击后光标停靠点：移到屏幕右下角，避免光标遮住格子（画布采样/缩略图）
        self.park = (max(0, sw - 8), max(0, sh - 8))
        self.hwnd = find_game_window_by_process(
            cfg.get("window_process") or "Arknights.exe")
        # 调色板滚动锚点（首次定位成功时缓存）：调色板是固定面板，滚动只变内容行
        # 不变面板位置——定位失败时用锚点滚动，避免退回画布右侧随机点导致滚动无效
        self._scroll_anchor: tuple[int, int] | None = None
        self._pal_frame_rect: tuple[int, int, int, int] | None = None
        # 调色板当前在顶/底（_scroll_to_color 决定翻向；启动 _scroll_to_top 后 True）
        self._pal_at_top: bool | None = None

    # ---------------- 定位 ----------------

    def _locate(self):
        """截帧 + 重定位画布/导航器，返回 (shot, offx, offy, cur, nav_rect)。"""
        shot, (offx, offy) = self.driver._grab_with_canvas()
        cur = self.driver._locate_canvas(shot, offx, offy) or self.canvas
        nav_rect = self.driver._nav_rect or find_navigator(shot)
        return shot, offx, offy, cur, nav_rect

    def _emit_palette_frame(self, pal, offx: int, offy: int):
        """把调色盘**面板边框**画成绿色定位框（叠加层，排查定位偏差）。

        绿框 = find_palette_frame 的面板边框（顶 #2c2c2c / 底 #2a2a2a 贯穿线）
        ——滚动只裁内容行、边框始终完整固定，与 debug_palette.py 图片一致。
        （不用色块网格外扩：区域不同，用户对比会误以为错位。）
        定位失败时保留上次位置，避免绿框抖动闪烁。
        """
        fr = self.driver._palette_frame
        if fr is not None:
            self._pal_frame_rect = (fr[0] + offx, fr[1] + offy,
                                    fr[2] + offx, fr[3] + offy)
        self.palette_frame_cb(self._pal_frame_rect)

    # ---------------- 停止键 ----------------

    def _check_stop(self):
        """按 F8 立即停止（在滚动/点击/等待循环中调用）。"""
        if stop_key_pressed():
            raise StopRequested("用户按 F8 停止")

    # ---------------- 调色板滚动 ----------------

    def _find_color_on_screen(self, target_rgb: tuple[int, int, int]):
        """截帧定位调色板，返回目标色块屏幕矩形（不可见返回 None）。

        顺带刷新面板定位框与滚动锚点。
        """
        shot, offx, offy, _, _ = self._locate()
        pal = self.driver._locate_palette(shot)
        self._emit_palette_frame(pal, offx, offy)
        if pal is not None:
            if self._scroll_anchor is None:
                # 首次定位成功 → 缓存面板锚点（滚动只变内容行，面板位置不变）
                self._scroll_anchor = (pal.grid[0][0][0] + offx, pal.grid[0][0][1] + offy)
            return find_swatch_rect(pal, target_rgb, offx, offy)
        return None

    def _palette_scroll_anchor(self) -> tuple[int, int]:
        """滚动锚点：绿框中心（屏幕坐标）。面板位置滚动不变，用缓存偏移换算（不截帧）。"""
        fr = self.driver._palette_frame
        if fr is not None:
            ox, oy = self.driver._last_off
            return (fr[0] + fr[2]) // 2 + ox, (fr[1] + fr[3]) // 2 + oy
        return self._scroll_anchor or (self.canvas.right + 80, self.canvas.top + 80)

    def _move_to_palette_center(self):
        """光标移到绿框中心（面板中心）——保证滚轮作用于面板。"""
        self.mouse.move(*self._palette_scroll_anchor())

    def _scroll_until_boundary(self, sign: int):
        """向 sign 方向直接滚动固定档数到顶/底，不做逐档判断（效率优先）。

        一次 move 到锚点后循环发滚轮（wheel 不移动光标），每档仅 0.1s——
        之前每档 scroll（内含 move 校验）+ 逐档截帧定位判可见行，慢。
        到边后继续滚无害（滚轮事件被忽略），scroll_count（默认 20）必到边。
        """
        direction = "上" if sign > 0 else "下"
        count = int(self.cfg.get("scroll_count", 20))
        step = int(self.cfg.get("scroll_step", 120))
        ax, ay = self._palette_scroll_anchor()
        self.mouse.move(ax, ay)  # 光标定位到面板（一次）
        print(f"  [滚动] {direction}滚 {count} 档到顶/底（锚点 {ax},{ay}）...")
        for _ in range(count):
            self._check_stop()
            self.mouse.wheel(sign * step)  # 纯滚轮，光标已在面板
        self.mouse.move(*self.park)  # 滚完移出，避免遮挡
        print(f"  [滚动] {direction}滚完成")

    def _scroll_to_top(self):
        """滚动调色盘到最顶（固定档数直接滚，不判断）。"""
        self._move_to_palette_center()
        self._scroll_until_boundary(+1)
        self._pal_at_top = True

    def _scroll_to_bottom(self):
        """翻到底（固定档数直接滚，不判断）。"""
        self._scroll_until_boundary(-1)
        self._pal_at_top = False

    def _scroll_to_color(self, idx: int) -> tuple[int, int]:
        """滚动调色板找目标色块，返回其屏幕中心坐标。

        检测当前可见视口（顶或底，上组留下）→ 找不到翻到**另一边界**再检测。
        `_pal_at_top` 状态跟踪避免空转（已在底不重复翻底）与漏检（翻底后
        下组目标在顶要翻回）。滚动动作一律固定档数直接滚，不逐档判断。
        """
        target_rgb = self.driver.palette.colors[idx]
        hexc = f"#{target_rgb[0]:02x}{target_rgb[1]:02x}{target_rgb[2]:02x}"
        rect = self._find_color_on_screen(target_rgb)
        if rect is not None:
            print(f"  [滚动] 目标色 {hexc} 当前可见 → 直接选色")
            return (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2
        # 当前视口没有 → 翻到另一边界再检测
        if self._pal_at_top is False:
            print(f"  [滚动] 目标色 {hexc} 底部视口未见，翻回顶部 ...")
            self._scroll_to_top()
        else:
            print(f"  [滚动] 目标色 {hexc} 顶部视口未见，翻到底部 ...")
            self._scroll_to_bottom()
        rect = self._find_color_on_screen(target_rgb)
        if rect is not None:
            return (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2
        raise RuntimeError(
            f"调色板顶部/底部均未找到目标颜色 #{hexc}")

    # ---------------- 填格 ----------------

    def _scan_done_colors(self) -> set[int]:
        """抓一帧全画布扫描：返回已完全填好（所有格=目标色）的颜色索引集合。

        中断续跑时：已完成的颜色组整体跳过——不滚动调色板、不选色、不点击。
        判定：画布 5 点采样 + safe_tol 容差（与 _fill_group 一致）。
        """
        self.mouse.move(*self.park)  # 光标移开，避免遮挡采样
        shot, offx, offy, cur, _ = self._locate()
        total, filled = {}, {}
        for step in self.plan.steps:
            if step.kind == "fill_cells":
                idx = step.color_index
                total[idx] = total.get(idx, 0) + len(step.cells)
                filled[idx] = 0
        if not total:
            return set()
        for step in self.plan.steps:
            if step.kind != "fill_cells":
                continue
            idx = step.color_index
            rgb = self.driver.palette.colors[idx]
            tol = int(self.driver.palette.safe_tol(rgb, idx))
            for (r, c) in step.cells:
                pts = sample_cell_points(shot, cur, offx, offy, r, c)
                if any(color_close(p, rgb, tol=tol) for p in pts):
                    filled[idx] += 1
        return {idx for idx in total if filled[idx] == total[idx]}

    def _check_window_visible(self):
        """窗口最小化时提示用户恢复（被完全遮挡属于用户责任）。"""
        if self.hwnd and ctypes.windll.user32.IsIconic(self.hwnd):
            print("提示: 游戏窗口已最小化，自动填色无法继续。请恢复窗口后按 Enter 继续...")
            try:
                input()
            except Exception:
                pass

    @staticmethod
    def _snake_segments(cells: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
        """连通块一次拖完：DFS 回溯蛇形路径。

        从最左上格出发沿相邻目标格深度遍历；无未访问邻居时**回溯**（拖动
        重复经过已访问格——同色重填无副作用，只经过集合内格绝不误填非目标
        格）。**段数 = 连通分量数**：连通块（L 形/十字/3×3）= 1 段一次拖完，
        分离块各 1 段。每步 4 邻格移动，不斜穿。
        """
        cells = set(cells)
        segments: list[list[tuple[int, int]]] = []
        while cells:
            start = min(cells)  # 最左上格
            path: list[tuple[int, int]] = [start]
            visited: set[tuple[int, int]] = {start}
            cur = start
            while True:
                nxt = None
                for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                    cand = (cur[0] + dr, cur[1] + dc)
                    if cand in cells and cand not in visited:
                        nxt = cand
                        break
                if nxt is not None:
                    visited.add(nxt)
                    path.append(nxt)
                    cur = nxt
                else:
                    # 回溯：在 path 里找还有未访问邻居的格 p，沿原路径逐格走回
                    # （每步相邻；经过的已访问格同色重填无害）
                    target = None
                    for i in range(len(path) - 2, -1, -1):
                        p = path[i]
                        if any((p[0] + dr, p[1] + dc) in cells
                               and (p[0] + dr, p[1] + dc) not in visited
                               for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0))):
                            target = i
                            break
                    if target is None:
                        break  # 本连通块走完
                    for k in range(len(path) - 2, target - 1, -1):
                        path.append(path[k])  # 逐格回退到 target
                    cur = path[target]
            cells -= visited
            segments.append(path)
        return segments

    def _fill_group(self, cells, rgb, color_index: int | None = None) -> None:
        """整组填色（滑动填色 + 点击）。填前先抓一帧，跳过已填正确（=目标色）的格子。

        判定用画布 5 点采样 + safe_tol 容差（导航器缩略图颜色与画布不同，
        只可判"是否画了"，不可判颜色）。错误颜色的格子不判红——反正会被
        覆盖。跳过的格子计入已完成进度。

        填格：`_snake_segments` 把待填格切成蛇形路径**拖动**连填（连通块一次
        拖完，画布支持拖动），单格照常点击。
        """
        self._check_window_visible()
        self.mouse.move(*self.park)  # 光标移开，避免遮挡检查采样
        shot, offx, offy, cur, _ = self._locate()
        tol = int(self.driver.palette.safe_tol(rgb, color_index)) if color_index is not None else 24
        pending, done = [], 0
        for (r, c) in cells:
            pts = sample_cell_points(shot, cur, offx, offy, r, c)
            if any(color_close(p, rgb, tol=tol) for p in pts):
                done += 1  # 已填且颜色正确 → 跳过
            else:
                pending.append((r, c))
        total = len(cells)
        self.progress_cb(done, total)
        drag_interval = float(self.cfg.get("drag_interval", 0.02))
        for seg in self._snake_segments(pending):
            self._check_stop()
            if len(seg) == 1:
                (r, c) = seg[0]
                cx, cy = cur.cell_center(r, c)
                self.mouse.click(cx, cy)
                done += 1
            else:
                # 连续段：按住拖动连填，每格实时更新进度
                # （按段内已拖过唯一坐标计——蛇形路径含回溯重复格）
                pts = [cur.cell_center(r, c) for (r, c) in seg]
                filled_pts = set()

                def step(x, y):
                    self._check_stop()
                    filled_pts.add((x, y))
                    self.progress_cb(done + len(filled_pts), total)

                self.mouse.drag(pts, interval=drag_interval, on_step=step)
                done += len(filled_pts)
            self.mouse.move(*self.park)  # 移开格子，避免光标遮住画布/缩略图
            self.progress_cb(done, total)

    # ---------------- 校验修复 ----------------

    def repair(self, errors: dict) -> None:
        """校验发现的错误格自动修复：按目标色分组，滚动选色 + 滑动填格。

        errors = {color_index: [(r,c),...]}（verify_pass 返回）。复用滑动填色
        （_fill_segments），_fill_group 内部重采样会跳过已正确格。
        """
        for idx, cells in sorted(errors.items()):
            self._check_stop()
            rgb = self.driver.palette.colors[idx]
            hexc = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
            print(f"  [修复] {hexc} 错误 {len(cells)} 格 → 自动选色填格")
            cx, cy = self._scroll_to_color(idx)
            self.mouse.click(cx, cy)  # 选中该色
            self.mouse.move(*self.park)
            time.sleep(0.05)
            self._fill_group(cells, rgb, idx)

    # ---------------- 主流程 ----------------

    def run(self) -> None:
        """执行整个绘制计划（不逐格验证；全部画完由 cli 末尾 verify_and_wait 校验）。

        ① **推游戏到前台**（SendInput 注入在游戏非前台时无效，须先激活窗口）。
        ② **滚动调色盘到顶**（优先级最高：光标到绿框中心、滚到最顶，初始滚动位置无关）。
        ③ 全画布校验：已完全填好的颜色组整体跳过（不选色、不点击，中断续跑效率）。
        ④ 逐组选色填格。结束光标归位 park（校验阶段采样不被遮挡）。
        """
        if self.hwnd:
            bring_to_front(self.hwnd)
            time.sleep(0.5)  # 等窗口激活/前台切换完成
        self._scroll_to_top()  # 第二步：滚动归位
        done_colors = self._scan_done_colors()
        if done_colors:
            names = [f"#{self.driver.palette.colors[i][0]:02x}{self.driver.palette.colors[i][1]:02x}{self.driver.palette.colors[i][2]:02x}"
                     for i in sorted(done_colors)]
            print(f"  [跳过] {len(done_colors)} 个颜色组已全部填好: {names}")
        for step in self.plan.steps:
            self._check_stop()
            if step.kind == "select_color":
                if step.color_index in done_colors:
                    continue  # 整组已完成 → 不选色
                self.color_cb(step.color_index)
                cx, cy = self._scroll_to_color(step.color_index)
                self.mouse.click(cx, cy)  # 选中该色
                self.mouse.move(*self.park)  # 移出调色板，避免遮挡后续定位
                time.sleep(0.05)
            elif step.kind == "fill_cells":
                if step.color_index in done_colors:
                    self.progress_cb(len(step.cells), len(step.cells))  # 整组计完成
                    continue
                rgb = self.driver.palette.colors[step.color_index]
                self._fill_group(step.cells, rgb, step.color_index)
        self.mouse.move(*self.park)  # 进校验前光标归位
