"""IxPaint 快速自检：不碰屏幕的纯逻辑回归（调 cli 内部函数 + AutoFiller mock）。

用法:
  python selftest.py             # 全部自检
  python selftest.py --syntax    # 只查全部 py 语法
  python selftest.py --plan      # 只测 图片→绘制计划（convert/plan/skip/targets）
  python selftest.py --sink      # 只测 _OverlaySink 回调
  python selftest.py --auto      # 只测 AutoFiller（mock driver/mouse：滚动/填格/跳过）

退出码: 0=全过, 1=有失败。失败时打印具体断言。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_PASS = []
_FAIL = []


def _check(name: str, fn):
    try:
        fn()
        _PASS.append(name)
        print(f"  [PASS] {name}")
    except AssertionError as e:
        _FAIL.append((name, e))
        print(f"  [FAIL] {name}: {e}")
    except Exception as e:
        _FAIL.append((name, e))
        print(f"  [FAIL] {name}: {type(e).__name__}: {e}")


# ---------------- 语法 ----------------

def _syntax():
    import ast

    files = ["cli.py", "config.py", "selftest.py"]
    files += [f"core/{f}" for f in os.listdir("core") if f.endswith(".py")]
    files += [f"vision/{f}" for f in os.listdir("vision") if f.endswith(".py")]
    for f in files:
        ast.parse(open(f, encoding="utf-8").read())
    print(f"  语法检查 {len(files)} 个文件 OK")


# ---------------- 图片 → 计划 ----------------

def _plan():
    import tempfile

    from cli import _build_grid_targets, _skip_default_cells
    from core.convert import load_and_map
    from core.palette import Palette
    from core.plan import generate_plan
    from PIL import Image

    cfg = json.load(open("config.json", encoding="utf-8"))
    palette = Palette.from_hex_list(cfg["palette"]["colors"])
    columns = cfg["palette"]["columns"]

    # 4×4 彩图（红/蓝/白），居中放 24×24
    img = Image.new("RGB", (4, 4), (255, 255, 255))
    img.putpixel((0, 0), (211, 47, 54))    # 调色板 #d32f36
    img.putpixel((1, 0), (156, 10, 0))     # #9c0a00
    img.putpixel((2, 0), (214, 12, 74))    # #d60c4a
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    img.save(tmp.name)
    img.close()  # 释放句柄（Windows 下否则 unlink 报 PermissionError）
    try:
        indices = load_and_map(tmp.name, palette)
        assert indices.shape == (24, 24), indices.shape
        plan = generate_plan(indices, columns=columns)
        assert plan.colors_used >= 2, plan.colors_used   # 红/蓝至少两组
        # 每组 select_color + fill_cells 成对
        kinds = [s.kind for s in plan.steps]
        assert kinds[::2] == ["select_color"] * (len(kinds) // 2), kinds
        assert kinds[1::2] == ["fill_cells"] * (len(kinds) // 2), kinds
        # targets 与 indices 一致
        targets = _build_grid_targets(indices)
        assert len(targets) == 24 * 24
        # 跳过默认色（白色）
        plan2, skipped = _skip_default_cells(plan, palette, cfg)
        assert skipped >= 0 and plan2.colors_used <= plan.colors_used
    finally:
        import gc
        gc.collect()  # 回收 Image.open 懒加载句柄（Windows 下 unlink 需要）
        try:
            os.unlink(tmp.name)
        except OSError:
            pass  # temp 残留无害，不因清理失败挂测试

    # 尺寸校验：>24 报错
    from core.convert import GRID_SIZE
    big = Image.new("RGB", (GRID_SIZE + 1, GRID_SIZE + 1), (0, 0, 0))
    tmp2 = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    big.save(tmp2.name)
    big.close()
    try:
        try:
            load_and_map(tmp2.name, palette)
            raise AssertionError(">24×24 应抛 ValueError")
        except ValueError:
            pass
    finally:
        import gc
        gc.collect()
        try:
            os.unlink(tmp2.name)
        except OSError:
            pass


# ---------------- _OverlaySink ----------------

def _sink():
    from cli import _OverlaySink
    from core.palette import Palette

    cfg = json.load(open("config.json", encoding="utf-8"))
    palette = Palette.from_hex_list(cfg["palette"]["colors"])

    class MockOv:
        def __init__(self):
            self.log = []
        def set_progress(self, t): self.log.append(("progress", t))
        def set_notice(self, t): self.log.append(("notice", t))
        def set_palette_highlight(self, t): self.log.append(("pal_hl", t))
        def set_palette_frame(self, t): self.log.append(("pal_frame", t))
        def set_cells_state(self, t): self.log.append(("cells", t))
        def set_verify_errors(self, t): self.log.append(("verify", t))
        def update(self): pass

    sink = _OverlaySink(MockOv(), palette)
    sink.hexc = "#ff0000"
    sink.progress(3, 10)
    sink.scroll_notice(False)
    sink.scroll_notice(True)
    sink.pal_pos((1, 2, 3, 4))
    sink.pal_frame((5, 6, 7, 8))
    sink.cells_state({"green": [(0, 0)]})
    sink.verify_state({})
    sink.verify_state({1: [(0, 0)]})
    sink.verify_state({1: [(0, 0)]})   # 相同不重复打印（仅验证不崩）
    sink.verify_state({})
    assert sink.ov.log[0] == ("progress", "进度: 3/10")
    assert sink.ov.log[1] == ("notice", "调色板中未找到颜色 #ff0000，请滚动调色板")
    assert sink.ov.log[-1] == ("verify", {})


# ---------------- AutoFiller（mock） ----------------

_AUTO_CFG = None
_AUTO_MAX_ROW = 3


def _auto_palette():
    global _AUTO_CFG
    if _AUTO_CFG is None:
        from core.palette import Palette

        cfg = json.load(open("config.json", encoding="utf-8"))
        cfg = dict(cfg)
        cfg["input"] = {"click_interval": 0.04, "scroll_step": 120, "scroll_count": 20}
        _AUTO_CFG = (cfg, Palette.from_hex_list(cfg["palette"]["colors"]))
    return _AUTO_CFG


def _auto_canvas():
    from vision.locate import CanvasInfo

    return CanvasInfo(left=100, top=100, right=244, bottom=244, rows=24, cols=24,
                      h_lines=[100 + i * 6 for i in range(25)],
                      v_lines=[100 + i * 6 for i in range(25)])


class _FakeDriver:
    """mock driver：可见调色板行可编程，供 AutoFiller 纯逻辑测试。"""

    def __init__(self, shot):
        from core.palette import Palette

        _, pal = _auto_palette()
        self.palette = pal
        self.columns = 4
        self.visible_top = 0
        self.canvas = _auto_canvas()
        self._nav_rect = None
        self._palette_frame = (1827, 273, 2375, 1315)
        self._last_off = (0, 0)
        self._shot = shot

    def _grab_with_canvas(self):
        return self._shot, (0, 0)

    def _locate_canvas(self, shot, offx, offy):
        return self.canvas

    def _locate_palette(self, shot):
        from vision.locate import PaletteInfo

        top = min(self.visible_top, _AUTO_MAX_ROW)
        rows = min(3, _AUTO_MAX_ROW - top + 1)
        grid, colors = [], []
        for r in range(rows):
            rt = top + r
            grid.append([(1856 + i * 110, 300 + r * 120) for i in range(4)])
            colors.append([tuple(reversed(c)) for c in self.palette.colors[rt * 4:rt * 4 + 4]])
        return PaletteInfo(grid=grid, colors=colors, swatch_w=102, swatch_h=107)

    def palette_visible_range(self, pal):
        t = min(self.visible_top, _AUTO_MAX_ROW)
        return (t, min(_AUTO_MAX_ROW, t + 2))


class _FakeMouse:
    def __init__(self, driver):
        self.driver = driver
        self.moves, self.clicks, self.scrolls, self.drags = [], [], [], []

    def move(self, x, y):
        self.moves.append((x, y))

    def click(self, x, y):
        self.clicks.append((x, y))

    def scroll(self, steps, x, y):
        self.scrolls.append(steps)
        self.driver.visible_top = max(0, min(_AUTO_MAX_ROW + 1,
                                             self.driver.visible_top + (-1 if steps > 0 else 1)))

    def wheel(self, steps):
        self.scrolls.append(steps)
        self.driver.visible_top = max(0, min(_AUTO_MAX_ROW + 1,
                                             self.driver.visible_top + (-1 if steps > 0 else 1)))

    def drag(self, points, interval=0.02, on_step=None):
        self.drags.append(list(points))
        if on_step:
            on_step()


def _cell_shot(cells_rgb):
    s = np.full((300, 300, 3), 255, np.uint8)
    for (r, c), rgb in cells_rgb.items():
        x0, y0 = 100 + c * 6, 100 + r * 6
        s[y0:y0 + 6, x0:x0 + 6] = rgb[::-1]
    return s


def _auto():
    from core.plan import DrawPlan, PlanStep
    from vision.autofill import AutoFiller

    cfg, pal = _auto_palette()

    # 1. 启动归位固定 scroll_count 档
    fd = _FakeDriver(_cell_shot({})); fd.visible_top = 2
    fm = _FakeMouse(fd)
    f = AutoFiller(fd, fm, fd.canvas, DrawPlan([], 0), cfg, screen=(500, 400))
    f._scroll_to_top()
    assert len(fm.scrolls) == 20 and fd.visible_top == 0 and f._pal_at_top is True

    # 2. 翻底（目标在底部）+ 状态
    fd2 = _FakeDriver(_cell_shot({})); fd2.visible_top = 0
    fm2 = _FakeMouse(fd2)
    f2 = AutoFiller(fd2, fm2, fd2.canvas, DrawPlan([], 0), cfg, screen=(500, 400))
    f2._pal_at_top = True
    cx, cy = f2._scroll_to_color(14)   # 行3 列2
    assert f2._pal_at_top is False and (cx, cy) == (2076, 300), (cx, cy)

    # 3. 翻回顶
    fd3 = _FakeDriver(_cell_shot({})); fd3.visible_top = _AUTO_MAX_ROW
    fm3 = _FakeMouse(fd3)
    f3 = AutoFiller(fd3, fm3, fd3.canvas, DrawPlan([], 0), cfg, screen=(500, 400))
    f3._pal_at_top = False
    cx, cy = f3._scroll_to_color(0)
    assert f3._pal_at_top is True and (cx, cy) == (1856, 300)

    # 4. 已填正确格跳过 + 错误色覆盖 + 滑动填色
    from vision.autofill import AutoFiller as _AF

    tgt = pal.colors[0]
    shot = _cell_shot({(0, 0): tgt, (0, 1): (255, 0, 0)})
    fd4 = _FakeDriver(shot)
    fm4 = _FakeMouse(fd4)
    f4 = AutoFiller(fd4, fm4, fd4.canvas, DrawPlan([], 0), cfg, screen=(500, 400))
    prog = []
    f4.progress_cb = lambda d, t: prog.append((d, t))
    # 同行连续段 (0,1)(0,2) → 拖动；单格 (1,1) → 点击；(0,0) 已填跳过
    f4._fill_group([(0, 0), (0, 1), (0, 2), (1, 1)], tgt, 0)
    assert len(fm4.drags) == 1, fm4.drags
    assert fm4.drags[0] == [(109, 103), (115, 103)], fm4.drags[0]  # 拖动段 (0,1)(0,2)
    assert (103, 103) not in fm4.clicks, "已填 (0,0) 不点击"
    assert (109, 109) in fm4.clicks, "单格 (1,1) 点击"
    assert prog == [(1, 4), (3, 4), (4, 4)], prog

    # 4b. 段切分：横向/纵向取优
    segs = _AF._fill_segments([(0, 0), (0, 1), (0, 3), (1, 0), (2, 5), (2, 6), (2, 8)])
    assert segs == [[(0, 0), (0, 1)], [(0, 3)], [(1, 0)], [(2, 5), (2, 6)], [(2, 8)]], segs
    assert _AF._fill_segments([]) == []
    assert _AF._fill_segments([(3, 7)]) == [[(3, 7)]]
    # 纵向连续（1 列×3 行）：横向切=3 单格，纵向切=1 段 → 选纵向
    vsegs = _AF._fill_segments([(0, 1), (1, 1), (2, 1)])
    assert vsegs == [[(0, 1), (1, 1), (2, 1)]], vsegs
    # 横向连续（1 行×3 列）：选横向 1 段
    hsegs = _AF._fill_segments([(0, 0), (0, 1), (0, 2)])
    assert hsegs == [[(0, 0), (0, 1), (0, 2)]], hsegs
    print("  [分段] 横/纵向取优切分 OK")

    # 4d. 纵向拖动：1 列×3 行 → 单次纵向拖动
    shot4d = _cell_shot({})
    fd4d = _FakeDriver(shot4d)
    fm4d = _FakeMouse(fd4d)
    f4d = AutoFiller(fd4d, fm4d, fd4d.canvas, DrawPlan([], 0), cfg, screen=(500, 400))
    f4d._fill_group([(0, 1), (1, 1), (2, 1)], tgt, 0)
    assert len(fm4d.drags) == 1, fm4d.drags
    assert fm4d.drags[0] == [(109, 103), (109, 109), (109, 115)], fm4d.drags[0]  # 纵向 (c=1, r=0..2)
    assert not fm4d.clicks

    # 4c. 全组未填同行 3 连 → 单次拖动
    shot4c = _cell_shot({})
    fd4c = _FakeDriver(shot4c)
    fm4c = _FakeMouse(fd4c)
    f4c = AutoFiller(fd4c, fm4c, fd4c.canvas, DrawPlan([], 0), cfg, screen=(500, 400))
    f4c._fill_group([(0, 0), (0, 1), (0, 2)], tgt, 0)
    assert len(fm4c.drags) == 1 and len(fm4c.drags[0]) == 3 and not fm4c.clicks, (fm4c.drags, fm4c.clicks)

    # 5. 全组已填 → 0 点击/拖动
    shot5 = _cell_shot({(0, 0): tgt, (0, 1): tgt})
    fd5 = _FakeDriver(shot5)
    fm5 = _FakeMouse(fd5)
    f5 = AutoFiller(fd5, fm5, fd5.canvas, DrawPlan([], 0), cfg, screen=(500, 400))
    f5._fill_group([(0, 0), (0, 1)], tgt, 0)
    assert not fm5.clicks

    # 6. 完整 run（滚动→选色→填格→已填组跳过）
    shot6 = _cell_shot({(0, 0): tgt, (0, 1): tgt})   # 组0 全填好
    fd6 = _FakeDriver(shot6); fd6.visible_top = 2
    fm6 = _FakeMouse(fd6)
    plan6 = DrawPlan([
        PlanStep("select_color", 0), PlanStep("fill_cells", 0, [(0, 0), (0, 1)]),
        PlanStep("select_color", 14), PlanStep("fill_cells", 14, [(1, 0), (1, 1)]),
    ], 2)   # 组2 色14 在行3（底部）→ 触发翻底
    f6 = AutoFiller(fd6, fm6, fd6.canvas, plan6, cfg, screen=(500, 400))
    f6.run()
    up = sum(1 for s in fm6.scrolls if s > 0)
    down = sum(1 for s in fm6.scrolls if s < 0)
    assert up == 20 and down == 20, (up, down)   # 启动归位 + 翻底
    # 组0 全填好跳过；组2(色14) 选色1 次点击 + (1,0)(1,1) 同行相邻 1 次拖动
    assert len(fm6.clicks) == 1 and fm6.clicks[0] == (2076, 300), fm6.clicks
    assert len(fm6.drags) == 1 and fm6.drags[0] == [(103, 109), (109, 109)], fm6.drags
    assert (103, 103) not in fm6.clicks and (109, 103) not in fm6.clicks  # 组0 未点


# ---------------- main ----------------

def main():
    parser = argparse.ArgumentParser(description="IxPaint 快速自检（不碰屏幕）")
    parser.add_argument("--syntax", action="store_true", help="只查语法")
    parser.add_argument("--plan", action="store_true", help="只测 图片→绘制计划")
    parser.add_argument("--sink", action="store_true", help="只测 _OverlaySink")
    parser.add_argument("--auto", action="store_true", help="只测 AutoFiller（mock）")
    args = parser.parse_args()

    only = [k for k in ("syntax", "plan", "sink", "auto") if getattr(args, k)]
    if not only:
        only = ["syntax", "plan", "sink", "auto"]

    for name in only:
        print(f"=== {name} ===")
        _check(name, {"syntax": _syntax, "plan": _plan, "sink": _sink, "auto": _auto}[name])
        print()

    print(f"结果: {len(_PASS)} 通过, {len(_FAIL)} 失败")
    if _FAIL:
        print("失败项:")
        for name, err in _FAIL:
            print(f"  - {name}: {err}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
