"""奇象巡展绘画助手 — 图片转画布像素方案 + 引导式绘制。

用法:
  python cli.py <图片路径>        # 引导式绘制（主命令，图片须已缩放为 24×24）
  python cli.py <图片路径> --auto              # 自动填色（SendInput 自动点击，游戏须可见）
  python cli.py <图片路径> --debug            # 调试模式：持续输出标注截图+采样数据
  python cli.py <图片路径> --debug --debug-every 0.5   # 截图间隔 0.5s
"""
from __future__ import annotations

import argparse
import datetime
import os
import sys

from config import load_config
from core.convert import GRID_SIZE, load_and_map
from core.palette import Palette
from core.plan import generate_plan
from vision.driver import Driver
from vision.input import Mouse, is_admin
from vision.overlay import Overlay


def _load_plan(img_path: str, cfg: dict):
    """读取 24×24 图片 → 调色板映射 → 绘制计划。

    返回 (indices, plan, palette)。
    """
    palette = Palette.from_hex_list(cfg["palette"]["colors"])
    indices = load_and_map(img_path, palette)
    # UID 区域参与绘制；需要排除时设 config canvas.skip_uid_areas = true
    exclude = _uid_exclude_cells(cfg) if cfg.get("canvas", {}).get("skip_uid_areas", False) else set()
    plan = generate_plan(indices, columns=cfg["palette"]["columns"], exclude=exclude)
    return indices, plan, palette


def _uid_exclude_cells(cfg: dict) -> set[tuple[int, int]]:
    from vision.uid import area_to_cells

    areas = cfg.get("canvas", {}).get("uid_areas", [])
    return area_to_cells([tuple(a) for a in areas]) if areas else set()


def _build_grid_targets(indices) -> dict:
    """(24,24) 颜色索引矩阵 → {(r,c): 调色板索引}，全画布每格目标色。"""
    return {(r, c): int(indices[r, c])
            for r in range(indices.shape[0]) for c in range(indices.shape[1])}


class _OverlaySink:
    """把叠加层更新收敛为类方法，供 driver 检测循环回调（进度/提示/高亮）。"""

    def __init__(self, ov, palette):
        self.ov = ov
        self.palette = palette
        self.hexc = ""  # 当前颜色组 hex（滚动提示用，每轮循环设置）
        self._last_err_count = -1

    # ---- 填格阶段回调 ----
    def progress(self, done, total):
        print(f"    进度: {done}/{total}")
        self.ov.set_progress(f"进度: {done}/{total}")
        self.ov.update()

    def scroll_notice(self, visible):
        if not visible:
            self.ov.set_notice(f"调色板中未找到颜色 {self.hexc}，请滚动调色板")
        else:
            self.ov.set_notice(None)
        self.ov.update()

    def pal_pos(self, rect):
        self.ov.set_palette_highlight(rect)
        self.ov.update()

    def pal_frame(self, rect):
        self.ov.set_palette_frame(rect)
        self.ov.update()

    def cells_state(self, states):
        self.ov.set_cells_state(states)
        self.ov.update()

    # ---- 校验阶段回调 ----
    def verify_state(self, errors):
        if not errors:
            if self._last_err_count != 0:
                print("  校验通过! 全部颜色正确")
                self._last_err_count = 0
            self.ov.set_verify_errors({})
        else:
            total = sum(len(v) for v in errors.values())
            if total != self._last_err_count:
                print(f"  [!] 发现 {total} 格颜色异常:")
                for idx, cells in errors.items():
                    hx = f"#{self.palette.colors[idx][0]:02x}{self.palette.colors[idx][1]:02x}{self.palette.colors[idx][2]:02x}"
                    print(f"      {hx}: {len(cells)} 格 {cells[:6]}{'...' if len(cells) > 6 else ''}")
                self._last_err_count = total
            self.ov.set_verify_errors(errors)
        self.ov.update()

    def verify_pal_pos(self, rect):
        self.ov.set_palette_highlight(rect)
        self.ov.update()


def _skip_default_cells(plan, palette, cfg):
    """跳过画布默认色（白色）格子：画布本来就是白的，无需绘制。"""
    from core.plan import DrawPlan

    if not cfg.get("canvas", {}).get("skip_default_color", True):
        return plan, 0
    default_rgb = tuple(int(cfg.get("canvas", {}).get("default_color", "#ffffff").lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
    skipped = 0
    skip_colors = set()
    for s in plan.steps:
        if s.kind == "fill_cells" and palette.colors[s.color_index] == default_rgb:
            skip_colors.add(s.color_index)
    new_steps = []
    for s in plan.steps:
        if s.color_index in skip_colors:
            if s.kind == "fill_cells":
                skipped += len(s.cells)
            continue
        new_steps.append(s)
    colors_used = plan.colors_used - len(skip_colors)
    return DrawPlan(steps=new_steps, colors_used=colors_used, excluded_cells=plan.excluded_cells), skipped


def main():
    parser = argparse.ArgumentParser(
        description="IxPaint · 奇象巡展绘画助手 — 引导式绘制")
    parser.add_argument("img_path", nargs="?", help="≤24×24 图片路径（与 -t 二选一）")
    parser.add_argument("-t", "--text", default=None,
                        help="直接输入文字，渲染为像素图（需 fusion-pixel-font 字体）")
    parser.add_argument("--auto", action="store_true",
                        help="自动填色：程序自动滚动调色板选色并点击填格（需管理员权限，游戏窗口保持可见）")
    parser.add_argument("--debug", action="store_true",
                        help="调试模式：持续输出带标注的调试截图与每格采样数据")
    parser.add_argument("--debug-every", type=float, default=1.0,
                        help="调试截图保存间隔（秒），默认 1.0；判定状态变化时会立即保存")
    parser.add_argument("--debug-out", default=None,
                        help="调试输出目录，默认 output/debug/<时间戳>")
    args = parser.parse_args()

    if not args.img_path and not args.text:
        parser.error("请提供图片路径或 -t 文字")
    if args.img_path and args.text:
        parser.error("图片路径和 -t 不能同时使用")

    cfg = load_config()
    palette = Palette.from_hex_list(cfg["palette"]["colors"])

    if args.text:
        from core.text import text_to_image

        print(f"文字转图: \"{args.text}\"")
        indices = text_to_image(args.text, palette)
        from core.plan import generate_plan

        exclude = _uid_exclude_cells(cfg) if cfg.get("canvas", {}).get("skip_uid_areas", False) else set()
        plan = generate_plan(indices, columns=cfg["palette"]["columns"], exclude=exclude)
    else:
        try:
            indices, plan, palette = _load_plan(args.img_path, cfg)
        except ValueError as e:
            print(f"错误: {e}")
            sys.exit(1)
    plan, skipped = _skip_default_cells(plan, palette, cfg)

    debug = None
    if args.debug:
        from vision.debug import DebugRecorder

        out_dir = args.debug_out or os.path.join(
            "output", "debug", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
        debug = DebugRecorder(out_dir, every_sec=args.debug_every, palette=palette)

    print("正在定位画布与调色板...")
    driver = Driver(palette, cfg, debug=debug)
    canvas, pal = driver.locate()
    if canvas is None:
        print("错误: 未识别到画布网格。请确认游戏画布界面可见。")
        sys.exit(1)
    if pal is None:
        print("警告: 未识别到调色板。")
    print(f"画布: {canvas.cols}x{canvas.rows}")
    print(f"颜色组: {plan.colors_used} 组, 绘制 {sum(len(s.cells) for s in plan.steps if s.kind == 'fill_cells')} 格")
    if skipped:
        print(f"(跳过 {skipped} 个白色格子 — 画布默认色，无需绘制)")

    # ---- 叠加层（画布/调色板区域外全透明） ----
    import mss

    with mss.MSS() as sct:
        mon = sct.monitors[1]
        sw, sh = mon["width"], mon["height"]

    # 调色盘面板边框（绿框，与 debug_palette.py / AutoFiller 一致；
    # driver._locate_palette 已缓存 find_palette_frame 结果，转屏幕坐标）
    palette_rect = driver.palette_frame_screen()

    ov = Overlay(sw, sh, (canvas.left, canvas.top, canvas.right, canvas.bottom),
                 palette_rect, base_image_path=None, alpha=1.0)
    sink = _OverlaySink(ov, palette)

    # 每格中心画目标色小块（白色默认色跳过）
    ov.set_targets(_build_grid_targets(indices), cfg["palette"]["colors"])
    ov.update()
    print("叠加层已启动（红框=调色板当前色，黄框=画布目标格子，可随时关闭本窗口结束）\n")

    def cell_list_for(idx: int) -> list:
        for s in plan.steps:
            if s.kind == "fill_cells" and s.color_index == idx:
                return list(s.cells)
        return []

    try:
        if args.auto:
            # ---- 自动填色：程序自动滚动选色 + 点击填格 ----
            from vision.autofill import AutoFiller

            mouse = Mouse(click_interval=cfg.get("input", {}).get("click_interval", 0.04))
            if not is_admin():
                print("警告: 当前不是管理员权限。若游戏以管理员运行，SendInput 注入会被系统拦截。")
            print("自动填色开始（请保持游戏窗口可见；Ctrl+C 随时中止）...\n")

            def auto_color(idx: int):
                rgb = palette.colors[idx]
                row, col = idx // 4, idx % 4
                print(f"[颜色组] #{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x} — 自动选择调色板第{row + 1}行第{col + 1}列")

            filler = AutoFiller(driver, mouse, canvas, plan, cfg,
                                progress_cb=sink.progress,
                                color_cb=auto_color,
                                palette_frame_cb=sink.pal_frame,
                                screen=(sw, sh))
            filler.run()  # 不逐格验证；全部画完由下方 verify_and_wait 统一校验
        else:
            for step in plan.steps:
                if step.kind == "select_color":
                    # 高亮当前颜色组（红框=调色板当前色，黄框=画布目标格子），不等待
                    idx = step.color_index
                    rgb = palette.colors[idx]
                    cells = cell_list_for(idx)
                    ov.set_state(idx, cells)
                    ov.update()
                    row, col = idx // 4, idx % 4
                    print(f"[颜色组] #{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x} — 请选择该色（红框色块，调色板第{row + 1}行第{col + 1}列）并填充黄色格子")
                elif step.kind == "fill_cells":
                    rgb = palette.colors[step.color_index]
                    total = len(step.cells)
                    sink.hexc = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
                    # 整组扫描：检测高亮格子是否都变为目标色（用户自由操作，程序只监控）
                    # 同时监控调色板可见性：目标颜色不在可见范围时在叠加层提示滚动
                    if driver.wait_for_group_filled(
                        canvas, step.cells, rgb, timeout=600,
                        progress_cb=sink.progress,
                        color_index=step.color_index,
                        scroll_notice_cb=sink.scroll_notice,
                        palette_pos_cb=sink.pal_pos,
                        state_cb=sink.cells_state,
                        grid_targets=_build_grid_targets(indices),
                    ):
                        ov.set_progress(None)
                        ov.update()
                        print(f"  [OK] 全部 {total} 格完成，切换下一颜色")
                    else:
                        print(f"  [!!] 600 秒未完成，继续下一颜色组")
    except KeyboardInterrupt as e:
        from vision.autofill import StopRequested

        if isinstance(e, StopRequested):
            print("\n已按 F8 停止")
        else:
            print("\n已中止 (Ctrl+C)")
        ov.close()
        ov.update()
        if debug:
            debug.finish()
        sys.exit(130)

    # 全部完成后校验：发现错误自动修复（重填），最多 3 轮；仍错则保持高亮等手动/Enter
    print()
    if args.auto:
        repair_filler = filler
    else:
        from vision.autofill import AutoFiller

        mouse = Mouse(click_interval=cfg.get("input", {}).get("click_interval", 0.04))
        repair_filler = AutoFiller(driver, mouse, canvas, plan, cfg,
                                   progress_cb=sink.progress, screen=(sw, sh))
    max_repair = 3
    grid_targets = _build_grid_targets(indices)
    for attempt in range(max_repair + 1):
        errors = driver.verify_pass(canvas, grid_targets,
                                    palette_pos_cb=sink.verify_pal_pos,
                                    state_cb=sink.verify_state)
        if errors is None:
            break  # 用户按 Enter 中止
        if not errors:
            break  # 校验通过
        if attempt >= max_repair:
            print(f"  [!!] 自动修复 {max_repair} 轮仍未通过，请按高亮手动修复（按 Enter 结束）")
            driver.verify_and_wait(canvas, grid_targets,
                                   palette_pos_cb=sink.verify_pal_pos,
                                   state_cb=sink.verify_state)
            break
        print(f"  自动修复第 {attempt + 1} 轮 ...")
        repair_filler.repair(errors)
    # 清除所有高亮标签，只保留画布边框(frame)和目标色(targets)
    for tag in ("hl", "cs", "pal_hl", "verify", "notice", "progress"):
        ov._del_tag(tag)
    ov.update()

    ov.close()
    ov.update()
    if debug:
        debug.finish()
    print("\n绘制完成!")


if __name__ == "__main__":
    main()
