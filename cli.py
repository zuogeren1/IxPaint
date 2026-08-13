"""奇象巡展绘画助手 — 图片转画布像素方案 + 引导式绘制。

用法:
  python cli.py <图片路径>        # 引导式绘制（主命令，图片须已缩放为 24×24）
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
        debug = DebugRecorder(out_dir, every_sec=args.debug_every,
                              colors=list(palette.colors))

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

    palette_rect = None
    if pal:
        pl = pal.grid[0][0][0] - pal.swatch_w // 2
        pt = pal.grid[0][0][1] - pal.swatch_h // 2
        pr = pal.grid[0][-1][0] + pal.swatch_w // 2
        pb = pal.grid[-1][0][1] + pal.swatch_h // 2
        palette_rect = (pl, pt, pr, pb)

    ov = Overlay(sw, sh, (canvas.left, canvas.top, canvas.right, canvas.bottom),
                 palette_rect, base_image_path=None, alpha=1.0)

    # 每格中心画目标色小块（白色默认色跳过）
    grid_targets_all = {(r, c): int(indices[r, c]) for r in range(indices.shape[0]) for c in range(indices.shape[1])}
    ov.set_targets(grid_targets_all, cfg["palette"]["colors"])
    ov.update()
    print("叠加层已启动（红框=调色板当前色，黄框=画布目标格子，可随时关闭本窗口结束）\n")

    def cell_list_for(idx: int) -> list:
        for s in plan.steps:
            if s.kind == "fill_cells" and s.color_index == idx:
                return list(s.cells)
        return []

    try:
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
                hexc = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
                # 整组扫描：检测高亮格子是否都变为目标色（用户自由操作，程序只监控）
                # 同时监控调色板可见性：目标颜色不在可见范围时在叠加层提示滚动
                def scroll_notice(visible: bool):
                    if not visible:
                        ov.set_notice(f"调色板中未找到颜色 {hexc}，请滚动调色板")
                    else:
                        ov.set_notice(None)
                    ov.update()

                def pal_pos(rect):
                    ov.set_palette_highlight(rect)  # 红框跟随滚动位置
                    ov.update()

                def progress(d, t):
                    print(f"    进度: {d}/{t}")
                    ov.set_progress(f"进度: {d}/{t}")
                    ov.update()

                def cells_state(states):
                    ov.set_cells_state(states)
                    ov.update()

                # 全画布每格目标色索引（错误高亮检测用）
                grid_targets = {}
                for r in range(indices.shape[0]):
                    for c in range(indices.shape[1]):
                        grid_targets[(r, c)] = int(indices[r, c])

                if driver.wait_for_group_filled(
                    canvas, step.cells, rgb, timeout=600,
                    progress_cb=progress,
                    color_index=step.color_index,
                    scroll_notice_cb=scroll_notice,
                    palette_pos_cb=pal_pos,
                    state_cb=cells_state,
                    grid_targets=grid_targets,
                ):
                    ov.set_progress(None)
                    ov.update()
                    print(f"  [OK] 全部 {total} 格完成，切换下一颜色")
                else:
                    print(f"  [!!] 600 秒未完成，继续下一颜色组")
    except KeyboardInterrupt:
        print("\n已中止 (Ctrl+C)")
        ov.close()
        ov.update()
        if debug:
            debug.finish()
        sys.exit(130)

    # 全部完成后校验（持续轮询，调色板高亮实时跟踪）
    grid_targets = {}
    for r in range(indices.shape[0]):
        for c in range(indices.shape[1]):
            grid_targets[(r, c)] = int(indices[r, c])
    print()

    last_err_count = [-1]  # mutable for closure

    def verify_state(errors: dict):
        if not errors:
            if last_err_count[0] != 0:
                print("  校验通过! 全部颜色正确")
                last_err_count[0] = 0
            ov.set_verify_errors({})
        else:
            total = sum(len(v) for v in errors.values())
            if total != last_err_count[0]:
                print(f"  [!] 发现 {total} 格颜色异常:")
                for idx, cells in errors.items():
                    hx = f"#{palette.colors[idx][0]:02x}{palette.colors[idx][1]:02x}{palette.colors[idx][2]:02x}"
                    print(f"      {hx}: {len(cells)} 格 {cells[:6]}{'...' if len(cells)>6 else ''}")
                last_err_count[0] = total
            ov.set_verify_errors(errors)
        ov.update()

    def verify_pal_pos(rect):
        ov.set_palette_highlight(rect)
        ov.update()

    driver.verify_and_wait(canvas, grid_targets,
                           palette_pos_cb=verify_pal_pos,
                           state_cb=verify_state)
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
