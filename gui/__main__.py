"""GUI 入口（python -m gui）。

- 默认：主窗口三页（预览 / 配置 / 调试）
- --tuner：布局调参器（手动调整布局，导出常量回填 gui/layout.py）
"""
from __future__ import annotations

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m gui", description="IxPaint 像素画助手 GUI")
    parser.add_argument(
        "--tuner", action="store_true",
        help="打开布局调参器（调好布局后导出数据，回填 gui/layout.py）",
    )
    args = parser.parse_args()

    from gui.log import setup_logging

    setup_logging()  # 控制台 + gui.log 调试日志

    from config import load_config
    from PySide6.QtWidgets import QApplication

    cfg = load_config()
    app = QApplication(sys.argv)
    app.setApplicationName("IxPaint 像素画助手")

    if args.tuner:
        from gui.app import ensure_on_screen
        from gui.layout_tuner import LayoutTuner

        win = LayoutTuner(cfg)
    else:
        from gui.app import build_main_window, ensure_on_screen

        win = build_main_window(cfg, app)
    win.show()
    ensure_on_screen(win)  # 顶部工具条出屏/超屏校正
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
