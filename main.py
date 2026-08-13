"""IxPaint 单 exe 入口（PyInstaller 多模式）。

- 普通运行（无参数）→ GUI
- `exe --fill <png>` → 自动填色子进程（管理员提权后由 GUI 启动，
  复用 cli.py 的 auto 流程；打包后 sys.executable 本身即可复用）

开发模式：`python main.py` = GUI，`python cli.py <png> --auto` = 填色。
"""
from __future__ import annotations

import sys


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--fill":
        # 复用 cli.py 的 auto 流程：等价于 `cli.py <png> --auto`
        sys.argv = ["cli.py", sys.argv[2], "--auto"]
        from cli import main as cli_main

        return cli_main()
    from gui.app import main as gui_main

    return gui_main()


if __name__ == "__main__":
    sys.exit(main())
