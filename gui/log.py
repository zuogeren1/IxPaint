"""GUI 调试日志：控制台 + gui.log 文件（UTF-8，DEBUG 级）。"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

LOG = logging.getLogger("ixgui")

_CONSOLE_FORMAT = "%(levelname)s %(name)s %(message)s"
_FILE_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"

_configured = False


def setup_logging(level: int = logging.DEBUG) -> None:
    """初始化日志：控制台 + gui.log 双输出。重复调用幂等。"""
    global _configured
    if _configured:
        return
    _configured = True
    LOG.setLevel(level)

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter(_CONSOLE_FORMAT))
    LOG.addHandler(console)

    try:
        log_path = Path(__file__).resolve().parent.parent / "gui.log"
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(logging.Formatter(_FILE_FORMAT))
        LOG.addHandler(fh)
    except Exception:
        pass  # 日志文件写入失败不阻塞 GUI
