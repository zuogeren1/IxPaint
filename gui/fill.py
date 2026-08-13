"""自动填色：以管理员权限启动独立填色子进程（打包单 exe 适配）。

GUI 普通权限运行（拖放正常）；填色注入需管理员（SendInput UIPI）→
用 ShellExecuteEx "runas" 弹 UAC 提权启动。子进程执行的是**同一个 exe**
（多模式单 exe：普通运行=GUI，`--fill <png>` 参数=填色子进程，内部跑
cli.py 的 auto 流程），不依赖独立的 cli.py 文件——PyInstaller 打包后
`sys.executable` 就是可复用的本体，`sys.argv` 决定模式。

进度显示在游戏内叠加层（CLI 原有），F8 全局可停；GUI 用 QTimer 轮询
进程退出码。

约束（UIPI）：提权子进程没有 stdout 管道可读，故不解析 CLI 输出。
"""
from __future__ import annotations

import ctypes
import os
import sys
import tempfile
from ctypes import wintypes
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, QTimer, Signal

from gui.log import LOG

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SEE_MASK_NOCLOSEPROCESS = 0x00000040
SW_HIDE = 0
STILL_ACTIVE = 259


class _SHELLEXECUTEINFOW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("fMask", wintypes.ULONG),
        ("hwnd", wintypes.HWND),
        ("lpVerb", wintypes.LPCWSTR),
        ("lpFile", wintypes.LPCWSTR),
        ("lpParameters", wintypes.LPCWSTR),
        ("lpDirectory", wintypes.LPCWSTR),
        ("nShow", ctypes.c_int),
        ("hInstApp", wintypes.HINSTANCE),
        ("lpIDList", ctypes.c_void_p),
        ("lpClass", wintypes.LPCWSTR),
        ("hkeyClass", wintypes.HKEY),
        ("dwHotKey", wintypes.DWORD),
        ("hIcon", wintypes.HANDLE),
        ("hProcess", wintypes.HANDLE),
    ]


def _exe_path() -> str:
    """填色子进程的可执行文件路径。

    打包后 sys.executable 是 exe 本体；未打包是 python.exe + 需带模块参数。
    """
    if getattr(sys, "frozen", False):
        return sys.executable
    return sys.executable


def _fill_parameters(tmp_png: str) -> str:
    """填色子进程参数。打包后传 --fill <png>；开发模式传 cli.py <png> --auto。"""
    if getattr(sys, "frozen", False):
        return f'--fill "{tmp_png}"'
    cli_path = PROJECT_ROOT / "cli.py"
    return f'"{cli_path}" "{tmp_png}" --auto'


def start_auto_fill(rgb_24: np.ndarray) -> int | None:
    """以管理员权限启动自动填色，返回子进程句柄；失败返回 None。

    rgb_24: (24,24,3) 当前预览/涂色结果（已是调色板 40 色）。写入临时 PNG
    后启动子进程（runas 提权）。
    """
    fd, tmp = tempfile.mkstemp(suffix=".png", prefix="ixpaint_fill_")
    os.close(fd)
    try:
        Image.fromarray(np.ascontiguousarray(rgb_24)).save(tmp)
    except Exception as e:
        LOG.error("[fill] 临时图保存失败: %s", e)
        return None

    params = _fill_parameters(tmp)
    sei = _SHELLEXECUTEINFOW()
    sei.cbSize = ctypes.sizeof(_SHELLEXECUTEINFOW)
    sei.fMask = SEE_MASK_NOCLOSEPROCESS
    sei.lpVerb = "runas"  # 弹 UAC 提权（已是管理员则直接启动）
    sei.lpFile = _exe_path()
    sei.lpParameters = params
    # 打包后 config.json/字体在 exe 同目录；开发模式在项目根
    lp_directory = str(Path(_exe_path()).parent if getattr(sys, "frozen", False) else PROJECT_ROOT)
    sei.lpDirectory = lp_directory
    sei.nShow = SW_HIDE  # 控制台隐藏（进度走游戏内叠加层，不依赖 CLI stdout）
    ok = ctypes.windll.shell32.ShellExecuteExW(ctypes.byref(sei))
    if not ok:
        err = ctypes.get_last_error() or 0
        LOG.error("[fill] ShellExecuteExW 失败 error=%d", err)
        return None
    LOG.info("[fill] 已启动填色进程: %s %s", sei.lpFile, params)
    return int(sei.hProcess)


def poll_exit_code(h_process: int) -> int | None:
    """查询进程退出码；仍在运行返回 None。"""
    code = wintypes.DWORD()
    ok = ctypes.windll.kernel32.GetExitCodeProcess(h_process, ctypes.byref(code))
    if ok and int(code.value) != STILL_ACTIVE:
        return int(code.value)
    return None


class FillMonitor(QObject):
    """QTimer 轮询填色子进程是否结束，发出 finished(退出码)。"""

    finished = Signal(int)

    def __init__(self, h_process: int, parent=None, interval_ms: int = 800):
        super().__init__(parent)
        self._h = h_process
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._check)
        self._timer.start(interval_ms)

    def _check(self):
        code = poll_exit_code(self._h)
        if code is not None:
            self._timer.stop()
            try:
                ctypes.windll.kernel32.CloseHandle(self._h)
            except Exception:
                pass
            LOG.info("[fill] 填色进程结束 退出码 %d", code)
            self.finished.emit(code)
