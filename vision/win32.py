"""Windows 基础工具：DPI 感知与按进程名查找窗口。"""
from __future__ import annotations

import ctypes
from ctypes import wintypes

user32 = ctypes.windll.user32


def set_dpi_aware() -> None:
    """把进程设为 DPI aware，统一使用物理像素坐标（与 mss 截图一致）。"""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PER_MONITOR_DPI_AWARE
    except Exception:
        user32.SetProcessDPIAware()


def _process_name(hwnd: int) -> str | None:
    """窗口所属进程的可执行文件名（如 Arknights.exe）。"""
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not handle:
        return None
    try:
        buf = ctypes.create_unicode_buffer(512)
        size = wintypes.DWORD(512)
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return buf.value.split("\\")[-1]
    finally:
        kernel32.CloseHandle(handle)
    return None


def _window_area(hwnd: int) -> int:
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    return (rect.right - rect.left) * (rect.bottom - rect.top)


def find_game_window_by_process(process_name: str) -> int | None:
    """按进程可执行文件名找窗口（如 Arknights.exe），取面积最大的。"""
    windows = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def callback(hwnd, lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        name = _process_name(hwnd)
        if name and name.lower() == process_name.lower():
            windows.append(hwnd)
        return True

    user32.EnumWindows(callback, 0)
    if not windows:
        return None
    return max(windows, key=_window_area)


def bring_to_front(hwnd: int) -> bool:
    """把窗口推到前台（自动填色需要：SendInput 注入在游戏非前台时无效，须先把游戏推前台）。

    1. 还原最小化（SW_RESTORE）
    2. 解除系统前台锁定（SPI_SETFOREGROUNDLOCKTIMEOUT=0）——否则后台进程
       SetForegroundWindow 会被系统拒绝（前台锁定）
    3. SetForegroundWindow + BringWindowToTop
    """
    if not hwnd:
        return False
    try:
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        user32.SystemParametersInfoW(0x2001, 0, None, 0)  # SPI_SETFOREGROUNDLOCKTIMEOUT
        user32.SetForegroundWindow(hwnd)
        user32.BringWindowToTop(hwnd)
        return True
    except Exception:
        return False
