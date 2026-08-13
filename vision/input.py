"""SendInput 鼠标注入后端（自动填色用）。

UIPI 权限说明：游戏若以管理员权限运行，本进程也必须是管理员，否则 Windows
UIPI 会拦截 SendInput 注入（表现为光标不动/点击无效）。启动时 move 会自检
光标是否真的移动，被拦截时抛明确错误。

注：旧方案 vision/intercept.py（Interception 驱动级注入）已废弃——管理员权限
下 SendInput 即可正常工作，无需安装驱动。
"""
from __future__ import annotations

import ctypes
import time
from ctypes import wintypes

user32 = ctypes.windll.user32

# ---- SendInput 输入事件结构（INPUT → MOUSEINPUT） ----
ULONG_PTR = ctypes.c_size_t  # 与 ULONG_PTR 等宽（64 位下 8 字节）


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_WHEEL = 0x0800
WHEEL_DELTA = 120
VK_F8 = 0x77


def stop_key_pressed() -> bool:
    """F8 是否被按下（GetAsyncKeyState 高位）。

    全局按键状态查询：游戏在前台时终端在后台也能读到，无需窗口焦点。
    """
    return bool(user32.GetAsyncKeyState(VK_F8) & 0x8000)


def is_admin() -> bool:
    """当前进程是否为管理员（决定 SendInput 能否注入到管理员进程）。"""
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


class Mouse:
    """鼠标：SetCursorPos 移动 + SendInput 点击/滚轮。

    move 优先 SetCursorPos（物理像素精确）；未到位回退 SendInput MOVE——
    但 MOVE 必须用**虚拟屏尺寸**换算：MOUSEEVENTF_ABSOLUTE 的 0~65535 映射到
    整个虚拟屏（多屏/DPI 下 ≠ 主屏），用 GetSystemMetrics(0/1) 主屏尺寸会移不到位
    （实测目标 2101 落点 2047 偏 54px → 光标停在偏差处，下次 move 校验误判被拦截，
    滚轮从未发出 = "没有滚动操作"）。
    点击/滚轮用 SendInput：在光标当前位置派发事件。
    """

    def __init__(self, click_interval: float = 0.15):
        self.click_interval = click_interval
        # 虚拟屏尺寸/原点（MOUSEEVENTF_ABSOLUTE 坐标基准）
        self._vx0 = user32.GetSystemMetrics(76)  # SM_XVIRTUALSCREEN
        self._vy0 = user32.GetSystemMetrics(77)  # SM_YVIRTUALSCREEN
        self._vw = user32.GetSystemMetrics(78)   # SM_CXVIRTUALSCREEN
        self._vh = user32.GetSystemMetrics(79)   # SM_CYVIRTUALSCREEN

    def _send(self, mi: MOUSEINPUT) -> None:
        inp = INPUT()
        inp.type = 0  # INPUT_MOUSE
        inp.mi = mi
        n = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        if n != 1:
            raise RuntimeError(
                "SendInput 失败，可能被 UIPI 拦截——请以管理员身份运行本程序"
                "（游戏以管理员运行时必须）")

    @staticmethod
    def _cursor() -> tuple[int, int]:
        cur = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(cur))
        return cur.x, cur.y

    def _move_abs(self, x: int, y: int) -> None:
        """SendInput 绝对移动（虚拟屏换算）。"""
        mi = MOUSEINPUT()
        mi.dx = int((x - self._vx0) * 65535 / max(1, self._vw - 1))
        mi.dy = int((y - self._vy0) * 65535 / max(1, self._vh - 1))
        mi.dwFlags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE
        self._send(mi)

    def move(self, x: int, y: int) -> None:
        """设置光标到屏幕坐标 (x, y)，校验是否到位。

        优先 SetCursorPos（物理像素精确）；未到位回退 SendInput MOVE（虚拟屏换算）。
        都未到位 → 抛明确错误，避免后续点击/滚动落空。
        """
        for backend in (self._setpos, self._move_abs):
            backend(x, y)
            time.sleep(0.02)
            cx, cy = self._cursor()
            if abs(cx - x) <= 5 and abs(cy - y) <= 5:
                return
        raise RuntimeError(
            f"光标未能移动到 ({x},{y})（实际 {cx},{cy}）——权限不足或系统限制，"
            "请以管理员身份运行本程序（游戏以管理员运行时必须）")

    @staticmethod
    def _setpos(x: int, y: int) -> None:
        user32.SetCursorPos(int(x), int(y))

    def click(self, x: int, y: int) -> None:
        """移动光标到 (x,y) 并左键点击。"""
        self.move(x, y)
        down = MOUSEINPUT()
        down.dwFlags = MOUSEEVENTF_LEFTDOWN
        self._send(down)
        time.sleep(0.03)
        up = MOUSEINPUT()
        up.dwFlags = MOUSEEVENTF_LEFTUP
        self._send(up)
        time.sleep(self.click_interval)

    def scroll(self, steps: int, x: int, y: int) -> None:
        """先移光标到 (x,y)，再滚动 steps 个滚轮单位（正=向上，负=向下）。

        steps 须为 WHEEL_DELTA 的整数倍（±120=一档）——调用方传 scroll_step
        配置值即可，不要在此再乘 WHEEL_DELTA（曾误乘导致一次滚 120 档，
        超大 delta 被游戏忽略 = 完全没有滚动）。
        """
        self.move(x, y)
        self.wheel(steps)

    def wheel(self, steps: int) -> None:
        """在当前光标位置滚动 steps 个滚轮单位（不移动光标）。

        批量滚动（到顶/到底）用：光标已定位在面板上，连续发滚轮事件即可，
        省去每档 move 的校验开销。sleep 0.1s 保证游戏逐档响应不丢事件。
        """
        mi = MOUSEINPUT()
        mi.mouseData = steps
        mi.dwFlags = MOUSEEVENTF_WHEEL
        self._send(mi)
        time.sleep(0.1)

    def drag(self, points: list[tuple[int, int]], interval: float = 0.02,
             on_step=None) -> None:
        """按住左键沿 points 拖动（连续填色：画布支持拖动连填时一次填多格）。

        起点 move 后按下 → 逐点 on_step(*pt) + move（每点间隔 interval）→ 松开。
        on_step(x, y) 每格回调一次（含起点，可做 F8 停止检查/实时进度更新）。
        **finally 保证松开左键**——on_step 抛异常（StopRequested）时按钮不残留。
        """
        if not points:
            return
        self.move(*points[0])
        if on_step:
            on_step(*points[0])
        down = MOUSEINPUT()
        down.dwFlags = MOUSEEVENTF_LEFTDOWN
        self._send(down)
        time.sleep(0.03)
        try:
            for pt in points[1:]:
                if on_step:
                    on_step(*pt)
                self.move(*pt)
                time.sleep(interval)
        finally:
            up = MOUSEINPUT()
            up.dwFlags = MOUSEEVENTF_LEFTUP
            self._send(up)
        time.sleep(self.click_interval)
