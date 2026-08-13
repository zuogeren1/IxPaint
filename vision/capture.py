"""屏幕截图封装（mss + Windows Graphics Capture）。"""
from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes

import mss
import numpy as np


class WgcCapture:
    """按窗口捕获（Windows Graphics Capture，OBS 同款）。

    绕过桌面合成，直接拿窗口自身渲染内容——被其他窗口遮挡时内容仍然纯净，
    且不受叠加层（全屏透明窗）影响。
    """

    def __init__(self, hwnd: int):
        from windows_capture import WindowsCapture

        self._hwnd = hwnd
        self._latest: np.ndarray | None = None
        self._lock = threading.Lock()
        self._cap = None
        self._control = None
        self._failed = False
        # start_free_threaded 内部已用独立线程；外层再包超时保护
        t = threading.Thread(target=self._do_start, daemon=True)
        t.start()
        t.join(timeout=5.0)
        if t.is_alive():
            self._failed = True  # 启动卡住：放弃 WGC，回退 mss

    def _do_start(self):
        try:
            from windows_capture import WindowsCapture

            self._cap = WindowsCapture(
                window_hwnd=self._hwnd, cursor_capture=False, draw_border=False,
            )
            self._cap.frame_handler = self._on_frame
            self._cap.closed_handler = self._on_closed
            # 独立线程模式：tkinter 叠加层存在时主线程 start() 会阻塞
            # （tkinter 将主线程置为 STA COM apartment，WGC 需要独立线程）
            self._control = self._cap.start_free_threaded()
        except Exception:
            self._failed = True

    def _on_frame(self, frame, control):
        bgr = frame.convert_to_bgr()
        with self._lock:
            self._latest = bgr.frame_buffer.copy()

    def _on_closed(self, control):
        pass

    def get_frame(self, timeout: float = 2.0) -> np.ndarray | None:
        """返回最新帧（首次等待 timeout）；失败/未启动返回 None。"""
        if self._failed or self._cap is None:
            return None
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._lock:
                if self._latest is not None:
                    return self._latest
            time.sleep(0.03)
        return None

    def close(self):
        if self._cap is not None:
            try:
                self._cap.close()
            except Exception:
                pass


class ScreenCapture:
    """高性能全屏/区域/窗口截图，返回 OpenCV 顺序的 BGR numpy 数组。"""

    def __init__(self):
        self.sct = mss.MSS()
        self._wgc: WgcCapture | None = None

    def _close_wgc(self):
        if self._wgc is not None:
            try:
                self._wgc.close()
            except Exception:
                pass
            self._wgc = None

    @staticmethod
    def _to_bgr(shot) -> np.ndarray:
        """mss ScreenShot → (H,W,3) BGR numpy 数组（BGRX 取前 3 通道）。"""
        arr = np.asarray(shot)[:, :, :3]
        return np.ascontiguousarray(arr)

    def grab_full(self) -> np.ndarray:
        """截全屏，返回 (H, W, 3) BGR。"""
        shot = self.sct.grab(self.sct.monitors[1])
        return self._to_bgr(shot)

    def grab_region(self, left: int, top: int, right: int, bottom: int) -> np.ndarray:
        """截指定区域（屏幕坐标，right/bottom 为边界像素坐标）。"""
        shot = self.sct.grab({"left": left, "top": top, "width": right - left, "height": bottom - top})
        return self._to_bgr(shot)

    def grab_window(self, hwnd: int) -> tuple[np.ndarray | None, tuple[int, int]]:
        """截取窗口客户区，返回 (截图, (屏幕偏移x, 屏幕偏移y))。

        优先 WGC（OBS 式：只捕获窗口自身内容，遮挡/叠加层不影响，无需激活窗口）；
        失败回退 mss 区域截图（会包含上层覆盖内容，需窗口在前台）。
        """
        user32 = ctypes.windll.user32
        # 客户区原点（偏移）
        pt = wintypes.POINT(0, 0)
        user32.ClientToScreen(hwnd, ctypes.byref(pt))

        # 1. WGC 窗口内容捕获
        try:
            if self._wgc is None or self._wgc._hwnd != hwnd:
                self._close_wgc()
                self._wgc = WgcCapture(hwnd)
            frame = self._wgc.get_frame(timeout=1.5)
            if frame is not None:
                return frame, (pt.x, pt.y)
        except Exception:
            self._close_wgc()

        # 2. 回退 mss 区域截图（截屏幕合成内容，可能包含上层覆盖）
        try:
            rect = wintypes.RECT()
            user32.GetClientRect(hwnd, ctypes.byref(rect))
            left, top = pt.x, pt.y
            w, h = rect.right, rect.bottom
            shot = self.sct.grab({"left": left, "top": top, "width": w, "height": h})
            return self._to_bgr(shot), (left, top)
        except Exception:
            return None, (0, 0)

    def close(self):
        """释放 WGC 会话。"""
        self._close_wgc()

