"""调试视图页：实时显示游戏窗口截图 + 画布/调色板定位框。

- WGC 窗口捕获在独立 QThread（ScreenCapture 持有自己的 WGC 会话，与 GUI 主线程无冲突）
- 每帧定位画布（find_canvas）、调色板边框（find_palette_frame）、色块网格（find_palette），
  在截图上叠加定位框（颜色风格沿用 vision/overlay：画布青 #00e5ff、调色板绿 #00ff88、色块黄点）
- 点击截图反算格子 → 显示该格 5 点采样颜色与判定
- 自动刷新：定时触发 worker 抓帧定位，帧间跳过未完成的抓取
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QObject, QThread, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QGraphicsEllipseItem, QGraphicsPixmapItem, QGraphicsRectItem,
    QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel, QPushButton,
    QSpinBox, QVBoxLayout, QWidget,
)

from vision.capture import ScreenCapture
from vision.judgment import color_close, sample_cell_points
from vision.locate import find_canvas, find_navigator, find_palette, find_palette_frame
from vision.win32 import find_game_window_by_process, set_dpi_aware

COL_CANVAS = QColor("#00e5ff")   # 画布定位框（青色，同 overlay FRAME_CANVAS）
COL_FRAME = QColor("#00ff88")    # 调色板边框定位框（绿色，同 overlay FRAME_PALETTE）
COL_SWATCH = QColor("#ffdd00")   # 色块网格交点（黄色）
COL_NAV = QColor("#ff88ff")      # 导航器（品红）


class DebugWorker(QObject):
    """抓帧 + 定位（运行在独立 QThread）。"""

    frame_ready = Signal(object, object, object, object, object, str)
    # (shot, canvas, frame, pal, nav_rect, status)  —— shot 为 BGR ndarray（shot 局部坐标）

    def __init__(self, cfg: dict):
        super().__init__()
        set_dpi_aware()
        self._cap = ScreenCapture()
        self._process = cfg.get("window_process") or "Arknights.exe"
        self._known_rgb = [tuple(_hex_to_rgb(h)) for h in cfg["palette"]["colors"]]
        self._busy = False
        self._stopped = False

    @property
    def busy(self) -> bool:
        return self._busy

    def run_once(self):
        """抓一帧并定位，结果通过 frame_ready 发回 GUI 线程。"""
        if self._busy or self._stopped:
            return  # 上一帧未完成/已关闭，跳过（自动刷新时避免排队堆积）
        self._busy = True
        try:
            hwnd = find_game_window_by_process(self._process)
            if hwnd is None:
                self.frame_ready.emit(None, None, None, None, None,
                                      f"未找到游戏窗口（{self._process}）")
                return
            shot, (offx, offy) = self._cap.grab_window(hwnd)
            if shot is None or shot.size == 0:
                self.frame_ready.emit(None, None, None, None, None, "截图失败（WGC 回退失败）")
                return
            canvas = find_canvas(shot)
            frame = find_palette_frame(shot, canvas)
            pal = find_palette(shot, canvas, known_rgb=self._known_rgb, frame=frame)
            nav = find_navigator(shot)
            status = _describe(shot, canvas, frame, pal, nav, offx, offy)
            self.frame_ready.emit(shot, canvas, frame, pal, nav, status)
        except Exception as e:
            self.frame_ready.emit(None, None, None, None, None, f"错误: {e}")
        finally:
            self._busy = False

    def close(self):
        """停止抓帧并释放 WGC 会话（先置标志，让阻塞中的 get_frame 尽快返回）。"""
        self._stopped = True
        try:
            self._cap.close()
        except Exception:
            pass


class DebugPage(QWidget):
    """游戏窗口定位调试页。"""

    status_message = Signal(str)

    def __init__(self, cfg: dict, parent=None):
        super().__init__(parent)
        self._cfg = cfg
        self._thread: QThread | None = None
        self._shot: np.ndarray | None = None
        self._canvas = None
        self._pixmap_item: QGraphicsPixmapItem | None = None

        self._build_ui()
        self._setup_worker()

    # ---------------- UI ----------------

    def _build_ui(self):
        root = QVBoxLayout(self)

        # 控制行
        bar = QHBoxLayout()
        btn_refresh = QPushButton("刷新")
        btn_refresh.clicked.connect(self._request_frame)
        bar.addWidget(btn_refresh)
        self.auto_cb = QCheckBox("自动刷新")
        self.auto_cb.toggled.connect(self._toggle_auto)
        bar.addWidget(self.auto_cb)
        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(200, 10000)
        self.interval_spin.setValue(800)
        self.interval_spin.setSuffix(" ms")
        bar.addWidget(QLabel("间隔"))
        bar.addWidget(self.interval_spin)
        self.fit_cb = QCheckBox("自动适配窗口")
        self.fit_cb.setChecked(True)
        bar.addWidget(self.fit_cb)
        bar.addSpacing(8)
        bar.addWidget(QLabel("显示:"))
        self.show_canvas_cb = QCheckBox("画布")
        self.show_canvas_cb.setChecked(True)
        bar.addWidget(self.show_canvas_cb)
        self.show_frame_cb = QCheckBox("调色板边框")
        self.show_frame_cb.setChecked(True)
        bar.addWidget(self.show_frame_cb)
        self.show_swatch_cb = QCheckBox("色块网格")
        self.show_swatch_cb.setChecked(True)
        bar.addWidget(self.show_swatch_cb)
        self.show_nav_cb = QCheckBox("导航器")
        bar.addWidget(self.show_nav_cb)
        bar.addStretch(1)
        root.addLayout(bar)

        # 视图
        self.view = QGraphicsView()
        self.view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.view.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.scene = QGraphicsScene(self)
        self.view.setScene(self.scene)
        root.addWidget(self.view, 1)

        # 状态条
        self.state_label = QLabel("就绪")
        self.state_label.setStyleSheet("color: #bbb;")
        root.addWidget(self.state_label)

        # 点击截图 → 反算格子采样
        self.view.mousePressEvent = self._on_view_click  # type: ignore[method-assign]

    def _setup_worker(self):
        self._thread = QThread(self)
        self._worker = DebugWorker(self._cfg)
        self._worker.moveToThread(self._thread)
        self._thread.start()
        self._request = _RequestSignal(self)
        self._request.sig.connect(self._worker.run_once)  # 队列连接 → worker 线程执行
        self._worker.frame_ready.connect(self._on_frame)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._request_frame)

    def _toggle_auto(self, on: bool):
        if on:
            self._timer.start(self.interval_spin.value())
            self._request_frame()
        else:
            self._timer.stop()

    def _request_frame(self):
        if self._worker.busy:
            return
        self._request.sig.emit()

    def closeEvent(self, event):
        self.shutdown()
        super().closeEvent(event)

    def shutdown(self):
        """安全停止工作线程（幂等）。先停 timer、断开信号、关 WGC
        让阻塞的 get_frame 提前返回，再 quit+wait——退出时无
        "QThread: Destroyed while thread is still running" 警告。"""
        if self._thread is None:
            return  # 已关闭 / 从未启动
        self._timer.stop()
        try:
            self._worker.frame_ready.disconnect(self._on_frame)
        except (RuntimeError, TypeError):
            pass
        try:
            self._worker.close()  # 先关 WGC，让 run_once 里的 get_frame 尽快返回
        except Exception:
            pass
        self._thread.quit()
        self._thread.wait(3000)
        self._thread = None

    # ---------------- 帧处理 ----------------

    def _on_frame(self, shot, canvas, frame, pal, nav, status):
        if shot is None:
            self.state_label.setText(status)
            self.status_message.emit(status)
            return
        self._shot = shot
        self._canvas = canvas
        self.state_label.setText(status)
        self.status_message.emit(status)
        self._render(shot, canvas, frame, pal, nav)

    def _render(self, shot, canvas, frame, pal, nav):
        rgb = np.ascontiguousarray(shot[:, :, ::-1])  # BGR → RGB
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self.scene.clear()
        self._pixmap_item = self.scene.addPixmap(QPixmap.fromImage(qimg))
        self._pixmap_item.setZValue(0)

        pen_off = 2
        if self.show_canvas_cb.isChecked() and canvas is not None:
            r = QGraphicsRectItem(canvas.left, canvas.top,
                                  canvas.right - canvas.left, canvas.bottom - canvas.top)
            r.setPen(QPen(COL_CANVAS, 2))
            r.setZValue(1)
            self.scene.addItem(r)
        if self.show_frame_cb.isChecked() and frame is not None:
            r = QGraphicsRectItem(frame[0], frame[1], frame[2] - frame[0], frame[3] - frame[1])
            r.setPen(QPen(COL_FRAME, 2))
            r.setZValue(1)
            self.scene.addItem(r)
        if self.show_swatch_cb.isChecked() and pal is not None:
            for row in pal.grid:
                for (px, py) in row:
                    dot = QGraphicsEllipseItem(px - 3, py - 3, 6, 6)
                    dot.setPen(QPen(COL_SWATCH, 2))
                    dot.setZValue(2)
                    self.scene.addItem(dot)
        if self.show_nav_cb.isChecked() and nav is not None:
            r = QGraphicsRectItem(nav[0], nav[1], nav[2] - nav[0], nav[3] - nav[1])
            r.setPen(QPen(COL_NAV, 2))
            r.setZValue(1)
            self.scene.addItem(r)

        self.scene.setSceneRect(0, 0, w, h)
        if self.fit_cb.isChecked():
            self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    # ---------------- 点击反算 ----------------

    def _on_view_click(self, event):
        if self._shot is None or self._canvas is None:
            return
        pos = self.view.mapToScene(event.position().toPoint())
        canvas = self._canvas
        r, c = None, None
        for rr in range(canvas.rows):
            if canvas.h_lines[rr] <= pos.y() <= canvas.h_lines[rr + 1]:
                r = rr
                break
        for cc in range(canvas.cols):
            if canvas.v_lines[cc] <= pos.x() <= canvas.v_lines[cc + 1]:
                c = cc
                break
        if r is None or c is None:
            return
        pts = sample_cell_points(self._shot, canvas, 0, 0, r, c)
        detail = "  ".join(
            f"({x[0]},{x[1]},{x[2]})" for x in pts
        )
        from gui.util import rgb_to_hex

        self.status_message.emit(
            f"格子 ({r},{c}) 5 点采样: {detail} | "
            f"画布默认色匹配: {any(color_close(p, (255,255,255), 18) for p in pts)}"
        )


class _RequestSignal(QObject):
    """worker 调用信号（避免与 QObject.moveToThread 冲突）。"""

    sig = Signal()


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.strip().lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def _describe(shot, canvas, frame, pal, nav, offx, offy) -> str:
    """定位结果一行摘要。"""
    parts = [f"窗口偏移 ({offx},{offy})"]
    parts.append(f"截图 {shot.shape[1]}×{shot.shape[0]}")
    if canvas is not None:
        parts.append(f"画布 [{canvas.left},{canvas.top}]-[{canvas.right},{canvas.bottom}]")
    else:
        parts.append("画布: 未找到")
    if frame is not None:
        parts.append(f"调色板边框 [{frame[0]},{frame[1]}]-[{frame[2]},{frame[3]}]")
    else:
        parts.append("调色板边框: 未找到")
    if pal is not None:
        parts.append(f"色块 {pal.rows}×{pal.cols}")
    else:
        parts.append("色块: 未找到")
    if nav is not None:
        parts.append("导航器: 找到")
    return " | ".join(parts)
