"""像素格预览控件：最近邻放大显示 (H,W,3) RGB 数组，带网格线与悬停/点击反馈。

预览页（缩放结果）与配置页（调色板）共用的基础控件。
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPaintEvent, QPainter, QWheelEvent
from PySide6.QtWidgets import QSizePolicy, QWidget


class PixelGridWidget(QWidget):
    """按格子放大的像素预览（无插值，QPainter fillRect 逐格绘制）。

    滚轮缩放每格像素数（8~64），悬停/左键点击发出 (r, c, rgb) 信号。
    """

    cell_hovered = Signal(int, int, tuple)
    cell_clicked = Signal(int, int, tuple)

    MIN_PIXEL = 8
    MAX_PIXEL = 64
    GRID_COLOR = QColor(24, 24, 28)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rgb: np.ndarray | None = None
        self._scale = 20
        self.setMouseTracking(True)
        # Fixed：尺寸 = 数据格数 × scale（setFixedSize），供 QScrollArea 内缩放滚动
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    # ---------------- 数据 ----------------

    def set_data(self, rgb: np.ndarray):
        """设置 (H,W,3) uint8 RGB 数据；None 清空显示占位文本。"""
        self._rgb = np.ascontiguousarray(rgb) if rgb is not None else None
        self._apply_fixed_size()
        self.update()

    def data(self) -> np.ndarray | None:
        return self._rgb

    def data_size(self) -> tuple[int, int] | None:
        """返回 (宽, 高) 像素格数。"""
        if self._rgb is None:
            return None
        h, w = self._rgb.shape[:2]
        return w, h

    def set_pixel_scale(self, n: int):
        self._scale = max(self.MIN_PIXEL, min(self.MAX_PIXEL, int(n)))
        self._apply_fixed_size()
        self.update()

    def pixel_scale(self) -> int:
        return self._scale

    def _apply_fixed_size(self):
        w, h = self.data_size() or (24, 24)
        self.setFixedSize(w * self._scale, h * self._scale)

    # ---------------- 布局 ----------------

    def sizeHint(self):
        w, h = self.data_size() or (24, 24)
        return QSize(self._scale * w, self._scale * h)

    def minimumSizeHint(self):
        w, h = self.data_size() or (24, 24)
        return QSize(self._scale * w, self._scale * h)

    # ---------------- 事件 ----------------

    def _cell_at(self, pos) -> tuple[int, int] | None:
        if self._rgb is None:
            return None
        h, w = self._rgb.shape[:2]
        c, r = pos.x() // self._scale, pos.y() // self._scale
        if 0 <= r < h and 0 <= c < w:
            return r, c
        return None

    def paintEvent(self, event: QPaintEvent):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(28, 28, 32))
        if self._rgb is None:
            p.setPen(QColor(140, 140, 140))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "无图像")
            return
        h, w = self._rgb.shape[:2]
        s = self._scale
        for r in range(h):
            for c in range(w):
                b, g, r_ = (int(v) for v in self._rgb[r, c])
                p.fillRect(c * s, r * s, s, s, QColor(r_, g, b))
        # 网格线（细线叠在色块上）
        p.setPen(self.GRID_COLOR)
        for c in range(w + 1):
            x = c * s
            p.drawLine(x, 0, x, h * s)
        for r in range(h + 1):
            y = r * s
            p.drawLine(0, y, w * s, y)

    def wheelEvent(self, event: QWheelEvent):
        delta = event.angleDelta().y()
        if delta:
            self.set_pixel_scale(self._scale + (4 if delta > 0 else -4))

    def mouseMoveEvent(self, event: QMouseEvent):
        cell = self._cell_at(event.position().toPoint())
        if cell is not None:
            r, c = cell
            self.cell_hovered.emit(r, c, tuple(int(v) for v in self._rgb[r, c]))

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.MouseButton.LeftButton:
            cell = self._cell_at(event.position().toPoint())
            if cell is not None:
                r, c = cell
                self.cell_clicked.emit(r, c, tuple(int(v) for v in self._rgb[r, c]))


class PixelGridView(QWidget):
    """自适应像素格预览：24×24 等比最近邻放大填满控件（无滚动）。

    容器多大图多大——格大小 = min(宽/24, 高/24)，居中绘制 + 网格线。
    悬停发出 cell_hovered；按下/拖动发出 cell_pressed（连续涂色用）；
    点击（按下即发）也走 cell_pressed，cell_clicked 保留兼容。
    """

    cell_hovered = Signal(int, int, tuple)
    cell_clicked = Signal(int, int, tuple)
    cell_pressed = Signal(int, int, tuple)
    dropped = Signal(list)  # list[str] 文件路径（拖放绑定本控件）

    GRID_COLOR = QColor(24, 24, 28)
    BG_COLOR = QColor(28, 28, 32)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rgb: np.ndarray | None = None
        self._dragging = False
        self.setMouseTracking(True)
        self.setMinimumSize(120, 120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAcceptDrops(True)

    # ---- 文件拖放（绑定本控件）----

    def dragEnterEvent(self, event):
        event.acceptProposedAction()

    def dragMoveEvent(self, event):
        event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [u.toLocalFile() for u in event.mimeData().urls()]
        self.dropped.emit(paths)

    def set_data(self, rgb: np.ndarray):
        """设置 (H,W,3) uint8 RGB 数据；None 清空显示占位文本。"""
        self._rgb = np.ascontiguousarray(rgb) if rgb is not None else None
        self.update()

    def data(self) -> np.ndarray | None:
        return self._rgb

    def _cell_size(self) -> int:
        """格像素大小 = 短边 / 24（取整），保证整图可见。"""
        if self._rgb is None:
            return 0
        h, w = self._rgb.shape[:2]
        return max(1, min(self.width() // w, self.height() // h))

    def _origin(self) -> tuple[int, int]:
        """绘制区域左上角（居中偏移）。"""
        h, w = self._rgb.shape[:2]
        s = self._cell_size()
        return (self.width() - w * s) // 2, (self.height() - h * s) // 2

    def _cell_at(self, pos) -> tuple[int, int] | None:
        """屏幕坐标 → 格子 (r, c)。"""
        if self._rgb is None:
            return None
        h, w = self._rgb.shape[:2]
        s = self._cell_size()
        ox, oy = self._origin()
        c, r = (pos.x() - ox) // s, (pos.y() - oy) // s
        if 0 <= r < h and 0 <= c < w:
            return r, c
        return None

    def paintEvent(self, event: QPaintEvent):
        p = QPainter(self)
        p.fillRect(self.rect(), self.BG_COLOR)
        if self._rgb is None:
            p.setPen(QColor(140, 140, 140))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "无图像")
            return
        h, w = self._rgb.shape[:2]
        s = self._cell_size()
        ox, oy = self._origin()
        for r in range(h):
            for c in range(w):
                r_, g, b = (int(v) for v in self._rgb[r, c])
                p.fillRect(ox + c * s, oy + r * s, s, s, QColor(r_, g, b))
        p.setPen(self.GRID_COLOR)
        for c in range(w + 1):
            x = ox + c * s
            p.drawLine(x, oy, x, oy + h * s)
        for r in range(h + 1):
            y = oy + r * s
            p.drawLine(ox, y, ox + w * s, y)

    def mouseMoveEvent(self, event: QMouseEvent):
        cell = self._cell_at(event.position().toPoint())
        if cell is None:
            return
        r, c = cell
        if self._dragging:
            self.cell_pressed.emit(r, c, tuple(int(v) for v in self._rgb[r, c]))
        else:
            self.cell_hovered.emit(r, c, tuple(int(v) for v in self._rgb[r, c]))

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.MouseButton.LeftButton:
            cell = self._cell_at(event.position().toPoint())
            if cell is not None:
                r, c = cell
                self._dragging = True
                self.cell_pressed.emit(r, c, tuple(int(v) for v in self._rgb[r, c]))
                self.cell_clicked.emit(r, c, tuple(int(v) for v in self._rgb[r, c]))

    def mouseReleaseEvent(self, event: QMouseEvent):
        self._dragging = False


class ThumbnailLabel(QWidget):
    """自适应缩略图：按控件尺寸等比绘制图像（保持宽高比，居中，深色底）。

    左列缩略图用——容器多大图多大，无固定尺寸。恒用最近邻硬边放大
    （原图/像素画都不模糊）。支持文件拖放（dropped 信号）。
    """

    dropped = Signal(list)  # list[str] 文件路径

    BG_COLOR = QColor(27, 27, 32)
    BORDER = QColor(90, 90, 100)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._img = None  # PIL Image
        self.setMinimumSize(120, 120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAcceptDrops(True)

    def set_image(self, img):
        """设置要显示的 PIL Image（None 清空显示占位文本）。"""
        self._img = img
        self.update()

    # ---- 文件拖放（绑定本控件）----

    def dragEnterEvent(self, event):
        event.acceptProposedAction()

    def dragMoveEvent(self, event):
        event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [u.toLocalFile() for u in event.mimeData().urls()]
        self.dropped.emit(paths)

    def paintEvent(self, event: QPaintEvent):
        p = QPainter(self)
        p.fillRect(self.rect(), self.BG_COLOR)
        p.setPen(self.BORDER)
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        if self._img is None:
            p.setPen(QColor(140, 140, 140))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "无图像")
            return
        try:
            img = self._img.convert("RGB")
            w, h = img.size
            scale = min(self.width() / w, self.height() / h)
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            qimg = QImage(img.tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888)
            # 恒用最近邻硬边（FastTransformation）：像素画/原图都不模糊
            scaled = qimg.scaled(nw, nh, Qt.AspectRatioMode.KeepAspectRatio,
                                 Qt.TransformationMode.FastTransformation)
            ox, oy = (self.width() - scaled.width()) // 2, (self.height() - scaled.height()) // 2
            p.drawImage(ox, oy, scaled)
        except Exception:
            from gui.log import LOG
            LOG.exception("[img] ThumbnailLabel 绘制异常")
            p.setPen(QColor(140, 140, 140))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "图像无效")
