"""GUI 通用小工具（颜色格式转换 + 色块按钮）。"""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QPushButton


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    """(r,g,b) → '#rrggbb'。"""
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    """'#rrggbb' → (r,g,b)。"""
    h = hex_str.strip().lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def qcolor_to_hex(color: QColor) -> str:
    return color.name()


def luminance(hex_color: str) -> float:
    r, g, b = hex_to_rgb(hex_color)
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255


def set_color_button(btn: QPushButton, hex_color: str) -> None:
    """色块按钮外观：底色 + hex 文本 + 按亮度自适应前景色。"""
    btn.setProperty("hex", hex_color)
    fg = "#000" if luminance(hex_color) > 0.5 else "#fff"
    btn.setStyleSheet(
        f"background-color: {hex_color}; border: 1px solid #555; color: {fg};"
    )
    btn.setText(hex_color)
    btn.setToolTip(hex_color)


class SwatchButton(QPushButton):
    """色块按钮：单击=选择，双击=改色（支持索引）。"""

    double_clicked = Signal(int)

    def __init__(self, index: int, parent=None):
        super().__init__(parent)
        self._index = index

    def mouseDoubleClickEvent(self, event):
        self.double_clicked.emit(self._index)
        super().mouseDoubleClickEvent(event)


def make_color_button(
    parent,
    index: int,
    hex_color: str,
    on_click,
    size: int = 44,
    on_double_click=None,
) -> QPushButton:
    """创建色块按钮：单击回调 on_click(index)；on_double_click(index) 可选（双击）。"""
    btn = SwatchButton(index, parent)
    btn.setFixedSize(size, size)
    btn.setToolTip(f"#{index}: {hex_color}")
    btn.clicked.connect(lambda _=False, i=index: on_click(i))
    if on_double_click:
        btn.double_clicked.connect(on_double_click)
    set_color_button(btn, hex_color)
    return btn
