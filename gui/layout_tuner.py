"""布局调参器：左侧参数面板实时调整，右侧真实预览页即时反馈。

调好后点「导出布局数据」→ 控制台打印 + 弹窗显示常量文本，
把数值回填 gui/layout.py 即完成正式布局。

入口: python -m gui --tuner
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFormLayout, QGroupBox, QHBoxLayout, QMessageBox, QPushButton,
    QScrollArea, QSlider, QSpinBox, QVBoxLayout, QWidget,
)

from config import load_config
from gui.layout import (
    BAR_SPACING, BODY_SPACING, CONTENT_SPACING, LEFT_STRETCH, MID_STRETCH,
    ORIG_H, ORIG_W, PALETTE_COLUMNS, PALETTE_GRID_SPACING, RIGHT_STRETCH,
    SWATCH_SIZE, WINDOW_H, WINDOW_W,
)
from gui.preview import PreviewPage

# (常量名, 标签, 最小值, 最大值, 默认值, 分组, 实时生效)
# 分组 "size"=尺寸 / "struct"=间距与结构
PARAMS = [
    # ---- 尺寸 ----
    ("WINDOW_W", "主窗口宽", 800, 1800, WINDOW_W, "size", False),
    ("WINDOW_H", "主窗口高", 600, 1000, WINDOW_H, "size", False),
    ("ORIG_W", "缩略图最小宽", 150, 450, ORIG_W, "size", True),
    ("ORIG_H", "缩略图最小高", 150, 450, ORIG_H, "size", True),
    ("SWATCH_SIZE", "色块最小尺寸", 32, 64, SWATCH_SIZE, "size", True),
    ("PALETTE_COLUMNS", "调色板列数", 2, 8, PALETTE_COLUMNS, "size", True),
    # ---- 间距与结构 ----
    ("BAR_SPACING", "工具行间距", 0, 40, BAR_SPACING, "struct", True),
    ("CONTENT_SPACING", "页面垂直间距", 0, 40, CONTENT_SPACING, "struct", True),
    ("BODY_SPACING", "三列间距", 0, 40, BODY_SPACING, "struct", True),
    ("PALETTE_GRID_SPACING", "色块按钮间距", 0, 20, PALETTE_GRID_SPACING, "struct", True),
    ("LEFT_STRETCH", "左列宽度权重", 0, 10, LEFT_STRETCH, "struct", True),
    ("MID_STRETCH", "中列宽度权重", 0, 10, MID_STRETCH, "struct", True),
    ("RIGHT_STRETCH", "右列宽度权重", 0, 10, RIGHT_STRETCH, "struct", True),
]

GROUP_TITLES = {
    "size": "尺寸",
    "struct": "间距与结构",
}

# 三列 stretch 联动生效
_SPLIT_NAMES = ("LEFT_STRETCH", "MID_STRETCH", "RIGHT_STRETCH")


class LayoutTuner(QWidget):
    """布局调参器主窗口。"""

    def __init__(self, cfg: dict, parent=None):
        super().__init__(parent)
        self._cfg = cfg
        self._values: dict[str, int] = {p[0]: p[4] for p in PARAMS}
        self._controls: dict[str, tuple[QSlider, QSpinBox]] = {}

        self._build_ui()
        self._update_title()

    # ---------------- UI ----------------

    def _build_ui(self):
        root = QHBoxLayout(self)

        # 左：参数面板（按分组两个 QGroupBox）
        panel = QGroupBox("布局参数")
        pv = QVBoxLayout(panel)

        btn_sample = QPushButton("载入示例图")
        btn_sample.clicked.connect(self._load_sample)
        pv.addWidget(btn_sample)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        form_host = QWidget()
        host_v = QVBoxLayout(form_host)
        for group in ("size", "struct"):
            gbox = QGroupBox(GROUP_TITLES[group])
            form = QFormLayout(gbox)
            for name, label, lo, hi, default, g, live in PARAMS:
                if g != group:
                    continue
                row = QWidget()
                h = QHBoxLayout(row)
                h.setContentsMargins(0, 0, 0, 0)
                slider = QSlider(Qt.Orientation.Horizontal)
                slider.setRange(lo, hi)
                slider.setValue(default)
                spin = QSpinBox()
                spin.setRange(lo, hi)
                spin.setValue(default)
                h.addWidget(slider, 1)
                h.addWidget(spin)
                slider.valueChanged.connect(spin.setValue)
                spin.valueChanged.connect(slider.setValue)
                spin.valueChanged.connect(lambda v, n=name: self._on_change(n, v))
                self._controls[name] = (slider, spin)
                form.addRow(label, row)
            host_v.addWidget(gbox)
        scroll.setWidget(form_host)
        pv.addWidget(scroll, 1)

        btn_export = QPushButton("导出布局数据")
        btn_export.clicked.connect(self._export)
        pv.addWidget(btn_export)
        btn_reset = QPushButton("重置默认")
        btn_reset.clicked.connect(self._reset)
        pv.addWidget(btn_reset)
        root.addWidget(panel, 0)

        # 右：真实预览页
        self.preview = PreviewPage(self._cfg, parent=self)
        self.preview.status_message.connect(self._on_preview_status)
        root.addWidget(self.preview, 1)

        self.setWindowTitle("IxPaint 布局调参器")
        self.resize(1240, 760)

    # ---------------- 参数应用 ----------------

    def _on_change(self, name: str, value: int):
        self._values[name] = value
        self._apply(name)
        self._update_title()

    def _apply(self, name: str):
        v = self._values[name]
        if name in _SPLIT_NAMES:
            # 三列权重联动生效
            self.preview.set_split(self._values["LEFT_STRETCH"],
                                   self._values["MID_STRETCH"],
                                   self._values["RIGHT_STRETCH"])
        elif name == "ORIG_W" or name == "ORIG_H":
            self.preview.set_orig_size(self._values["ORIG_W"], self._values["ORIG_H"])
        elif name == "SWATCH_SIZE":
            self.preview.set_swatch_size(v)
        elif name == "PALETTE_COLUMNS":
            self.preview.set_palette_columns(v)
        elif name == "BAR_SPACING":
            self.preview.set_bar_spacing(v)
        elif name == "CONTENT_SPACING":
            self.preview.set_content_spacing(v)
        elif name == "BODY_SPACING":
            self.preview.set_body_spacing(v)
        elif name == "PALETTE_GRID_SPACING":
            self.preview.set_palette_spacing(v)
        # WINDOW_W/H：不实时生效（仅导出，供正式主窗口）

    def _update_title(self):
        self.setWindowTitle(
            f"IxPaint 布局调参器  主窗口 {self._values['WINDOW_W']}×{self._values['WINDOW_H']}"
        )

    # ---------------- 按钮 ----------------

    def _reset(self):
        for name, _, _, _, default, _, _ in PARAMS:
            self._controls[name][1].setValue(default)  # 触发 _on_change

    def _export(self):
        lines = [
            "# ---------------- 主窗口 ----------------",
            f"WINDOW_W = {self._values['WINDOW_W']}",
            f"WINDOW_H = {self._values['WINDOW_H']}",
            "",
            "# ---------------- 左列（缩略图） ----------------",
            f"ORIG_W = {self._values['ORIG_W']}",
            f"ORIG_H = {self._values['ORIG_H']}",
            "",
            "# ---------------- 右列（调色板） ----------------",
            f"SWATCH_SIZE = {self._values['SWATCH_SIZE']}",
            f"PALETTE_COLUMNS = {self._values['PALETTE_COLUMNS']}",
            "",
            "# ---------------- 布局结构（间距 / 分区） ----------------",
            f"BAR_SPACING = {self._values['BAR_SPACING']}",
            f"CONTENT_SPACING = {self._values['CONTENT_SPACING']}",
            f"BODY_SPACING = {self._values['BODY_SPACING']}",
            f"PALETTE_GRID_SPACING = {self._values['PALETTE_GRID_SPACING']}",
            f"LEFT_STRETCH = {self._values['LEFT_STRETCH']}",
            f"MID_STRETCH = {self._values['MID_STRETCH']}",
            f"RIGHT_STRETCH = {self._values['RIGHT_STRETCH']}",
        ]
        text = "\n".join(lines)
        print("\n==== 布局数据（复制发给开发回填 gui/layout.py） ====")
        print(text)
        print("==================================================")
        QMessageBox.information(
            self, "布局数据", text + "\n\n（已同时打印到控制台，可全选复制）")

    def _load_sample(self):
        """生成一张多彩示例图载入预览，方便调布局。"""
        import tempfile

        rng = np.random.RandomState(7)
        img = (rng.rand(160, 220, 3) * 255).astype(np.uint8)
        path = tempfile.gettempdir() + "\\ixpaint_layout_sample.png"
        Image.fromarray(img).save(path)
        self.preview.load_image(path)

    def _on_preview_status(self, msg: str):
        self.setWindowTitle(f"IxPaint 布局调参器  主窗口 "
                            f"{self._values['WINDOW_W']}×{self._values['WINDOW_H']} | {msg}")
