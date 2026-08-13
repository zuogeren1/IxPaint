"""配置编辑页：config.json 可视化编辑（画布 / 调色板 / 输入参数）。

- 调色板 40 色按钮网格（按 columns 排列），点击改色 → 发 palette_changed
- 画布默认色、UID 排除区域表格、输入参数表单
- 保存写回 config.json（load_config/save_config），保留未知字段
"""
from __future__ import annotations

import copy

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox, QColorDialog, QDoubleSpinBox, QFormLayout, QGroupBox,
    QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
    QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from config import load_config, save_config
from gui.util import make_color_button, qcolor_to_hex, set_color_button


class ConfigEditorPage(QWidget):
    """配置可视化编辑页。"""

    palette_changed = Signal(object)  # list[str] hex 颜色
    status_message = Signal(str)

    def __init__(self, cfg: dict, parent=None):
        super().__init__(parent)
        self._cfg = copy.deepcopy(cfg)
        self._color_buttons: dict[int, QPushButton] = {}
        self._build_ui()
        self._load_form()

    # ---------------- UI ----------------

    def _build_ui(self):
        root = QVBoxLayout(self)

        # 按钮行
        bar = QHBoxLayout()
        btn_save = QPushButton("保存")
        btn_save.clicked.connect(self._save)
        btn_reload = QPushButton("还原")
        btn_reload.clicked.connect(self._reload)
        bar.addWidget(btn_save)
        bar.addWidget(btn_reload)
        bar.addStretch(1)
        bar.addWidget(QLabel("提示：调色板改色即时生效于预览页"))
        root.addLayout(bar)

        # 三段表单
        body = QHBoxLayout()

        canvas_box = QGroupBox("画布")
        cf = QFormLayout(canvas_box)
        self.default_color_btn = QPushButton()
        self.default_color_btn.clicked.connect(self._pick_default_color)
        cf.addRow("默认色（跳过绘制）", self.default_color_btn)
        self.skip_default_cb = QCheckBox("跳过默认色格子")
        cf.addRow("", self.skip_default_cb)
        self.skip_uid_cb = QCheckBox("排除 UID 覆盖区域")
        cf.addRow("", self.skip_uid_cb)
        body.addWidget(canvas_box, 0)

        palette_box = QGroupBox("调色板")
        pf = QVBoxLayout(palette_box)
        pform = QFormLayout()
        self.columns_spin = QSpinBox()
        self.columns_spin.setRange(1, 8)
        self.columns_spin.valueChanged.connect(self._rebuild_palette_grid)
        pform.addRow("列数", self.columns_spin)
        pf.addLayout(pform)
        self.palette_grid_holder = QWidget()
        self._palette_grid_layout = QGridLayout(self.palette_grid_holder)
        self._palette_grid_layout.setSpacing(2)
        pf.addWidget(self.palette_grid_holder)
        body.addWidget(palette_box, 1)

        input_box = QGroupBox("输入（自动填色）")
        inf = QFormLayout(input_box)
        self.click_interval_spin = QDoubleSpinBox()
        self.click_interval_spin.setRange(0.0, 5.0)
        self.click_interval_spin.setSingleStep(0.01)
        self.click_interval_spin.setDecimals(2)
        inf.addRow("点击间隔（秒）", self.click_interval_spin)
        self.drag_interval_spin = QDoubleSpinBox()
        self.drag_interval_spin.setRange(0.0, 5.0)
        self.drag_interval_spin.setSingleStep(0.01)
        self.drag_interval_spin.setDecimals(2)
        inf.addRow("滑动间隔（秒）", self.drag_interval_spin)
        self.scroll_step_spin = QSpinBox()
        self.scroll_step_spin.setRange(1, 5000)
        inf.addRow("滚轮档距", self.scroll_step_spin)
        self.scroll_count_spin = QSpinBox()
        self.scroll_count_spin.setRange(1, 200)
        inf.addRow("滚动档数", self.scroll_count_spin)
        self.process_edit = QLineEdit()
        inf.addRow("游戏进程名", self.process_edit)
        body.addWidget(input_box, 0)

        root.addLayout(body, 1)

        # UID 区域表格
        uid_group = QGroupBox("UID 覆盖区域（left, top, right, bottom）")
        uv = QVBoxLayout(uid_group)
        self.uid_table = QTableWidget(0, 4)
        self.uid_table.setHorizontalHeaderLabels(["left", "top", "right", "bottom"])
        self.uid_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        uv.addWidget(self.uid_table)
        ubar = QHBoxLayout()
        btn_add = QPushButton("添加区域")
        btn_add.clicked.connect(self._add_uid_row)
        btn_del = QPushButton("删除选中")
        btn_del.clicked.connect(self._del_uid_rows)
        ubar.addWidget(btn_add)
        ubar.addWidget(btn_del)
        ubar.addStretch(1)
        uv.addLayout(ubar)
        root.addWidget(uid_group, 0)

    # ---------------- 表单加载 / 收集 ----------------

    def _load_form(self):
        canvas = self._cfg.get("canvas", {})
        set_color_button(self.default_color_btn, canvas.get("default_color", "#ffffff"))
        self.skip_default_cb.setChecked(canvas.get("skip_default_color", True))
        self.skip_uid_cb.setChecked(canvas.get("skip_uid_areas", False))

        pal = self._cfg.get("palette", {})
        self.columns_spin.setValue(pal.get("columns", 4))
        self._rebuild_palette_grid()  # 依据 _cfg 里的 colors 重建按钮

        inp = self._cfg.get("input", {})
        self.click_interval_spin.setValue(float(inp.get("click_interval", 0.04)))
        self.drag_interval_spin.setValue(float(inp.get("drag_interval", 0.02)))
        self.scroll_step_spin.setValue(int(inp.get("scroll_step", 120)))
        self.scroll_count_spin.setValue(int(inp.get("scroll_count", 20)))
        self.process_edit.setText(self._cfg.get("window_process", "Arknights.exe"))

        self.uid_table.setRowCount(0)
        for area in canvas.get("uid_areas", []):
            self._add_uid_row(list(area))

    def _collect(self) -> dict:
        """从表单收集回 cfg（保留未知字段）。"""
        cfg = copy.deepcopy(self._cfg)
        cfg["canvas"]["default_color"] = self.default_color_btn.property("hex")
        cfg["canvas"]["skip_default_color"] = self.skip_default_cb.isChecked()
        cfg["canvas"]["skip_uid_areas"] = self.skip_uid_cb.isChecked()
        cfg["canvas"]["uid_areas"] = self._collect_uid_areas()
        cfg["palette"]["columns"] = self.columns_spin.value()
        cfg["palette"]["colors"] = [btn.property("hex") for btn in self._ordered_color_buttons()]
        cfg["input"]["click_interval"] = self.click_interval_spin.value()
        cfg["input"]["drag_interval"] = self.drag_interval_spin.value()
        cfg["input"]["scroll_step"] = self.scroll_step_spin.value()
        cfg["input"]["scroll_count"] = self.scroll_count_spin.value()
        cfg["window_process"] = self.process_edit.text().strip() or "Arknights.exe"
        return cfg

    def _collect_uid_areas(self) -> list[list[int]]:
        areas = []
        for r in range(self.uid_table.rowCount()):
            row = []
            ok = True
            for c in range(4):
                item = self.uid_table.item(r, c)
                try:
                    row.append(int(item.text()) if item else 0)
                except ValueError:
                    ok = False
                    break
            if ok:
                areas.append(row)
        return areas

    # ---------------- 调色板网格 ----------------

    def _ordered_color_buttons(self) -> list[QPushButton]:
        return [self._color_buttons[i] for i in sorted(self._color_buttons)]

    def _rebuild_palette_grid(self):
        """按当前列数重建颜色按钮网格（保持已有颜色值）。"""
        cols = self.columns_spin.value()
        colors = self._cfg.get("palette", {}).get("colors", [])
        if not self._color_buttons:
            # 首次构建：按 cfg 颜色生成按钮
            for i, hex_color in enumerate(colors):
                self._make_color_button(i, hex_color)
        # 清空布局重新摆放
        while self._palette_grid_layout.count():
            item = self._palette_grid_layout.takeAt(0)
            if item.widget():
                item.widget().setParent(None)
        for i in sorted(self._color_buttons):
            self._palette_grid_layout.addWidget(self._color_buttons[i], i // cols, i % cols)

    def _make_color_button(self, index: int, hex_color: str):
        btn = make_color_button(self, index, hex_color, self._pick_color)
        self._color_buttons[index] = btn

    def _pick_color(self, index: int):
        btn = self._color_buttons[index]
        color = QColorDialog.getColor(QColor(btn.property("hex")), self, "选择颜色")
        if color.isValid():
            set_color_button(btn, qcolor_to_hex(color))
            self._cfg["palette"]["colors"][index] = qcolor_to_hex(color)
            self.palette_changed.emit(self._current_palette_hexes())
            self.status_message.emit(f"颜色 {index} 已改为 {qcolor_to_hex(color)}")

    def _pick_default_color(self):
        color = QColorDialog.getColor(
            QColor(self.default_color_btn.property("hex")), self, "选择画布默认色")
        if color.isValid():
            set_color_button(self.default_color_btn, qcolor_to_hex(color))

    def _current_palette_hexes(self) -> list[str]:
        return [btn.property("hex") for btn in self._ordered_color_buttons()]

    def sync_palette(self, hex_colors: list[str]):
        """预览页调色板修改后同步本页按钮显示（不发信号，避免信号回环）。"""
        self._cfg["palette"]["colors"] = list(hex_colors)
        for i, btn in self._color_buttons.items():
            set_color_button(btn, hex_colors[i])

    # ---------------- UID 表格 ----------------

    def _add_uid_row(self, values: list | None = None):
        r = self.uid_table.rowCount()
        self.uid_table.insertRow(r)
        for c in range(4):
            self.uid_table.setItem(r, c, QTableWidgetItem(str(values[c]) if values else ""))

    def _del_uid_rows(self):
        for r in sorted({i.row() for i in self.uid_table.selectedIndexes()}, reverse=True):
            self.uid_table.removeRow(r)

    # ---------------- 保存 / 还原 ----------------

    def _save(self):
        cfg = self._collect()
        try:
            save_config(cfg)
            self._cfg = cfg
            self.status_message.emit("配置已保存到 config.json")
        except Exception as e:
            QMessageBox.warning(self, "保存失败", str(e))

    def _reload(self):
        cfg = load_config()
        self._cfg = copy.deepcopy(cfg)
        self._color_buttons.clear()
        self._load_form()
        self.status_message.emit("已从 config.json 还原")
