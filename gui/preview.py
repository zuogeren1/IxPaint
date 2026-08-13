"""预览页：任意图片 → 缩放 24×24 → 调色板映射预览（GUI 核心页）。

左中右三列：
- 左：原图 / 缩放后 24×24 缩略图（QComboBox 切换）
- 中：24×24 调色板映射预览（PixelGridView 自适应容器大小）
- 右：调色板色块网格（每行 PALETTE_COLUMNS 色，点击改色实时重映射）

其他：拖放 / 打开图片、缩放模式（等比白底/拉伸）、采样（像素画/平滑）、
保存缩放图/映射图、保存调色板、palette_changed 双向联动。
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QCheckBox, QColorDialog, QComboBox, QFileDialog, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from core.convert import GRID_SIZE, map_scaled_image, scale_to_grid
from core.palette import Palette
from gui.layout import (
    BAR_SPACING, BODY_SPACING, CONTENT_SPACING, LEFT_STRETCH, MID_STRETCH,
    ORIG_H, ORIG_W, PALETTE_COLUMNS, PALETTE_GRID_SPACING, RIGHT_STRETCH,
    SWATCH_SIZE,
)
from gui.log import LOG
from gui.pixel_grid import PixelGridView, ThumbnailLabel
from gui.util import luminance, make_color_button, rgb_to_hex

# 调色板色块最小边长（容器小于该值时固定，防止过小不可点）
MIN_SWATCH = 32


class PreviewPage(QWidget):
    """图片缩放与映射预览页（左中右三列）。"""

    status_message = Signal(str)
    palette_changed = Signal(object)  # list[str] hex（预览页改色时发出，供配置页同步）

    def __init__(self, cfg: dict, ui: dict | None = None, parent=None):
        super().__init__(parent)
        self._ui = ui or {}  # 布局覆盖（layout_tuner 用）；不传 = 用 layout.py 常量
        self._palette = Palette.from_hex_list(cfg["palette"]["colors"])
        self._hex_colors: list[str] = list(cfg["palette"]["colors"])
        self._columns = self._ui_get("PALETTE_COLUMNS", PALETTE_COLUMNS)
        self._swatch_size = self._ui_get("SWATCH_SIZE", SWATCH_SIZE)
        self._img_path: str | None = None
        self._orig_size: tuple[int, int] | None = None
        self._orig_img: Image.Image | None = None      # 原图（缩略图显示用）
        self._scaled_rgb: np.ndarray | None = None     # 24×24 缩放后（未映射）
        self._grid_rgb: np.ndarray | None = None       # 24×24 映射后
        self._indices: np.ndarray | None = None        # 24×24 调色板索引
        self._pal_buttons: dict[int, QPushButton] = {}
        self._selected_index: int | None = None  # 当前选中的调色板色索引
        self._fill_monitor = None                # 自动填色子进程监视（gui/fill.FillMonitor）

        self._build_ui()
        # PreviewPage 自身也要接受拖放（拖到子控件空隙/空白区时目标控件就是它，
        # 否则 acceptDrops=False 直接拒绝拖放事件）
        self.setAcceptDrops(True)
        self._install_drop_filter()

    def _ui_get(self, name: str, default):
        """读取布局覆盖值（无覆盖时返回 layout.py 常量默认值）。"""
        return self._ui.get(name, default) if self._ui else default

    # ---------------- UI ----------------

    def _build_ui(self):
        self._root_layout = QVBoxLayout(self)
        root = self._root_layout
        root.setSpacing(self._ui_get("CONTENT_SPACING", CONTENT_SPACING))

        # 工具行
        self._bar_layout = QHBoxLayout()
        bar = self._bar_layout
        bar.setSpacing(self._ui_get("BAR_SPACING", BAR_SPACING))
        btn_open = QPushButton("打开图片…")
        btn_open.clicked.connect(self._pick_image)
        bar.addWidget(btn_open)
        bar.addStretch(1)
        btn_save_scaled = QPushButton("保存缩放图")
        btn_save_scaled.clicked.connect(self._save_scaled)
        bar.addWidget(btn_save_scaled)
        btn_save_grid = QPushButton("保存映射图")
        btn_save_grid.clicked.connect(self._save_grid)
        bar.addWidget(btn_save_grid)
        root.addLayout(bar)

        # 主体：左（缩略图+选项）| 中（映射预览）| 右（调色板）
        self._body_layout = QHBoxLayout()
        body = self._body_layout
        body.setSpacing(self._ui_get("BODY_SPACING", BODY_SPACING))

        # 左列：上 1/3 缩略图 + 下 2/3 转换选项
        left = QVBoxLayout()
        left.setSpacing(self._ui_get("CONTENT_SPACING", CONTENT_SPACING))
        self.thumb_combo = QComboBox()
        self.thumb_combo.addItem("原图")
        self.thumb_combo.addItem("缩放后 24×24")
        self.thumb_combo.currentIndexChanged.connect(self._show_thumb)
        left.addWidget(self.thumb_combo)
        self.thumb_label = ThumbnailLabel()
        self.thumb_label.setMinimumSize(self._ui_get("ORIG_W", ORIG_W),
                                        self._ui_get("ORIG_H", ORIG_H))
        self.thumb_label.dropped.connect(self._accept_urls)  # 拖放绑定缩略图
        left.addWidget(self.thumb_label, 1)  # 上 1/3

        opt = QGroupBox("转换选项")
        ov = QVBoxLayout(opt)
        ov.setSpacing(self._ui_get("CONTENT_SPACING", CONTENT_SPACING))
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("转换:"))
        self.fit_combo = QComboBox()
        self.fit_combo.addItem("等比（白底居中）", "contain")
        self.fit_combo.addItem("拉伸填满", "stretch")
        self.fit_combo.currentIndexChanged.connect(self._params_changed)
        r1.addWidget(self.fit_combo, 1)
        ov.addLayout(r1)
        r2 = QHBoxLayout()
        r2.addWidget(QLabel("采样:"))
        self.resample_combo = QComboBox()
        self.resample_combo.addItem("像素画（最近邻）", "nearest")
        self.resample_combo.addItem("照片（平滑）", "lanczos")
        self.resample_combo.currentIndexChanged.connect(self._params_changed)
        r2.addWidget(self.resample_combo, 1)
        ov.addLayout(r2)
        self.dither_cb = QCheckBox("抖动（误差扩散，模拟更多颜色）")
        self.dither_cb.toggled.connect(self._params_changed)
        ov.addWidget(self.dither_cb)
        ov.addSpacing(8)
        btn_fill = QPushButton("自动填色（管理员）")
        btn_fill.clicked.connect(self._start_fill)
        ov.addWidget(btn_fill)
        self.fill_state_label = QLabel("未启动")
        self.fill_state_label.setWordWrap(True)
        self.fill_state_label.setStyleSheet("color: #aaa; font-size: 11px;")
        ov.addWidget(self.fill_state_label)
        ov.addStretch(1)
        left.addWidget(opt, 2)  # 下 2/3
        body.addLayout(left, self._ui_get("LEFT_STRETCH", LEFT_STRETCH))

        # 中列：自适应映射预览（像素画画布）
        mid = QVBoxLayout()
        mid.setSpacing(self._ui_get("CONTENT_SPACING", CONTENT_SPACING))
        mid.addWidget(QLabel("24×24 画布（先单击调色板选色，再点击/拖动涂色）"))
        self.grid_view = PixelGridView()
        self.grid_view.cell_clicked.connect(self._on_cell_clicked)
        self.grid_view.cell_hovered.connect(self._on_cell_hovered)
        self.grid_view.cell_pressed.connect(self._on_cell_pressed)
        self.grid_view.dropped.connect(self._accept_urls)  # 拖放绑定图像预览
        mid.addWidget(self.grid_view, 1)
        body.addLayout(mid, self._ui_get("MID_STRETCH", MID_STRETCH))

        # 右列：调色板（单击选中，双击/按钮改色）
        right = QVBoxLayout()
        right.setSpacing(self._ui_get("CONTENT_SPACING", CONTENT_SPACING))
        self.pal_title = QLabel("调色板（单击选中）")
        right.addWidget(self.pal_title)
        sel_row = QHBoxLayout()
        sel_row.setSpacing(self._ui_get("BAR_SPACING", BAR_SPACING))
        self.selected_label = QLabel("未选中")
        self.selected_label.setStyleSheet("color: #bbb;")
        sel_row.addWidget(self.selected_label)
        self.edit_btn = QPushButton("修改颜色…")
        self.edit_btn.setEnabled(False)
        self.edit_btn.clicked.connect(self._edit_selected)
        sel_row.addWidget(self.edit_btn)
        sel_row.addStretch(1)
        right.addLayout(sel_row)
        self._pal_holder = QWidget()
        self.palette_grid = QGridLayout(self._pal_holder)
        self.palette_grid.setSpacing(self._ui_get("PALETTE_GRID_SPACING", PALETTE_GRID_SPACING))
        self.palette_grid.setContentsMargins(0, 0, 0, 0)
        self._build_palette_grid()
        right.addWidget(self._pal_holder, 1)
        body.addLayout(right, self._ui_get("RIGHT_STRETCH", RIGHT_STRETCH))

        root.addLayout(body, 1)

        self.info_label = QLabel("拖入图片或点击「打开图片」")
        self.info_label.setStyleSheet("color: #bbb;")
        root.addWidget(self.info_label)

    # ---------------- 拖放（任意子控件可拖入） ----------------

    def _install_drop_filter(self):
        """grid_view/thumb_label 自行处理拖放（自身 dragEnter/drop + dropped 信号）；
        其余子控件统一开启拖放 + eventFilter 兜底（页面任意位置可拖入）。
        注意：filter 若拦截这两个控件的 DragEnter 会抢先吞掉事件，故排除。"""
        for w in self.findChildren(QWidget):
            if w is self.grid_view or w is self.thumb_label:
                continue
            w.setAcceptDrops(True)
            w.installEventFilter(self)

    def eventFilter(self, obj, event):
        et = event.type()
        if et in (QEvent.Type.DragEnter, QEvent.Type.DragMove):
            # 无条件接受（不检查 hasUrls——enter/move 阶段 mimeData 可能未填充，
            # 不 accept 光标即显示禁止、Drop 不再派发）
            event.acceptProposedAction()
            if et == QEvent.Type.DragEnter:
                LOG.debug("[drop] DragEnter accept obj=%s", type(obj).__name__)
            return True
        elif et == QEvent.Type.Drop:
            LOG.debug("[drop] Drop obj=%s urls=%d",
                      type(obj).__name__, len(event.mimeData().urls()))
            self._accept_urls(event.mimeData().urls())
            return True
        elif et == QEvent.Type.Resize:
            if obj is self._pal_holder:
                self._resize_palette()  # 右列容器变化 → 色块自适应
            return False
        return super().eventFilter(obj, event)

    def dragEnterEvent(self, event: QDragEnterEvent):
        event.acceptProposedAction()
        LOG.debug("[drop] 页面 DragEnter accept")

    def dragMoveEvent(self, event: QDropEvent):
        event.acceptProposedAction()  # 持续接受，保证 Drop 派发

    def dropEvent(self, event: QDropEvent):
        LOG.debug("[drop] 页面 Drop urls=%d", len(event.mimeData().urls()))
        self._accept_urls(event.mimeData().urls())

    def _accept_urls(self, urls):
        """加载拖入的图片。兼容 QUrl 对象（拖放事件）与 str 路径（dropped 信号）。"""
        for u in urls:
            path = u.toLocalFile() if hasattr(u, "toLocalFile") else str(u)
            if path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp")):
                LOG.info("[drop] 加载图片: %s", path)
                self.load_image(path)
                return
            LOG.debug("[drop] 忽略非图片: %s", path)

    # ---------------- 图像加载与映射 ----------------

    def _pick_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "打开图片", "",
            "图片 (*.png *.jpg *.jpeg *.bmp *.gif *.webp);;所有文件 (*)",
        )
        if path:
            self.load_image(path)

    def _params_changed(self):
        self._remap()

    def load_image(self, path: str):
        """加载图片 → 缩放 → 映射，刷新预览。失败在信息栏提示。"""
        try:
            img = Image.open(path).convert("RGB")
            self._img_path = path
            self._orig_size = img.size
            self._orig_img = img
            self.thumb_combo.setCurrentIndex(0)
            LOG.info("[img] 加载 %s  尺寸 %s", path, img.size)
            self._remap(img=img)
        except Exception as e:
            LOG.exception("[img] 加载失败 %s: %s", path, e)
            self.info_label.setText(f"加载失败: {e}")
            self.status_message.emit(f"加载失败: {e}")

    def _remap(self, img: Image.Image | None = None):
        """（重）执行缩放与映射。参数变化或调色板更新后调用。"""
        if self._img_path is None and img is None:
            return
        try:
            src = img if img is not None else Image.open(self._img_path).convert("RGB")
            resample = Image.NEAREST if self.resample_combo.currentData() == "nearest" else Image.LANCZOS
            fit = self.fit_combo.currentData()
            dither = self.dither_cb.isChecked()
            self._indices = map_scaled_image(src, self._palette, GRID_SIZE,
                                             fit=fit, resample=resample, dither=dither)
            self._scaled_rgb = np.asarray(scale_to_grid(src, GRID_SIZE, fit=fit, resample=resample),
                                          dtype=np.uint8)
            self._grid_rgb = np.asarray(
                [self._palette.colors[i] for i in self._indices.reshape(-1)],
                dtype=np.uint8,
            ).reshape(GRID_SIZE, GRID_SIZE, 3)
            self.grid_view.set_data(self._grid_rgb)
            self._show_thumb()
            self._update_info()
            LOG.debug("[img] 重映射完成 dither=%s 使用 %d 色",
                      dither, len(set(int(v) for v in self._indices.reshape(-1))))
        except Exception as e:
            LOG.exception("[img] 处理失败: %s", e)
            self.info_label.setText(f"处理失败: {e}")
            self.status_message.emit(f"处理失败: {e}")

    def _show_thumb(self):
        """按 thumb_combo 切换：原图 / 缩放后 24×24 调色板映射结果。

        模式 0 显示原图；模式 1 显示 _grid_rgb——缩放 + 调色板映射后的
        24×24（只含调色板 40 色）。均最近邻硬边放大（不模糊）。
        """
        if self._img_path is None:
            return
        try:
            if self.thumb_combo.currentIndex() == 0:
                img = self._orig_img if self._orig_img is not None \
                    else Image.open(self._img_path).convert("RGB")
            else:
                img = Image.fromarray(self._grid_rgb) if self._grid_rgb is not None else None
            self.thumb_label.set_image(img)
            LOG.debug("[img] 缩略图模式 %d 尺寸 %s", self.thumb_combo.currentIndex(),
                      img.size if img is not None else None)
        except Exception as e:
            LOG.exception("[img] 缩略图失败: %s", e)
            self.info_label.setText(f"缩略图失败: {e}")

    # ---------------- 像素画涂色 ----------------

    def _on_cell_pressed(self, r: int, c: int, rgb: tuple[int, int, int]):
        """点击/拖动中列格子 → 用选中的调色板颜色涂色（实时刷新）。"""
        if self._indices is None:
            return
        if self._selected_index is None:
            self.status_message.emit("请先单击右侧调色板选择颜色，再点击/拖动格子涂色")
            return
        idx = self._selected_index
        if int(self._indices[r, c]) == idx:
            return  # 已同色，跳过
        self._indices[r, c] = idx
        self._grid_rgb[r, c] = self._palette.colors[idx]
        self.grid_view.set_data(self._grid_rgb)
        LOG.debug("[paint] 涂色 (%d,%d) -> #%d %s", r, c, idx, self._hex_colors[idx])

    def _update_info(self):
        o = f"{self._orig_size[0]}×{self._orig_size[1]}" if self._orig_size else "?"
        used = len(set(int(v) for v in self._indices.reshape(-1)))
        self.info_label.setText(
            f"原图 {o} → {GRID_SIZE}×{GRID_SIZE} | 使用 {used} 色 | "
            f"缩放={self.fit_combo.currentText()} 采样={self.resample_combo.currentText()} | "
            f"悬停/点击格查看颜色"
        )

    # ---------------- 格信息 ----------------

    def _on_cell_hovered(self, r: int, c: int, rgb: tuple[int, int, int]):
        self.status_message.emit(
            f"({r}, {c})  RGB{rgb}  {rgb_to_hex(rgb)}  "
            f"调色板索引 {int(self._indices[r, c])}"
        )

    def _on_cell_clicked(self, r: int, c: int, rgb: tuple[int, int, int]):
        idx = int(self._indices[r, c])
        self.status_message.emit(
            f"点击 ({r}, {c})  映射色 {rgb_to_hex(tuple(self._palette.colors[idx]))} "
            f"(索引 {idx})"
        )

    # ---------------- 调色板（预览页内改色） ----------------

    def _build_palette_grid(self):
        while self.palette_grid.count():
            item = self.palette_grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._pal_buttons.clear()
        for i, hex_c in enumerate(self._hex_colors):
            btn = make_color_button(self._pal_holder, i, hex_c,
                                    self._select_palette_color,
                                    size=self._swatch_size,
                                    on_double_click=self._edit_palette_color)
            self._pal_buttons[i] = btn
            self.palette_grid.addWidget(btn, i // self._columns, i % self._columns)
        self._refresh_swatch_styles()
        self._resize_palette()

    def _resize_palette(self):
        """右列容器变化 → 方形色块自适应（cell = 可用空间/行列数，下限 MIN_SWATCH）。"""
        if not self._pal_buttons:
            return
        cols = max(1, self._columns)
        rows = -(-len(self._pal_buttons) // cols)  # ceil
        sp = self.palette_grid.spacing()
        w = max(1, self._pal_holder.width() - sp * 2)
        h = max(1, self._pal_holder.height() - sp * 2)
        cell = max(MIN_SWATCH, min((w - sp * (cols - 1)) // cols,
                                   (h - sp * (rows - 1)) // rows))
        for btn in self._pal_buttons.values():
            if btn.width() != cell:
                btn.setFixedSize(cell, cell)

    def _select_palette_color(self, index: int):
        """单击=选择颜色：高亮选中 + 状态栏/选中行显示。"""
        self._selected_index = index
        self._refresh_swatch_styles()
        hex_c = self._hex_colors[index]
        self.selected_label.setText(f"已选 #{index}: {hex_c}")
        self.edit_btn.setEnabled(True)
        self.status_message.emit(
            f"已选择颜色 #{index}: {hex_c}（点「修改颜色…」或双击色块可改色）"
        )

    def _edit_selected(self):
        """「修改颜色…」按钮：对当前选中的颜色弹 QColorDialog。"""
        if self._selected_index is not None:
            self._edit_palette_color(self._selected_index)

    def _edit_palette_color(self, index: int):
        """双击=修改调色板颜色（QColorDialog），修改后实时重映射。"""
        color = QColorDialog.getColor(QColor(self._hex_colors[index]), self, "选择颜色")
        if color.isValid():
            self._hex_colors[index] = color.name()
            self._refresh_swatch_styles()
            self._rebuild_palette()
            self.palette_changed.emit(list(self._hex_colors))
            self.status_message.emit(f"颜色 {index} 已改为 {color.name()}")

    def _refresh_swatch_styles(self):
        """重绘色块按钮样式（选中项高亮边框，其余普通）。"""
        for i, btn in self._pal_buttons.items():
            hex_c = self._hex_colors[i]
            fg = "#000" if luminance(hex_c) > 0.5 else "#fff"
            border = "border: 3px solid #ffcc00;" if i == self._selected_index \
                else "border: 1px solid #555;"
            btn.setStyleSheet(f"background-color: {hex_c}; color: {fg}; {border}")
            btn.setText(hex_c)
            btn.setToolTip(f"#{i}: {hex_c}")

    def _rebuild_palette(self):
        self._palette = Palette.from_hex_list(self._hex_colors)
        self._remap()

    def reload_palette(self, hex_colors: list[str]):
        """配置页调色板修改后：更新本页调色板按钮 + 重映射预览。"""
        self._hex_colors = list(hex_colors)
        self._build_palette_grid()
        self._rebuild_palette()
        self.status_message.emit("调色板已更新，预览已重映射")

    # ---------------- 保存图片 ----------------

    def _save_scaled(self):
        if self._scaled_rgb is None:
            self.status_message.emit("尚未加载图片")
            return
        path, _ = QFileDialog.getSaveFileName(self, "保存缩放图", "scaled_24.png", "PNG (*.png)")
        if path:
            Image.fromarray(self._scaled_rgb).save(path)
            self.status_message.emit(f"已保存缩放图: {path}")

    def _save_grid(self):
        if self._grid_rgb is None:
            self.status_message.emit("尚未加载图片")
            return
        path, _ = QFileDialog.getSaveFileName(self, "保存映射图", "mapped_24.png", "PNG (*.png)")
        if path:
            Image.fromarray(self._grid_rgb).save(path)
            self.status_message.emit(f"已保存映射图: {path}（可直接用 cli.py 填色）")

    # ---------------- 自动填色（管理员提权子进程） ----------------

    def _start_fill(self):
        """以管理员权限启动自动填色子进程（打包后 exe --fill，复用 cli auto 流程）。"""
        if self._grid_rgb is None:
            self.status_message.emit("请先加载图片")
            return
        if self._fill_monitor is not None:
            self.status_message.emit("已有填色进程在运行（可 F8 停止）")
            return
        ret = QMessageBox.question(
            self, "自动填色",
            "将以管理员权限启动自动填色子进程。\n\n"
            "· 进度显示在游戏内叠加层（与命令行填色一致）\n"
            "· 按 F8 可随时停止\n"
            "· 期间请保持游戏窗口可见\n\n继续？",
        )
        if ret != QMessageBox.StandardButton.Yes:
            return
        from gui.fill import FillMonitor, start_auto_fill

        h = start_auto_fill(self._grid_rgb)
        if h is None:
            self.fill_state_label.setText("启动失败（UAC 取消或系统错误）")
            self.status_message.emit("自动填色启动失败")
            return
        self._fill_monitor = FillMonitor(h, self)
        self._fill_monitor.finished.connect(self._on_fill_finished)
        self.fill_state_label.setText(
            "已启动（管理员填色中…切到游戏窗口看叠加层进度，F8 停止）")
        self.status_message.emit("自动填色已启动（管理员子进程）")

    def _on_fill_finished(self, code: int):
        self.fill_state_label.setText(f"填色进程已结束（退出码 {code}）")
        self._fill_monitor = None
        self.status_message.emit(f"自动填色结束（退出码 {code}）")

    # ---------------- 布局调整（layout_tuner 实时调用） ----------------

    def set_orig_size(self, w: int, h: int):
        """左列缩略图最小尺寸（自适应缩放的下限参考）。"""
        self.thumb_label.setMinimumSize(w, h)

    def set_swatch_size(self, n: int):
        self._swatch_size = n
        self._build_palette_grid()

    def set_palette_columns(self, n: int):
        self._columns = n
        self._build_palette_grid()

    # ---- 布局结构（间距 / 分区）----

    def set_bar_spacing(self, n: int):
        self._bar_layout.setSpacing(n)

    def set_content_spacing(self, n: int):
        self._root_layout.setSpacing(n)
        for i in range(self._body_layout.count()):
            item = self._body_layout.itemAt(i)
            if item.layout():
                item.layout().setSpacing(n)

    def set_body_spacing(self, n: int):
        self._body_layout.setSpacing(n)

    def set_palette_spacing(self, n: int):
        self.palette_grid.setSpacing(n)

    def set_split(self, left_stretch: int, mid_stretch: int, right_stretch: int):
        """三列宽度权重（stretch）。Qt 修改后自动 relayout。"""
        self._body_layout.setStretch(0, left_stretch)
        self._body_layout.setStretch(1, mid_stretch)
        self._body_layout.setStretch(2, right_stretch)