"""GUI 主窗口：三个页签（预览 / 配置 / 调试）。

入口: python -m gui  （--tuner 打开布局调参器）
"""
from __future__ import annotations

import sys

from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QMainWindow, QTabWidget

from config import load_config
from gui.config_editor import ConfigEditorPage
from gui.debug_view import DebugPage
from gui.layout import WINDOW_H, WINDOW_W
from gui.log import LOG
from gui.preview import PreviewPage


class _DropForward(QObject):
    """Application 级拖放转发：菜单栏/页签栏/工具行/任意控件上拖入图片
    都接受并转发给预览页加载（Qt 拖放只派发给光标下最深的控件，不处理
    的控件会导致光标禁止、Drop 不派发）。"""

    def __init__(self, accept_urls):
        super().__init__()
        self._accept_urls = accept_urls

    def eventFilter(self, obj, event):
        et = event.type()
        if et == QEvent.Type.DragEnter:
            event.acceptProposedAction()
            LOG.debug("[drop] 全局 DragEnter accept obj=%s", type(obj).__name__)
            return True
        if et == QEvent.Type.DragMove:
            event.acceptProposedAction()
            return True
        if et == QEvent.Type.Drop:
            LOG.debug("[drop] 全局 Drop obj=%s", type(obj).__name__)
            self._accept_urls(event.mimeData().urls())
            return True
        return False


def ensure_on_screen(win) -> None:
    """窗口位置校正：保证窗口（含顶部菜单栏）完全在主屏可用区内。

    总是把窗口 clamp 进可用区——部分相交（如顶部工具栏出屏）时也会校正；
    尺寸超出可用区则收缩。记录校正前后位置到日志。
    """
    from PySide6.QtWidgets import QApplication

    screen = QApplication.primaryScreen()
    if screen is None:
        return
    avail = screen.availableGeometry()
    geo = win.frameGeometry()
    before = (geo.x(), geo.y(), geo.width(), geo.height())
    # 尺寸超出可用区 → 收缩
    if geo.width() > avail.width() or geo.height() > avail.height():
        win.resize(min(geo.width(), avail.width()), min(geo.height(), avail.height()))
        geo = win.frameGeometry()
    # 位置 clamp 进可用区（完全可见）
    x = max(avail.left(), min(geo.x(), avail.right() - geo.width()))
    y = max(avail.top(), min(geo.y(), avail.bottom() - geo.height()))
    win.move(x, y)
    after = (x, y, geo.width(), geo.height())
    LOG.info("[win] ensure_on_screen 可用区=%s 校正 %s -> %s",
             (avail.x(), avail.y(), avail.width(), avail.height()), before, after)


class _MainWindow(QMainWindow):
    """主窗口：重写拖放方法无条件接受文件拖入（直接兜底）。

    QMainWindow 的 dragEnterEvent 是 C++ 虚函数——实例属性赋值不生效，
    必须子类重写。findDragTarget 找到的拖放目标通常是主窗口（菜单栏/页签栏
    等子控件沿父链向上），这里的重写确保事件到达即被接受并转发给预览页。
    """

    _accept_urls = None  # 由 build_main_window 注入

    def dragEnterEvent(self, event):
        event.acceptProposedAction()
        LOG.debug("[drop] QMainWindow DragEnter accept")

    def dragMoveEvent(self, event):
        event.acceptProposedAction()

    def dropEvent(self, event):
        LOG.debug("[drop] QMainWindow Drop")
        if self._accept_urls is not None:
            self._accept_urls(event.mimeData().urls())


def build_main_window(cfg: dict, app: QApplication | None = None) -> QMainWindow:
    """构造主窗口（需已存在 QApplication 实例）。"""
    win = _MainWindow()
    win.setWindowTitle("IxPaint 奇象巡展绘画助手")
    win.resize(WINDOW_W, WINDOW_H)

    tabs = QTabWidget()
    preview = PreviewPage(cfg)
    config_editor = ConfigEditorPage(cfg)
    debug_view = DebugPage(cfg)
    tabs.addTab(preview, "预览")
    tabs.addTab(config_editor, "配置")
    tabs.addTab(debug_view, "调试")
    win.setCentralWidget(tabs)

    # 菜单
    menubar = win.menuBar()
    file_menu = menubar.addMenu("文件")
    act_open = QAction("打开图片…", win)
    act_open.triggered.connect(preview._pick_image)
    file_menu.addAction(act_open)
    act_quit = QAction("退出", win)
    act_quit.triggered.connect(win.close)
    file_menu.addAction(act_quit)

    # 调色板双向联动（无回环：预览→配置走 sync_palette 不发信号，配置→预览走 reload）
    config_editor.palette_changed.connect(preview.reload_palette)
    preview.palette_changed.connect(config_editor.sync_palette)
    for page in (preview, config_editor, debug_view):
        page.status_message.connect(win.statusBar().showMessage)

    # 关键：主窗口必须 acceptDrops——Qt 拖放管理器(findDragTarget)只把事件派发给
    # acceptDrops 的控件或其祖先。QMainWindow 默认 False → 拖到菜单栏/页签栏/工具行
    # 时找不到目标，DragEnter 根本不派发（光标禁止，app filter 也收不到）。
    # 设置后任意子控件区域拖入都会被接受；_MainWindow 重写的拖放方法直接转发加载。
    win.setAcceptDrops(True)
    win._accept_urls = preview._accept_urls

    # Application 级拖放：窗口任意位置（含菜单栏/页签栏）拖入图片都能加载
    if app is not None:
        forward = _DropForward(preview._accept_urls)
        app.installEventFilter(forward)
        win._drop_forward = forward  # 保活，防 GC

    # 父窗口关闭不会向子部件转发 closeEvent → 显式清理调试线程（退出时无 QThread 警告）
    if app is not None:
        app.aboutToQuit.connect(debug_view.shutdown)

    win.statusBar().showMessage("就绪")
    return win


def main() -> int:
    cfg = load_config()
    app = QApplication(sys.argv)
    app.setApplicationName("IxPaint 像素画助手")
    win = build_main_window(cfg, app)
    win.show()
    ensure_on_screen(win)
    return app.exec()
