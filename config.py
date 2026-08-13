"""配置读写（JSON）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if getattr(sys, "frozen", False):
    # PyInstaller 单 exe：config.json 放 exe 同目录（打包时作为外部数据，不写进 _MEIPASS）
    CONFIG_PATH = Path(sys.executable).parent / "config.json"
else:
    CONFIG_PATH = Path(__file__).parent / "config.json"

DEFAULT_CONFIG = {
    "canvas": {
        "width": 24,
        "height": 24,
        # 画布默认色（新画布格子颜色）——同色格子跳过绘制
        "default_color": "#ffffff",
        "skip_default_color": True,
        # UID 覆盖区域排除（false=全部格子参与绘制）
        "skip_uid_areas": False,
        "uid_areas": [],
    },
    "palette": {
        "columns": 4,
        # 游戏内调色板全部颜色，顺序为从上到下、从左到右
        "colors": [
            "#212121", "#adadad", "#e1ded6", "#ffffff",
            "#d32f36", "#9c0a00", "#d60c4a", "#e6968d",
            "#fe9875", "#f7d0c0", "#fcefea", "#fbf6e8",
            "#dcd2c8", "#e2ceab", "#d56322", "#d48c42",
            "#f29900", "#f9c933", "#fce499", "#b3b47a",
            "#c1d972", "#6c6e00", "#b19155", "#a98f74",
            "#aa9228", "#3f2b12", "#74491f", "#534658",
            "#2a2446", "#394599", "#5a459d", "#baa3d7",
            "#b6bcdf", "#a9acbe", "#63abb9", "#b4d2dc",
            "#91d8e6", "#47aea0", "#b6d3c8", "#273864",
        ],
    },
    "input": {
        # 自动填色（--auto）参数
        "click_interval": 0.04,   # 两次点击间延迟（秒，默认 40ms）
        "drag_interval": 0.02,    # 滑动填色：每格拖动间隔（秒，画布拖动连填）
        "scroll_step": 120,       # 每档滚轮 delta（正=向上）
        "scroll_count": 20,       # 到顶/到底固定滚动档数（不逐档判断，效率优先）
    },
    "window_process": "Arknights.exe",
}


def load_config(path: Path = CONFIG_PATH) -> dict:
    """读取配置；文件不存在则创建默认配置并返回。"""
    if not path.exists():
        save_config(DEFAULT_CONFIG, path)
        return json.loads(json.dumps(DEFAULT_CONFIG))
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(cfg: dict, path: Path = CONFIG_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
