"""调色板：颜色列表 + RGB 最近色查找（KD-Tree）。"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


class Palette:
    """固定颜色集合，支持最近色查询。

    colors: list[tuple[int,int,int]]，顺序即游戏内调色板顺序（上→下、左→右）。
    """

    def __init__(self, colors: list[tuple[int, int, int]]):
        if not colors:
            raise ValueError("调色板不能为空")
        self.colors = [tuple(int(c) for c in rgb) for rgb in colors]
        self._tree = cKDTree(np.array(self.colors, dtype=np.float64))

    def __len__(self) -> int:
        return len(self.colors)

    def nearest_index(self, rgb: tuple[int, int, int]) -> int:
        """返回调色板中与 rgb 欧氏距离最近的颜色的索引。"""
        q = np.array(rgb, dtype=np.float64).reshape(1, -1)
        _, idx = self._tree.query(q, k=1)
        return int(idx[0])

    def nearest_rgb(self, rgb: tuple[int, int, int]) -> tuple[int, int, int]:
        return self.colors[self.nearest_index(rgb)]

    def nearest_neighbor_dist(self, rgb: tuple[int, int, int], exclude_index: int) -> float:
        """调色板中与该色最近的其他颜色的欧氏距离。

        排除自身索引：用于判定容差——容差超过该距离一半会混淆相近色。
        """
        q = np.array(rgb, dtype=np.float64).reshape(1, -1)
        d, idx = self._tree.query(q, k=2)
        # k=2: 第一个是自身(距离 0),第二个是最近邻居
        return float(d[0][1]) if len(idx[0]) > 1 and idx[0][1] != exclude_index else float("inf")

    def safe_tol(self, rgb: tuple[int, int, int], index: int | None = None,
                 cap: float = 24.0) -> float:
        """该目标色的判定容差：min(cap, 最近邻居距离*0.6)。

        游戏画布涂色与调色板原色偏差可达 ~23（画笔纹理/渐变，实测深红
        格 5 点采样最近点距原色 22.6）——固定 tol=18 会把偏差边缘的格子
        误判红。容差按目标色在调色板中的孤立程度放大：深色孤立色安全
        容差大（< 邻居距离即不混淆），浅色相近色收紧（调色板最小色差
        7.3，如 #fcefea/#fbf6e8）。
        """
        i = index if index is not None else self.nearest_index(rgb)
        d = self.nearest_neighbor_dist(rgb, i)
        return min(cap, d * 0.6)

    def grid_map(self, grid: np.ndarray) -> np.ndarray:
        """把 (H,W,3) 的 RGB 图像逐像素映射为调色板颜色。

        用 KD-Tree 的 batch query 一次查完，返回同形状的映射结果。
        """
        h, w, _ = grid.shape
        flat = grid.reshape(-1, 3).astype(np.float64)
        _, idx = self._tree.query(flat, k=1)
        mapped = np.array([self.colors[i] for i in idx], dtype=np.uint8)
        return mapped.reshape(h, w, 3)

    def grid_indices(self, grid: np.ndarray) -> np.ndarray:
        """返回 (H,W) 的颜色索引矩阵。"""
        h, w, _ = grid.shape
        flat = grid.reshape(-1, 3).astype(np.float64)
        _, idx = self._tree.query(flat, k=1)
        return idx.reshape(h, w)

    @classmethod
    def from_hex_list(cls, hex_colors: list[str]) -> "Palette":
        """从 '#RRGGBB' 字符串列表构建调色板。"""
        colors = []
        for h in hex_colors:
            h = h.strip().lstrip("#")
            colors.append(tuple(int(h[i : i + 2], 16) for i in (0, 2, 4)))
        return cls(colors)
