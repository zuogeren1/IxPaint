"""绘制计划：按颜色分组，生成「选色 → 批量填格」步骤序列。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PlanStep:
    """一步绘制动作。

    kind: "select_color"（滚动调色板选中某色）或 "fill_cells"（点击若干格子）。
    """

    kind: str
    color_index: int = -1
    cells: list[tuple[int, int]] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


@dataclass
class DrawPlan:
    steps: list[PlanStep]
    colors_used: int = 0
    excluded_cells: int = 0

    def to_json(self) -> dict:
        return {
            "steps": [
                {
                    "kind": s.kind,
                    "color_index": s.color_index,
                    "cells": [list(c) for c in s.cells],
                    **s.meta,
                }
                for s in self.steps
            ],
            "colors_used": self.colors_used,
            "excluded_cells": self.excluded_cells,
        }


def generate_plan(indices: np.ndarray, columns: int = 4, exclude: set[tuple[int, int]] | None = None) -> DrawPlan:
    """把 (H,W) 的颜色索引矩阵转为绘制计划。

    策略：按颜色分组——同色的格子集中一次填完，减少调色板滚动次数。
    组间按「滚动成本」排序：与当前可见行差距小的颜色先画。

    参数:
        exclude: 需要排除的格子坐标集合（如 UID 覆盖区域），这些格子不画。
    """
    h, w = indices.shape
    exclude = exclude or set()
    # 颜色索引 → 格子列表
    groups: dict[int, list[tuple[int, int]]] = {}
    for r in range(h):
        for c in range(w):
            if (r, c) in exclude:
                continue
            idx = int(indices[r, c])
            groups.setdefault(idx, []).append((r, c))

    # 颜色索引 → 行号（4 列布局，索引 = 行*columns + 列）
    def row_of(idx: int) -> int:
        return idx // columns

    # 贪心排序：从行 0 开始，每次挑与当前行距离最近的颜色组
    ordered = []
    current_row = 0
    remaining = dict(groups)
    while remaining:
        best = min(remaining, key=lambda i: abs(row_of(i) - current_row))
        ordered.append(best)
        current_row = row_of(best)
        del remaining[best]

    steps = []
    for idx in ordered:
        cells = groups[idx]
        # 就近排列格子：先左上后右下（视觉上更顺）
        cells.sort(key=lambda p: (p[0], p[1]))
        steps.append(PlanStep(kind="select_color", color_index=idx))
        steps.append(PlanStep(kind="fill_cells", color_index=idx, cells=cells))

    return DrawPlan(steps=steps, colors_used=len(groups), excluded_cells=len(exclude))
