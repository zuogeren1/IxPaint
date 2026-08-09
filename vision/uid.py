"""UID 覆盖区域 → 格子坐标转换。"""


def area_to_cells(areas: list[tuple[int, int, int, int]]) -> set[tuple[int, int]]:
    """把排除区域列表转为格子坐标集合。"""
    cells = set()
    for r0, c0, r1, c1 in areas:
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                cells.add((r, c))
    return cells
