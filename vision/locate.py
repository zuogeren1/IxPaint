"""图像识别定位：画布网格 + 调色板色块。

画布网格线特征（实测截图）：浅灰色 (~RGB 235)，1px 宽，间距 42px，
25 条水平线 + 25 条垂直线。画布被绘制后部分网格线会被内容遮挡 →
用「灰度线投影 + 枚举锚点拟合等距网格」算法，容忍缺线。

调色板：右侧面板内 4 列纯色方块。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# 网格线灰度范围（实测 235，留容差 225~250；白 255 不命中）
GRID_GRAY_LO, GRID_GRAY_HI = 225, 250
# 最小投影长度（画布宽度/高度的比例，实测画布 ~1000px，线贯穿全画布）
MIN_LINE_FRACTION = 0.35
# 拟合容差
FIT_TOL = 3
MIN_HIT_RATIO = 0.4  # 网格命中率下限（窗口化后部分网格线被缩放模糊，放宽后补全缺线）


@dataclass
class CanvasInfo:
    """识别出的画布：网格线位置 + 每个格子的点击中心。"""

    left: int
    top: int
    right: int
    bottom: int
    rows: int  # 格子行数（如 24）
    cols: int  # 格子列数（如 24）
    h_lines: list[float]  # rows+1 条水平线的 y 坐标
    v_lines: list[float]  # cols+1 条垂直线的 x 坐标
    cell_w: float = 0.0
    cell_h: float = 0.0

    def __post_init__(self):
        self.cell_w = (self.right - self.left) / max(1, self.cols)
        self.cell_h = (self.bottom - self.top) / max(1, self.rows)

    def cell_center(self, r: int, c: int) -> tuple[int, int]:
        """第 r 行第 c 列格子的中心屏幕坐标。"""
        x = int((self.v_lines[c] + self.v_lines[c + 1]) / 2)
        y = int((self.h_lines[r] + self.h_lines[r + 1]) / 2)
        return x, y


@dataclass
class PaletteInfo:
    """识别出的调色板：色块网格中心 + 每格颜色。"""

    grid: list[list[tuple[int, int]]]  # grid[row][col] = 中心屏幕坐标
    colors: list[list[tuple[int, int, int]]]  # grid[row][col] = BGR 颜色
    swatch_w: int
    swatch_h: int

    @property
    def rows(self) -> int:
        return len(self.grid)

    @property
    def cols(self) -> int:
        return len(self.grid[0]) if self.grid else 0


# ---------------------------------------------------------------- 工具

def _merge_peaks(positions: list[int], gap: int = 3) -> list[int]:
    """连续段中心合并：相邻行/列属于同一条线时取均值。"""
    merged = []
    for p in sorted(positions):
        if merged and p - merged[-1][-1] <= gap:
            merged[-1].append(p)
        else:
            merged.append([p])
    return [int(np.mean(g)) for g in merged]


def _fit_grid(lines: list[float], expected: int) -> list[float] | None:
    """把检测到的线拟合成等距网格，容忍缺线。

    枚举每条检测线（及其 ±gap 偏移）作为锚点，生成期望序列，
    统计命中率，返回命中率最高的完整序列；低于阈值返回 None。
    """
    lines = sorted(set(lines))
    if len(lines) < 5:
        return None

    # 确定间距：相邻间距的众数（排除特大间隙）
    gaps = np.diff(lines)
    gaps = gaps[gaps < 120]
    if len(gaps) < 3:
        return None
    gap = float(np.median(gaps))
    if gap < 15 or gap > 90:
        return None

    best = (0, None)
    anchors = []
    for l in lines:
        anchors.extend([l, l - gap, l + gap])
    for a in anchors:
        seq = [a + k * gap for k in range(expected)]
        hits = 0
        for pos in seq:
            if any(abs(pos - l) <= FIT_TOL for l in lines):
                hits += 1
        if hits > best[0]:
            best = (hits, seq)

    hits, seq = best
    if hits < expected * MIN_HIT_RATIO:
        return None
    return seq


def _line_positions(mask: np.ndarray, axis: int, min_len: int) -> list[int]:
    """在二值图 mask 上，沿 axis 找贯穿长度 >= min_len 的线位置。"""
    if axis == 0:  # 水平线：每行计数
        counts = (mask > 0).sum(axis=1)
        positions = [y for y, c in enumerate(counts) if c >= min_len]
    else:  # 垂直线：每列计数
        counts = (mask > 0).sum(axis=0)
        positions = [x for x, c in enumerate(counts) if c >= min_len]
    return _merge_peaks(positions)


def _sample_color(bgr_img: np.ndarray, x: int, y: int, radius: int = 3) -> tuple[int, int, int]:
    """采样 (x,y) 周围 radius×radius 区域的平均 BGR 颜色；越界时返回 (0,0,0)。"""
    h, w = bgr_img.shape[:2]
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return (0, 0, 0)
    patch = bgr_img[y0:y1, x0:x1]
    return tuple(int(v) for v in patch.mean(axis=(0, 1)))


def find_navigator(bgr_img: np.ndarray) -> tuple[int, int, int, int] | None:
    """定位导航器内容区（画布缩略图）：#19fcff 边框粗定位，再找内容区边界。

    导航器显示画布 24×24 缩略图，与画布格子一一对应（每格 ~10.5px），
    不受画布光标遮挡影响——用于填格检测的颜色采样。
    内容区 = 边框内侧的白色/彩色/深色内容区域（面板灰 #3f3f3f 与内容的分界；
    深色格子也能识别，否则顶部深色内容行会被裁掉）。
    """
    bgr = bgr_img.astype(int)
    mask = (
        (abs(bgr[:, :, 0] - 255) < 40)
        & (abs(bgr[:, :, 1] - 252) < 40)
        & (abs(bgr[:, :, 2] - 25) < 40)
    )
    ys, xs = np.where(mask)
    if len(ys) < 100:
        return None
    # 边框粗区域
    bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    h, w = bgr_img.shape[:2]

    # 在边框内侧找内容区边界（面板灰 #3f3f3f 与内容的过渡）
    def content_span(axis_probe: np.ndarray) -> tuple[int, int] | None:
        """沿 probe 找内容像素范围（内容区边界）。

        内容 = 白色 | 偏红系 | 与面板灰 #3f3f3f 显著不同（深色/彩色格子，
        如 #212121 深灰或紫色系——只认白色/红系会裁掉顶部深色内容行）。
        排除青色边框像素。uint8 减法会下溢，先转 int。
        """
        p = axis_probe.astype(int)
        not_border = ~(
            (abs(p[:, 0] - 255) < 40) & (abs(p[:, 1] - 252) < 40) & (abs(p[:, 2] - 25) < 40)
        )
        is_content = (
            (p[:, 0] > 180) & (p[:, 1] > 180) & (p[:, 2] > 180)
        ) | (
            (p[:, 2] > 60) & (p[:, 2] - p[:, 0] > 15)
        ) | (
            abs(p - 63).sum(axis=1) > 45
        )  # 白色 / 偏红系 / 非面板灰
        idx = np.where(is_content & not_border)[0]
        if len(idx) < 20:
            return None
        return int(idx.min()), int(idx.max())

    # 中心行/列探针（内容区内部）
    cy = (by0 + by1) // 2
    cx = (bx0 + bx1) // 2
    row = bgr_img[cy, bx0:bx1 + 1]
    col = bgr_img[by0:by1 + 1, cx]
    xs_span = content_span(row)
    ys_span = content_span(col)
    if xs_span is None or ys_span is None:
        return None
    return (bx0 + xs_span[0], by0 + ys_span[0],
            bx0 + xs_span[1], by0 + ys_span[1])


def sample_cell_from_nav(
    shot: np.ndarray, nav_rect: tuple[int, int, int, int], r: int, c: int,
    size: int = 24,
) -> tuple[int, int, int]:
    """从导航器缩略图采样格子颜色（避开画布光标遮挡）。

    缩略图边缘格子内容会被边框裁剪——采样点按格子所在边向内容中心偏移：
    左上角→偏右下，右上→偏左下，左边缘→偏右，右边缘→偏左，依此类推。
    """
    nl, nt, nr, nb = nav_rect
    cell_w = (nr - nl) / size
    cell_h = (nb - nt) / size
    cx = (c + 0.5) * cell_w
    cy = (r + 0.5) * cell_h
    off = 0.3  # 边缘格子偏移量（格宽的 30%）
    if r == 0:
        cy += cell_h * off
    elif r == size - 1:
        cy -= cell_h * off
    if c == 0:
        cx += cell_w * off
    elif c == size - 1:
        cx -= cell_w * off
    return _sample_color(shot, int(nl + cx), int(nt + cy), radius=1)


def _max_run_len(binary_1d) -> int:
    """一维二值数组的最长连续段长度。"""
    best = cur = 0
    for v in binary_1d:
        if v:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def _longest_run_span(flags) -> tuple[int, int] | None:
    """一维布尔数组最长连续 True 段的 (起始, 结束) 索引；无命中返回 None。"""
    best, start = None, None
    n = len(flags)
    for i in range(n):
        if flags[i]:
            if start is None:
                start = i
        elif start is not None:
            if best is None or i - 1 - start > best[1] - best[0]:
                best = (start, i - 1)
            start = None
    if start is not None and (best is None or n - 1 - start > best[1] - best[0]):
        best = (start, n - 1)
    return best


def find_canvas_by_border(bgr_img: np.ndarray, expected: int = 25) -> CanvasInfo | None:
    """用画布边框（#7d7d7d 贯穿线）定位画布，区域 / 24 等分得格子。

    画布边界线 = #7d7d7d（125 灰），位于画布边缘，内容绘制不影响；
    网格线颜色会随绘制内容变化，边框检测不依赖网格线。
    返回的 CanvasInfo 格子按边框区域等分（expected-1 = 24 格）。
    """
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(gray, 110, 140)
    h_img, w_img = gray.shape
    cells = expected - 1

    # 垂直边界线：贯穿高度 > 0.5*h 的 #7d7d7d 列
    v_cols = [x for x in range(w_img) if _max_run_len(mask[:, x] > 0) > 0.5 * h_img]
    if len(v_cols) < 4:
        return None
    # 聚类成左右簇
    clusters, cur = [], [v_cols[0]]
    for x in v_cols[1:]:
        if x - cur[-1] <= 6:
            cur.append(x)
        else:
            clusters.append(cur)
            cur = [x]
    clusters.append(cur)
    if len(clusters) < 2:
        return None
    left_cl, right_cl = clusters[0], clusters[-1]
    if right_cl[0] - left_cl[-1] < 800:
        return None
    left = left_cl[-1]  # 内侧
    right = right_cl[0]
    canvas_w = right - left

    # 水平边界线：画布区域内贯穿 > 0.5*canvas_w 的 #7d7d7d 行
    h_rows = []
    for y in range(h_img):
        seg = mask[y, max(0, left - 10):min(w_img, right + 10)] > 0
        if _max_run_len(seg) > 0.5 * canvas_w:
            h_rows.append(y)
    if len(h_rows) < 4:
        return None
    clusters, cur = [], [h_rows[0]]
    for y in h_rows[1:]:
        if y - cur[-1] <= 6:
            cur.append(y)
        else:
            clusters.append(cur)
            cur = [y]
    clusters.append(cur)
    if len(clusters) < 2:
        return None
    top = clusters[0][-1]
    bottom = clusters[-1][0]
    canvas_h = bottom - top

    # 顶/底线交叉验证：画布左边/右边框线（#7d7d7d）的起点/终点即画布真实
    # 上下边界。若检测到的顶/底线在边框线之外，说明误选了画布外的干扰贯穿线
    # （如上方标题/装饰线，灰度同为 125 灰）——会把画布定位整体偏移一行以上。
    ys_left = np.where(mask[:, left] > 0)[0]
    ys_right = np.where(mask[:, right] > 0)[0]
    if len(ys_left) and len(ys_right):
        true_top = min(int(ys_left[0]), int(ys_right[0]))
        true_bottom = max(int(ys_left[-1]), int(ys_right[-1]))
        if top < true_top - 5:
            top = true_top  # 顶线误选画布上方干扰线
        if bottom > true_bottom + 5:
            bottom = true_bottom  # 底线误选画布下方干扰线
        canvas_h = bottom - top

    # 边框区域等分 → 网格线序列（expected 条线）
    cell_w = canvas_w / cells
    cell_h = canvas_h / cells
    v_seq = [left + i * cell_w for i in range(expected)]
    h_seq = [top + i * cell_h for i in range(expected)]
    return CanvasInfo(
        left=int(round(left)), top=int(round(top)),
        right=int(round(right)), bottom=int(round(bottom)),
        rows=cells, cols=cells,
        h_lines=h_seq, v_lines=v_seq,
        cell_w=cell_w, cell_h=cell_h,
    )


def find_canvas(bgr_img: np.ndarray, expected: int = 25) -> CanvasInfo | None:
    """定位画布：优先边框等分（可靠），回退网格线检测。

    1. 边框定位：画布边框 #7d7d7d 贯穿线 → 区域 / 24 等分
    2. 回退：灰度 inRange 提取网格线 → 行/列投影 → 等距拟合
    """
    canvas = find_canvas_by_border(bgr_img, expected)
    if canvas is not None:
        return canvas

    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)

    h_img, w_img = gray.shape
    min_len_h = int(w_img * MIN_LINE_FRACTION)
    min_len_v = int(h_img * MIN_LINE_FRACTION)

    # 灰度阈值逐级放宽（窗口化后网格线被缩放模糊，颜色偏离 235）
    for lo, hi in ((GRID_GRAY_LO, GRID_GRAY_HI), (200, 250), (180, 250)):
        mask = cv2.inRange(gray, lo, hi)
        h_pos = _line_positions(mask, axis=0, min_len=min_len_h)
        v_pos = _line_positions(mask, axis=1, min_len=min_len_v)

        h_seq = _fit_grid(h_pos, expected)
        v_seq = _fit_grid(v_pos, expected)
        if h_seq is not None and v_seq is not None:
            # 边界修正：画布边界线（#7d7d7d 色）始终在内容之上可见——
            # 优先用 #7d7d7d 贯穿线定位四边；失败回退线类型推断
            h_seq, v_seq = _fix_boundary_7d(gray, h_seq, v_seq, expected)
            return CanvasInfo(
                left=int(v_seq[0]), top=int(h_seq[0]),
                right=int(v_seq[-1]), bottom=int(h_seq[-1]),
                rows=expected - 1, cols=expected - 1,
                h_lines=h_seq, v_lines=v_seq,
            )

    return None


def _fix_boundary_7d(gray: np.ndarray, h_seq: list, v_seq: list, expected: int):
    """用 #7d7d7d 边界线定位画布四边（边界线在内容之上，始终可见）。

    在网格序列两端 ±2 格范围内搜索贯穿的 #7d7d7d 线（掩码 110-140），
    用其最内侧位置作为画布边界；找不到的边保持原序列（由调用方回退）。
    """
    import cv2 as _cv2

    mask = _cv2.inRange(gray, 110, 140)
    gap_v = (v_seq[-1] - v_seq[0]) / (len(v_seq) - 1)
    gap_h = (h_seq[-1] - h_seq[0]) / (len(h_seq) - 1)
    top, bottom = int(h_seq[0]), int(h_seq[-1])
    left, right = int(v_seq[0]), int(v_seq[-1])
    h, w = gray.shape

    def find_col_cluster(x0: int, x1: int, y0: int, y1: int) -> list[int] | None:
        """在 x0..x1 找 #7d7d7d 密集列簇（贯穿画布高度的细线）。"""
        x0, x1 = max(0, x0), min(w, x1)
        if x1 <= x0:
            return None
        cols = [x for x in range(x0, x1) if mask[max(0, y0):min(h, y1), x].mean() > 0.3]
        if not cols:
            return None
        # 连续簇
        clusters, cur = [], [cols[0]]
        for x in cols[1:]:
            if x - cur[-1] <= 3:
                cur.append(x)
            else:
                clusters.append(cur)
                cur = [x]
        clusters.append(cur)
        return max(clusters, key=len) if clusters else None

    def find_row_cluster(y0: int, y1: int, x0: int, x1: int) -> list[int] | None:
        y0, y1 = max(0, y0), min(h, y1)
        if y1 <= y0:
            return None
        rows = [y for y in range(y0, y1) if mask[y, max(0, x0):min(w, x1)].mean() > 0.3]
        if not rows:
            return None
        clusters, cur = [], [rows[0]]
        for y in rows[1:]:
            if y - cur[-1] <= 3:
                cur.append(y)
            else:
                clusters.append(cur)
                cur = [y]
        clusters.append(cur)
        return max(clusters, key=len) if clusters else None

    # 左边界：v_seq[0]-2gap ~ v_seq[0]+gap 找簇，取最内侧（max）
    c = find_col_cluster(int(v_seq[0] - 2 * gap_v), int(v_seq[0] + gap_v), top, bottom)
    if c and abs(c[-1] - v_seq[0]) < gap_v * 1.5:
        v_seq = [float(c[-1])] + v_seq
    # 右边界：取最内侧（min）
    c = find_col_cluster(int(v_seq[-1] - gap_v), int(v_seq[-1] + 2 * gap_v), top, bottom)
    if c and abs(c[0] - v_seq[-1]) < gap_v * 1.5:
        v_seq = v_seq + [float(c[0])]
    # 上边界：取最内侧（max）
    c = find_row_cluster(int(h_seq[0] - 2 * gap_h), int(h_seq[0] + gap_h), left, right)
    if c and abs(c[-1] - h_seq[0]) < gap_h * 1.5:
        h_seq = [float(c[-1])] + h_seq
    # 下边界：取最内侧（min）
    c = find_row_cluster(int(h_seq[-1] - gap_h), int(h_seq[-1] + 2 * gap_h), left, right)
    if c and abs(c[0] - h_seq[-1]) < gap_h * 1.5:
        h_seq = h_seq + [float(c[0])]

    return h_seq[:expected], v_seq[:expected]


# ---------------------------------------------------------------- 调色板定位

def _fit_series(values: list[float], min_hits: int = 3, gap_hint: float | None = None) -> list[float] | None:
    """把一维位置拟合成等距序列（行数/列数未知），返回覆盖最多点的序列。

    用于调色板行方向：可见行数不固定，但间距固定。
    """
    values = sorted(set(values))
    if len(values) < min_hits:
        return None

    # 间距：相邻差众数；不足时回退 gap_hint
    gaps = np.diff(values)
    gaps = gaps[gaps < 150]
    if len(gaps) >= 2:
        gap = float(np.median(gaps))
    elif gap_hint:
        gap = gap_hint
    else:
        return None
    if gap < 15 or gap > 150:
        return None

    best = (0, None)
    # 锚点候选：每个值本身及其 ±gap 扩展
    anchors = []
    for v in values:
        anchors.extend([v, v - gap, v + gap])
    for a in anchors:
        # 生成完整等距序列（含缺块），统计命中数
        lo = a
        while lo - gap >= min(values) - gap:
            lo -= gap
        seq = []
        hits = 0
        v = lo
        while v <= max(values) + gap:
            if any(abs(v - x) <= FIT_TOL for x in values):
                hits += 1
            seq.append(v)
            v += gap
        if hits > best[0]:
            best = (hits, seq)

    hits, seq = best
    if hits < min_hits:
        return None
    # 修剪：只保留第一个命中值到最后一个命中值之间的行（两端推断行可能是噪声）
    hit_positions = [v for v in seq if any(abs(v - x) <= FIT_TOL for x in values)]
    if not hit_positions:
        return None
    return [v for v in seq if hit_positions[0] <= v <= hit_positions[-1]]


def find_palette_frame(
    bgr_img: np.ndarray,
    canvas: CanvasInfo | None = None,
) -> tuple[int, int, int, int] | None:
    """定位调色盘面板边框，返回屏幕坐标区域 (left, top, right, bottom)。

    面板顶边色 #2c2c2c (44)、底边色 #2a2a2a (42)（BGR 同值灰）。
    滚动只裁切色块内容行，边框始终完整可见——用边框锚定面板区域（固定），
    之后在区域内查找色块；滚动后顶/底行色块被裁剪导致轮廓法失败时，
    面板区域仍可定位，且作为滚动锚点（滚动只变内容、不变面板位置）。
    """
    offset_x = 0
    search = bgr_img
    if canvas:
        x0 = min(canvas.right + 20, bgr_img.shape[1] - 1)
        offset_x = x0
        search = bgr_img[:, x0:]

    gray = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    mask = cv2.inRange(gray, 36, 50)  # 顶边 44 / 底边 42 附近
    # 预筛：面板至少 ~2 个色块宽（~230px），贯穿横线才可能是边框
    min_run = 200

    # 找贯穿面板宽度的水平条带行（顶/底边框是横贯线）
    rows = []
    for y in range(h):
        if _max_run_len(mask[y] > 0) >= min_run:
            rows.append(y)
    if len(rows) < 2:
        return None
    # 相邻行聚类成条带
    bands, cur = [], [rows[0]]
    for y in rows[1:]:
        if y - cur[-1] <= 3:
            cur.append(y)
        else:
            bands.append(cur)
            cur = [y]
    bands.append(cur)
    if len(bands) < 2:
        return None
    # 顶边 = 最上条带，底边 = 最下条带（面板上下边框）；内侧即面板边界
    top = bands[0][-1]
    bottom = bands[-1][0]
    if bottom - top < 300:
        return None
    # 左右边界：顶边条带内 mask 命中的最长连续段（边框贯穿面板宽度）
    span = None
    for y in bands[0]:
        s = _longest_run_span(mask[y] > 0)
        if s is not None and (span is None or s[1] - s[0] > span[1] - span[0]):
            span = s
    if span is None:
        return None
    return (span[0] + offset_x, top, span[1] + offset_x, bottom)


def _match_palette_color(bgr: tuple[int, int, int], known_rgb, color_tol: int) -> bool:
    """采样 BGR 色是否与已知调色板任一色 ±tol 匹配。"""
    rgb = (int(bgr[2]), int(bgr[1]), int(bgr[0]))
    return any(all(abs(rgb[k] - c[k]) <= color_tol for k in range(3)) for c in known_rgb)


def _scan_line(search, x0: int, x1: int, y: int, known_rgb, color_tol: int) -> list[tuple[int, int]]:
    """水平扫描一行，返回命中色块段列表 (start, end)（段宽 ≥ 30px）。

    真色块行：4 列色块 → ≥2 段；灰 UI 行/噪声行命中段少 → 调用方过滤。
    """
    segs, start = [], None
    for x in range(x0 + 2, x1 - 2, 3):
        hit = _match_palette_color(_sample_color(search, x, y, radius=2), known_rgb, color_tol)
        if hit and start is None:
            start = x
        elif not hit and start is not None:
            if x - start >= 30:
                segs.append((start, x - 1))
            start = None
    if start is not None and x1 - 2 - start >= 30:
        segs.append((start, x1 - 2))
    return segs


def _scan_palette_cells(search, fx0: int, fy0: int, fx1: int, fy1: int,
                        known_rgb, color_tol: int):
    """面板区域内颜色扫描：找色块行/列（替代 Canny 轮廓，对滚动裁剪的半截色块鲁棒）。

    返回 (row_ys, col_xs, sw_w, sw_h) 或 None。
    原理：色块是面板内唯一的纯色块（颜色 ∈ 调色板）——垂直采样线判行、
    水平扫描判列。半截色块只要露出几像素就被采样到，不会被边框合并轮廓吞掉。

    行过滤：垂直采样候选行须再通过水平扫描（≥2 个色块段）——面板顶部
    灰色 UI（滚动条轨道/标题）会垂直命中深色系，但水平方向没有 4 列色块。
    """
    if fy1 - fy0 < 40 or fx1 - fx0 < 200:
        return None

    # 1. 垂直采样线（面板宽度内多相位），逐 y 判"该点色 ∈ 调色板"
    lines = [int(fx0 + (fx1 - fx0) * t) for t in (0.15, 0.3, 0.45, 0.6, 0.75, 0.85)]
    row_hits = []
    for x in lines:
        for y in range(fy0 + 3, fy1 - 3, 2):
            if _match_palette_color(_sample_color(search, x, y, radius=2), known_rgb, color_tol):
                row_hits.append(y)
    if len(row_hits) < 10:
        return None

    # 2. 行聚类（连续命中段 → 色块行；半截行高可小到几像素）
    # 阈值必须 < 行间空白：色块高 ~100、行距 ~110 → 行间空白 ~10px，
    # 用 40 会把整面板所有行合并成一个 band（实测 sw_h=991 整面板高）。
    ys = sorted(set(row_hits))
    bands, cur = [], [ys[0]]
    for y in ys[1:]:
        if y - cur[-1] <= 8:
            cur.append(y)
        else:
            bands.append(cur)
            cur = [y]
    bands.append(cur)

    # 3. 每候选行中心水平扫描 → 色块段；先收集，后统一列对齐过滤
    row_data = []  # (cy, 高度, 段列表)
    for b in bands:
        if len(b) < 4:
            continue
        cy = sum(b) // len(b)
        segs = _scan_line(search, fx0, fx1, cy, known_rgb, color_tol)
        if len(segs) < 2:
            continue  # 非色块行（灰装饰/噪声）
        row_data.append((cy, b[-1] - b[0] + 1, segs))
    if not row_data:
        return None

    # 4. 标准列 = 被多数行共享的段中心位置。
    #    真色块列每行都出现（~6 次）；伪行（面板顶部深灰元素带）的错位段
    #    只被它自己命中（1 次）→ 不构成标准列。聚类阈值 30 会把偏 25-30px
    #    的伪段并入真列簇，故用"出现次数 ≥ 半数行"而不是聚类均值判标准列。
    from collections import Counter

    col_count = Counter()
    for _, _, segs in row_data:
        seen = set()
        for s, e in segs:
            cx = (s + e) // 2
            # 归并到最近已计数列（±20）
            key = None
            for c in list(col_count):
                if abs(cx - c) <= 20:
                    key = c
                    break
            if key is None:
                key = cx
            if key not in seen:
                col_count[key] += 1
                seen.add(key)
    min_share = max(2, len(row_data) // 2)  # 至少半数行共享该列
    std_cols = [c for c, n in col_count.items() if n >= min_share]
    if not std_cols:
        return None

    # 5. 行过滤：段中心须命中标准列（±COL_ALIGN）——伪行全部段错位即被排除；
    #    半截色块行（滚动裁剪）段位置仍在规则列上，不受影响。
    COL_ALIGN = 25
    rows_out, col_positions, widths, heights = [], [], [], []
    for cy, h, segs in row_data:
        hits = sum(1 for s, e in segs
                   if any(abs((s + e) // 2 - c) <= COL_ALIGN for c in std_cols))
        if hits < 2:
            continue  # 伪行：段中心与标准列不对齐
        rows_out.append(cy)
        heights.append(h)
        for s, e in segs:
            col_positions.append((s + e) // 2)
            widths.append(e - s + 1)
    if not rows_out:
        return None
    sw_h = int(np.median(heights))

    # 6. 列去重（多行相同列位置聚类合并）
    all_cols = sorted(col_positions)
    if len(all_cols) < 2:
        return None
    clusters, cur_c = [], [all_cols[0]]
    for c in all_cols[1:]:
        if c - cur_c[-1] <= 30:
            cur_c.append(c)
        else:
            clusters.append(sum(cur_c) // len(cur_c))
            cur_c = [c]
    clusters.append(sum(cur_c) // len(cur_c))

    sw_w = int(np.median(widths)) if widths else 100
    return rows_out, clusters, sw_w, max(1, sw_h)


def find_palette(
    bgr_img: np.ndarray,
    canvas: CanvasInfo | None = None,
    expected_cols: int = 4,
    known_rgb: list[tuple[int, int, int]] | None = None,
    color_tol: int = 24,
    spacing: float | None = None,
    frame: tuple[int, int, int, int] | None = None,
) -> PaletteInfo | None:
    """在截图中定位调色板色块网格。

    策略（轮廓法对低对比度色块不可靠 → 网格拟合）：
    1. 在画布右侧区域找候选纯色方块（颜色须在已知调色板内）
    2. 用间距众数（默认 126px）把候选中心拟合为等距网格（允许缺块）
    3. 对网格交点逐格采样颜色

    frame: 面板区域（屏幕坐标，find_palette_frame 的边框定位结果）。
        传入后搜索限定在区域内并放宽色块尺寸下限——滚动裁剪的顶/底
        半截色块也能进入候选（区域限定排除了 UI 噪声，尺寸可放宽）。
    """
    offset_x = 0
    search = bgr_img
    if canvas:
        x0 = min(canvas.right + 20, bgr_img.shape[1] - 1)
        offset_x = x0
        search = bgr_img[:, x0:]

    # 面板区域（屏幕坐标）→ 搜索区坐标
    fx0 = fx1 = fy0 = fy1 = None
    if frame:
        fx0 = max(0, frame[0] - offset_x)
        fx1 = min(search.shape[1], frame[2] - offset_x)
        fy0 = max(0, frame[1])
        fy1 = min(search.shape[0], frame[3])
        if fx1 <= fx0 or fy1 <= fy0:
            frame = None

    if frame is None:
        # ---- 轮廓法（无面板区域：初次定位 / 手动模式） ----
        gray = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 160)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        centers, sizes = [], []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h
            if not (5000 <= area <= 22000):
                continue
            if not (85 <= w <= 140 and 85 <= h <= 140):
                continue
            if not (0.7 <= w / h <= 1.3):
                continue
            # 纯色校验：色块内部颜色应均匀
            patch = search[y:y + h, x:x + w]
            if float(patch.std()) > 28:
                continue
            # 颜色匹配：中心色必须在已知调色板 ±tol 内（排除滚动条/按钮等 UI）
            if known_rgb:
                center = _sample_color(search, x + w // 2, y + h // 2)
                bgr = (center[2], center[1], center[0])
                if not any(all(abs(bgr[k] - rgb[k]) <= color_tol for k in range(3)) for rgb in known_rgb):
                    continue
            centers.append((x + w // 2, y + h // 2))
            sizes.append((w, h))

        if len(centers) < 3:
            return None  # 滚动后可见色块可能很少（滚到底只剩 1-2 行），3 个即够拟合网格

        # 确定间距：候选相邻差众数（多个方向都适用）
        if spacing is None:
            xs = sorted(c[0] for c in centers)
            ys = sorted(c[1] for c in centers)
            diffs = np.diff(xs).tolist() + np.diff(ys).tolist()
            diffs = [d for d in diffs if 80 <= d <= 150]
            spacing = float(np.median(diffs)) if len(diffs) >= 2 else 126.0

        # 列拟合：期望 expected_cols 列（枚举锚点取命中最多者）
        xs = [c[0] for c in centers]
        best_cols = None
        for anchor_x in [x for c in centers for x in (c[0], c[0] - spacing, c[0] + spacing)]:
            cols = [anchor_x + k * spacing for k in range(expected_cols)]
            hits = sum(1 for cx in cols if any(abs(cx - x) <= FIT_TOL for x in xs))
            if best_cols is None or hits > best_cols[0]:
                best_cols = (hits, cols)
        hits_c, col_seq = best_cols
        if hits_c < 2:  # 至少 2 列命中（滚动后可见列可能不全）
            return None

        # 行拟合：等距序列（行数不定）；min_hits=1 支持滚到底只剩单行可见
        ys = [c[1] for c in centers]
        row_seq = _fit_series(ys, min_hits=1, gap_hint=spacing)
        if row_seq is None:
            return None

        sw_w = int(np.median([s[0] for s in sizes])) if sizes else 109
        sw_h = int(np.median([s[1] for s in sizes])) if sizes else 109
    else:
        # ---- 面板区域内颜色扫描（滚动后顶/底半截色块：轮廓法会被边框合并吞掉） ----
        # 扫描法无轮廓约束，匹配容差必须严（18）——面板灰 #3f3f3f / 背景灰可能与
        # 深色系调色板色（如 #2a2446）相距 ~23，用轮廓法的 24 会把背景误判为色块。
        scan = _scan_palette_cells(search, fx0, fy0, fx1, fy1, known_rgb, 18)
        if scan is None:
            return None
        row_ys, col_xs, sw_w, sw_h = scan
        if len(row_ys) == 0:
            return None
        # 每行独立水平扫描 → 该行实际色块段中心作网格交点 x。
        # 半截/缺列行全局列位置可能偏出（实测行0段 x 不规则），用段中心才落得到色块上。
        row_cx = []
        for ry in row_ys:
            segs = _scan_line(search, fx0, fx1, ry, known_rgb, 18)
            row_cx.append([(s + e) // 2 for s, e in segs])
        if all(len(cx) < 2 for cx in row_cx):
            return None

    # 构建网格：frame 分支用每行自己的色块段中心（半截行交点才落在色块上）；
    # 无 frame 用拟合列序列。逐格采样颜色。
    grid, colors = [], []
    if frame is not None:
        for ri, ry in enumerate(row_ys):
            row_cells, row_colors = [], []
            for cx in row_cx[ri]:
                px, py = int(cx), int(ry)
                row_cells.append((px, py))
                # radius=3 均值抗半截行边缘过渡（radius=1 会采到色块边缘灰）
                row_colors.append(_sample_color(search, px, py, radius=3))
            grid.append(row_cells)
            colors.append(row_colors)
    else:
        for ry in row_seq:
            row_cells, row_colors = [], []
            for cx in col_seq:
                px, py = int(cx), int(ry)
                row_cells.append((px, py))
                row_colors.append(_sample_color(search, px, py))
            grid.append(row_cells)
            colors.append(row_colors)

    grid = [[(x + offset_x, y) for (x, y) in row] for row in grid]
    return PaletteInfo(grid=grid, colors=colors, swatch_w=sw_w, swatch_h=sw_h)
