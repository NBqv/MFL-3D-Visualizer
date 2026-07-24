"""
MFL 3D 可视化工具 — 缺陷逆问题求解器

纯数据驱动：从 Bz(x,y) 磁场信号自动检测异常区域，
反演缺陷的几何参数（位置、深度、宽度、长度、形状）。

不依赖论文中的已知缺陷信息。
"""

import sys
import io
# 强制 UTF-8 输出，解决 Windows 控制台编码问题
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
from scipy import signal as scipy_signal
from scipy.ndimage import label, center_of_mass
from dataclasses import dataclass, field, asdict
from pathlib import Path
import json

from mfl_3d.config import PLATE_LENGTH, PLATE_WIDTH, PLATE_THICKNESS


# ============================================================
# 缺陷数据类
# ============================================================

@dataclass
class Defect:
    """单个缺陷的几何参数"""
    id: int
    x_center: float = 0.0          # X 坐标 (mm)
    y_center: float = 0.0          # Y 坐标 (mm)
    depth_est: float = 0.0         # 估算深度 (mm, 从背面算起)
    width_x: float = 0.0           # X 方向尺寸 (mm)
    width_y: float = 0.0           # Y 方向尺寸 (mm)
    bpp: float = 0.0               # 峰峰值 (V)
    peak_distance: float = 0.0     # 正负峰间距 (mm)
    shape: str = "unknown"         # "hole" / "slot" / "pit"
    aspect_ratio: float = 1.0      # width_x / width_y
    confidence: float = 0.0        # 检测置信度 (0~1)
    channel_pps: list = field(default_factory=list)  # 各通道峰峰值

    def to_dict(self):
        return asdict(self)


@dataclass
class InversionResult:
    """一次反演的全部结果"""
    defects: list = field(default_factory=list)
    n_defects: int = 0
    noise_sigma: float = 0.0       # 背景噪声标准差
    detection_threshold: float = 0.0
    x: np.ndarray = None           # 参考 X 坐标
    y: np.ndarray = None           # 参考 Y 坐标 (插值后)
    bz_grid: np.ndarray = None     # 参考 Bz 网格 (插值后)

    def to_json(self, filepath):
        """导出缺陷参数为 JSON（供 Blender 使用）"""
        out = {
            'n_defects': self.n_defects,
            'noise_sigma': float(self.noise_sigma),
            'threshold': float(self.detection_threshold),
            'defects': [d.to_dict() for d in self.defects],
        }
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=2, ensure_ascii=False, default=float)
        print(f"  [OK] 缺陷参数已导出: {filepath}")
        return filepath


# ============================================================
# 核心算法：异常检测
# ============================================================

def estimate_noise(bz_grid, n_segments=20):
    """
    从信号分段中估算背景噪声 σ。

    思路: 将信号分成多段，取 std 最小的段作为"安静"区域，
    该段的 std 即为噪声估计。这样能避开缺陷区域的干扰。

    返回:
        sigma: 噪声标准差 (V)
    """
    data = np.asarray(bz_grid)
    if data.ndim == 2:
        # 取中心通道
        data = data[:, data.shape[1] // 2]

    N = len(data)
    seg_len = N // n_segments
    seg_stds = []
    for i in range(n_segments):
        seg = data[i * seg_len : (i + 1) * seg_len]
        seg_stds.append(np.std(seg))

    seg_stds = np.array(seg_stds)
    # 取标准差最小的 1/3 段的中位数作为噪声估计
    n_quiet = max(3, n_segments // 3)
    quiet_stds = np.sort(seg_stds)[:n_quiet]
    return float(np.median(quiet_stds))


def find_defects_2d(x, y, bz_grid, sigma, n_sigma=3.0, min_channels=3, min_width_mm=10):
    """
    在 2D Bz(x,y) 网格上进行缺陷检测。

    核心思路：
      - 真正的缺陷会在多个相邻通道同时产生异常信号
      - 噪声/干扰通常只在单个通道出现
      - 利用这种"跨通道一致性"来区分缺陷和噪声

    算法：
      1. 对每个通道，标记 |Bz| > n_sigma * sigma 的点
      2. 把标记看作 (x_index, channel) 空间中的二值图
      3. 查找连通分量——同时跨越多个通道、足够宽的 x 范围
      4. 每个连通分量 = 一个候选缺陷

    返回:
        defects: list of (x_start_idx, x_end_idx, y_start_idx, y_end_idx, peak_bpp)
    """
    from scipy.ndimage import label as connected_label

    dx = x[1] - x[0]
    min_width_samples = max(3, int(min_width_mm / dx))
    threshold = n_sigma * sigma

    n_x, n_ch = bz_grid.shape

    # 步骤1: 二值掩码
    abs_bz = np.abs(bz_grid)
    # 先平滑每个通道（小窗口），避免零交叉断开
    from scipy.ndimage import uniform_filter1d
    smooth_win = max(51, min_width_samples // 2)
    if smooth_win % 2 == 0:
        smooth_win += 1
    abs_smooth = np.zeros_like(abs_bz)
    for ch in range(n_ch):
        abs_smooth[:, ch] = uniform_filter1d(abs_bz[:, ch], size=smooth_win)

    mask = abs_smooth > threshold

    # 步骤2: 找连通分量（8邻域，即 x 和 channel 方向都连通）
    structure = np.ones((3, 3), dtype=bool)
    labeled, n_labels = connected_label(mask, structure=structure)

    # 步骤3: 筛选
    defects = []
    for lbl in range(1, n_labels + 1):
        rows, cols = np.where(labeled == lbl)
        if len(rows) < min_channels * min_width_samples:
            continue  # 太小

        x_start, x_end = rows.min(), rows.max()
        ch_start, ch_end = cols.min(), cols.max()
        n_channels_covered = ch_end - ch_start + 1

        if n_channels_covered < min_channels:
            continue  # 跨通道不足

        x_width = x_end - x_start
        if x_width < min_width_samples:
            continue  # X 方向太窄

        # 峰值: 原始 Bz 在这个区域内的峰峰值
        region_bz = bz_grid[x_start:x_end+1, ch_start:ch_end+1]
        bpp = float(region_bz.max() - region_bz.min())

        defects.append((x_start, x_end, ch_start, ch_end, bpp))

    # 按 x 排序
    defects.sort(key=lambda d: d[0])
    return defects


def merge_nearby_regions(regions, x, max_gap_mm=80):
    """合并间距小于 max_gap_mm 的相邻区域（正负峰对合并为一个缺陷）。"""
    if not regions:
        return []
    regions = sorted(regions, key=lambda r: r[0])
    merged = []
    current = list(regions[0])
    for r in regions[1:]:
        gap = x[r[0]] - x[current[1]]
        if gap < max_gap_mm:
            # 合并
            current[1] = r[1]
            current[2] = max(current[2], r[2])
        else:
            merged.append(tuple(current))
            current = list(r)
    merged.append(tuple(current))
    return merged


# ============================================================
# 核心算法：特征提取
# ============================================================

def extract_defect_profile(x, bz_ac, region):
    """
    从异常区域提取 Bz 双极性特征。

    返回:
        pos_peak, neg_peak, pp, pos_idx, neg_idx
    """
    s, e, _ = region
    # 稍微扩展窗口，确保捕获完整的双极信号
    margin = max(50, (e - s) // 4)
    s2 = max(0, s - margin)
    e2 = min(len(x), e + margin)
    seg = bz_ac[s2:e2]

    pos_idx = np.argmax(seg)
    neg_idx = np.argmin(seg)
    pos_peak = seg[pos_idx]
    neg_peak = seg[neg_idx]
    pp = pos_peak - neg_peak
    peak_dist = abs(x[s2 + pos_idx] - x[s2 + neg_idx])

    return {
        'pos_peak': pos_peak,
        'neg_peak': neg_peak,
        'pp': pp,
        'pos_x': x[s2 + pos_idx],
        'neg_x': x[s2 + neg_idx],
        'peak_distance_mm': peak_dist,
        'slice_start': s2,
        'slice_end': e2,
    }


def estimate_width_from_profile(x, bz_ac, region):
    """
    从 Bz 剖面的半高宽估算缺陷 X 方向尺寸。
    """
    s, e, _ = region
    margin = max(50, (e - s) // 4)
    s2 = max(0, s - margin)
    e2 = min(len(x), e + margin)
    seg = np.abs(bz_ac[s2:e2])

    half_max = seg.max() / 2.0
    above = seg > half_max
    if above.sum() > 1:
        indices = np.where(above)[0]
        width = x[s2 + indices[-1]] - x[s2 + indices[0]]
    else:
        width = (x[e] - x[s]) * 0.6  # 粗略估计
    return max(width, 2.0)


def classify_shape(width_x, width_y, peak_dist):
    """
    基于几何比例分类缺陷形状。

    - 细长 (aspect > 3):   "slot"  窄槽/裂纹
    - 近似圆形 (aspect~1): "hole"  圆孔
    - 中等:                "pit"   方形/矩形坑
    """
    ar = width_x / max(width_y, 0.5)
    if ar > 3.0 or (width_y < 5 and peak_dist > 20):
        return "slot", ar
    elif ar < 1.5 and width_y > 3:
        return "hole", ar
    else:
        return "pit", ar


def estimate_depth_from_bpp(bpp, plate_thickness=None):
    """
    从峰峰值估算缺陷深度。

    物理关系: Bpp ∝ depth^α, α≈1~2。
    此处使用线性近似: depth = (bpp / bpp_ref) * max_depth.

    在没有已知校准缺陷的情况下，用 plate_thickness 作为深度上限，
    用信号中的最大 bpp 作为参考。

    注意: 这是相对估算，需要用户后续用已知缺陷校准。
    """
    return bpp  # 先返回原始 bpp，调用方做归一化


# ============================================================
# 主反演器
# ============================================================

class DefectInverter:
    """
    缺陷逆问题求解器。

    从处理后的 Bz(x,y) 数据自动检测缺陷并反演几何参数。

    用法:
        inverter = DefectInverter()
        result = inverter.invert(processor)
        result.to_json('output/defects.json')
        print(inverter.report())
    """

    def __init__(self, n_sigma=2.0, min_channels=3, min_width_mm=10,
                 min_bpp_ratio=0.15, merge_gap_mm=60):
        """
        参数:
            n_sigma: 异常检测阈值 (×噪声σ)，默认 2.0
            min_channels: 最少跨通道数，默认 3
            min_width_mm: 最小缺陷宽度 (mm)，默认 10
            min_bpp_ratio: 最小 Bpp 比例（相对最强峰的比值），用于过滤噪声
            merge_gap_mm: 合并相邻候选的间距 (mm)
        """
        self.n_sigma = n_sigma
        self.min_channels = min_channels
        self.min_width_mm = min_width_mm
        self.min_bpp_ratio = min_bpp_ratio
        self.merge_gap_mm = merge_gap_mm
        self.result = None

    def invert(self, processor_or_grid, x=None, y=None):
        """
        执行反演。

        参数:
            processor_or_grid: MFLProcessor 实例 或 (N, C) Bz 数组
            x, y: (仅当传入原始数组时需要)

        返回:
            InversionResult
        """
        # 解析输入
        from mfl_3d.signal_processor import MFLProcessor

        if isinstance(processor_or_grid, MFLProcessor):
            proc = processor_or_grid
            x = proc.x
            y = proc.y
            bz = proc.bz_corrected
            raw_bz = proc.bz_raw
        else:
            bz = np.asarray(processor_or_grid)
            if x is None:
                x = np.arange(bz.shape[0])
            if y is None:
                y = np.arange(bz.shape[1])

        n_channels = bz.shape[1]

        # 1. 估算噪声
        sigma = estimate_noise(bz)
        threshold = self.n_sigma * sigma
        print(f"\n{'='*50}")
        print("缺陷反演")
        print(f"{'='*50}")
        print(f"  噪声 σ = {sigma:.5f} V")
        print(f"  检测阈值 = {threshold:.5f} V ({self.n_sigma}σ)")

        # 2. 2D 缺陷检测
        raw_defects = find_defects_2d(
            x, y, bz, sigma,
            n_sigma=self.n_sigma,
            min_channels=self.min_channels,
            min_width_mm=self.min_width_mm,
        )
        print(f"  2D聚类候选缺陷: {len(raw_defects)}")

        # 3. 过滤：只保留 Bpp > max_bpp * min_bpp_ratio 的
        if raw_defects:
            max_bpp_raw = max(d[4] for d in raw_defects)
            bpp_cutoff = max_bpp_raw * self.min_bpp_ratio
            candidates = [d for d in raw_defects if d[4] >= bpp_cutoff]
            # 按 x 排序
            candidates.sort(key=lambda d: d[0])
            print(f"  过滤后 (Bpp>={bpp_cutoff:.4f}V): {len(candidates)}")
        else:
            candidates = []

        # 4. 对每个候选缺陷提取特征
        defects = []
        for i, (xs, xe, cs, ce, bpp) in enumerate(candidates):
            # X 中心 & 宽度
            x_center_val = float((x[xs] + x[xe]) / 2)
            width_x_val = float(x[xe] - x[xs])

            # Y 中心 & 宽度 (基于有信号的通道)
            n_ch_detected = ce - cs + 1
            y_spacing = y[1] - y[0] if len(y) > 1 else 2.5
            width_y_val = n_ch_detected * y_spacing

            # Y 中心 (强度加权)
            y_weighted = 0.0
            y_weight_sum = 0.0
            for ch in range(cs, ce + 1):
                ch_bz = bz[xs:xe+1, ch]
                ch_pp = float(ch_bz.max() - ch_bz.min())
                y_weighted += y[ch] * ch_pp
                y_weight_sum += ch_pp
            y_center_val = y_weighted / y_weight_sum if y_weight_sum > 0 else float(y[(cs+ce)//2])

            # 中心通道 Bz 剖面 → 峰间距
            mid_ch = (cs + ce) // 2
            seg_bz = bz[xs:xe+1, mid_ch]
            # 找正峰和负峰
            pos_idx = np.argmax(seg_bz)
            neg_idx = np.argmin(seg_bz)
            peak_dist = abs(x[xs + pos_idx] - x[xs + neg_idx])

            # 各通道 Bpp
            ch_pps = []
            for ch in range(n_channels):
                ch_seg = bz[xs:xe+1, ch]
                ch_pps.append(float(ch_seg.max() - ch_seg.min()))

            # 形状分类
            shape, ar = classify_shape(width_x_val, width_y_val, peak_dist)

            # 置信度
            confidence = min(1.0, n_ch_detected / 5.0)

            defect = Defect(
                id=i + 1,
                x_center=x_center_val,
                y_center=y_center_val,
                depth_est=0.0,
                width_x=width_x_val,
                width_y=width_y_val,
                bpp=bpp,
                peak_distance=peak_dist,
                shape=shape,
                aspect_ratio=ar,
                confidence=confidence,
                channel_pps=ch_pps,
            )
            defects.append(defect)

        # 5. 深度校准（归一化到板厚）
        if defects:
            max_bpp = max(d.bpp for d in defects)
            if max_bpp > 0:
                for d in defects:
                    # 最强者对应板厚的 80%（保守估计）
                    d.depth_est = round(d.bpp / max_bpp * PLATE_THICKNESS * 0.8, 2)

        # 6. 构建结果
        self.result = InversionResult(
            defects=defects,
            n_defects=len(defects),
            noise_sigma=sigma,
            detection_threshold=threshold,
            x=x, y=y, bz_grid=bz,
        )

        print(f"  [OK] 反演完成: {len(defects)} 个缺陷")
        for d in defects:
            print(f"     #{d.id}: x={d.x_center:.0f}mm y={d.y_center:.1f}mm "
                  f"深~{d.depth_est:.1f}mm 宽x={d.width_x:.1f}mm "
                  f"宽y={d.width_y:.1f}mm 形={d.shape} "
                  f"Bpp={d.bpp:.4f}V 可信={d.confidence:.2f}")

        return self.result

    def report(self):
        """生成可读报告。"""
        if self.result is None:
            return "未执行反演"
        r = self.result
        lines = [
            f"\n{'='*60}",
            "缺陷反演报告",
            f"{'='*60}",
            f"  背景噪声 σ:       {r.noise_sigma:.5f} V",
            f"  检测阈值 ({self.n_sigma}σ): {r.detection_threshold:.5f} V",
            f"  检测到缺陷数:      {r.n_defects}",
            f"{'='*60}",
        ]
        if r.defects:
            lines.append(f"{'ID':>3} {'X(mm)':>8} {'Y(mm)':>7} {'深(mm)':>8} "
                         f"{'宽X':>7} {'宽Y':>7} {'Bpp(V)':>9} {'形状':>6} "
                         f"{'可信':>5}")
            lines.append("-" * 60)
            for d in r.defects:
                lines.append(
                    f"{d.id:>3} {d.x_center:>8.0f} {d.y_center:>7.1f} "
                    f"{d.depth_est:>8.2f} {d.width_x:>7.1f} {d.width_y:>7.1f} "
                    f"{d.bpp:>9.5f} {d.shape:>6} {d.confidence:>5.2f}"
                )
        lines.append(f"{'='*60}\n")
        return "\n".join(lines)


def _extract_region_bpp(x, bz_channel, region):
    """提取区域内某通道的 Bpp。"""
    s, e, _ = region
    margin = max(50, (e - s) // 4)
    s2 = max(0, s - margin)
    e2 = min(len(x), e + margin)
    seg = bz_channel[s2:e2]
    return seg.max(), seg.min(), seg.max() - seg.min()


# ============================================================
# 自测
# ============================================================
if __name__ == "__main__":
    from mfl_3d.data_loader import MFLDataLoader
    from mfl_3d.signal_processor import MFLProcessor

    print("=" * 50)
    print("缺陷反演自测")
    print("=" * 50)

    loader = MFLDataLoader()
    loader.load_file(1)
    proc = MFLProcessor(loader)
    proc.process(method='sg')

    inverter = DefectInverter()  # 使用默认参数
    inverter.invert(proc)
    print(inverter.report())
