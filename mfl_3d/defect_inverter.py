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
    fit_x1: float = None           # 磁偶极子拟合：左边缘 (mm)
    fit_x2: float = None           # 磁偶极子拟合：右边缘 (mm)
    fit_h_eff: float = None        # 磁偶极子拟合：有效深度 (mm)
    fit_A: float = None            # 磁偶极子拟合：振幅 (V·mm)
    fit_r2: float = None           # 磁偶极子拟合：R²

    def to_dict(self):
        d = asdict(self)
        # 清理 None 值
        return {k: v for k, v in d.items()
                if v is not None and not k.startswith('_')}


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


def find_defects_multichannel(x, y, bz_grid, sigma, n_sigma=2.0,
                              min_channels=3, min_width_mm=5,
                              smooth_window_mm=10):
    """
    多通道融合缺陷检测 — 把 10 通道 |Bz| 沿 Y 方向求和，
    然后找叠加后的峰值。对弱信号比 2D 连通域法更敏感。

    原理：真缺陷在多个相邻通道同时有信号 →
         叠加后增强。噪声只在单个通道 →
         叠加后不变。信噪比提升约 √N 倍。

    参数:
        x, y, bz_grid: 和 find_defects_2d 相同
        sigma:          噪声标准差
        n_sigma:        阈值倍数
        min_channels:   最少跨通道数
        min_width_mm:   最小 X 宽度 (mm)
        smooth_window_mm: 平滑窗口 (mm)

    返回:
        defects: list of (x_start_idx, x_end_idx, ch_start, ch_end, bpp)
    """
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import find_peaks

    dx = x[1] - x[0]
    abs_bz = np.abs(np.asarray(bz_grid, dtype=np.float64))
    n_x, n_ch = abs_bz.shape

    # 1. 每条通道独立平滑（小窗口去毛刺）
    smooth_samples = max(3, int(smooth_window_mm / dx))
    if smooth_samples % 2 == 0:
        smooth_samples += 1
    abs_smooth = np.zeros_like(abs_bz)
    for ch in range(n_ch):
        abs_smooth[:, ch] = uniform_filter1d(abs_bz[:, ch], size=smooth_samples)

    # 2. 沿 Y（通道）求和 → "总磁异常"曲线
    activity = abs_smooth.sum(axis=1)

    # 3. 平滑活动曲线
    window_big = max(51, int(5.0 / dx))  # ~5mm
    if window_big % 2 == 0:
        window_big += 1
    activity_smooth = uniform_filter1d(activity, size=window_big)

    # 4. 阈值
    # 噪声在 sum 后的标准差 ≈ sigma × √n_ch
    noise_sum = sigma * np.sqrt(n_ch)
    threshold = n_sigma * noise_sum

    # 5. 找峰值 — 间距至少 30mm，峰必须比周围显著突出
    min_dist_samples = max(50, int(30.0 / dx))  # 最少 30mm 间距
    peaks, props = find_peaks(activity_smooth, height=threshold,
                               distance=min_dist_samples,
                               prominence=threshold * 0.5)

    if len(peaks) == 0:
        return []

    # 6. 对每个峰，确定 X 范围和跨通道范围
    defects = []
    for pk in peaks:
        pk_height = props['peak_heights'][list(peaks).index(pk)]

        # 找峰的半高宽作为 X 范围
        half_h = pk_height * 0.5
        # 向左找
        x_start = pk
        while x_start > 0 and activity_smooth[x_start] > half_h:
            x_start -= 1
        # 向右找
        x_end = pk
        while x_end < n_x - 1 and activity_smooth[x_end] > half_h:
            x_end += 1

        x_width = x_end - x_start
        if x_width < min_width_mm / dx:
            continue

        # 找这个 X 范围内哪些通道有信号
        region_abs = abs_smooth[x_start:x_end+1, :]
        ch_means = region_abs.mean(axis=0)
        # 有信号的通道：均值 > half threshold/n_ch
        ch_active = ch_means > (threshold / n_ch * 0.3)
        active_indices = np.where(ch_active)[0]

        if len(active_indices) < min_channels:
            continue

        ch_start = active_indices[0]
        ch_end = active_indices[-1]

        # Bpp: 取原始 Bz 在这个区域的最大峰峰值
        region_bz_orig = bz_grid[x_start:x_end+1, ch_start:ch_end+1]
        bpp = float(region_bz_orig.max() - region_bz_orig.min())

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


def dipole_bz_model(x, A, x1, x2, h):
    """
    磁偶极子线模型 — 矩形槽的 Bz 法向分量。

    两个边缘各等效为一条磁偶极子线，极性相反。
    Bz(x) = A × [(x-x1)/((x-x1)²+h²) - (x-x2)/((x-x2)²+h²)]

    参数:
        x:  (N,) 位置坐标 (mm)
        A:  振幅 (V·mm)，正比于磁化强度 × 槽深
        x1: 左边缘位置 (mm)
        x2: 右边缘位置 (mm)
        h:  有效深度 (mm)，包含提离 + 缺陷等效深度

    返回:
        Bz: (N,) 理论磁场值 (V)
    """
    x = np.asarray(x, dtype=np.float64)
    return A * ((x - x1) / ((x - x1)**2 + h**2) -
                (x - x2) / ((x - x2)**2 + h**2))


def fit_defect_profile(x, bz_profile, x_center_guess, pp_guess):
    """
    用磁偶极子模型拟合单个 Bz 剖面，反演缺陷几何参数。

    参数:
        x:          (N,) 位置坐标 (mm)
        bz_profile: (N,) 校正后 Bz 值 (V)
        x_center_guess: 缺陷中心初始估计 (mm)
        pp_guess:  峰峰值初始估计 (V)

    返回:
        dict: {
            'x1': 左边缘 (mm),
            'x2': 右边缘 (mm),
            'width': 槽宽 (mm),
            'h_eff': 有效深度 (mm),
            'A': 振幅 (V·mm),
            'depth_est': 估算槽深 (mm),
            'r_squared': 拟合优度,
            'success': True/False,
            'fitted_curve': (N,) 最佳拟合曲线,
        }
        拟合失败时返回 None
    """
    from scipy.optimize import curve_fit

    x_arr = np.asarray(x, dtype=np.float64)
    bz_arr = np.asarray(bz_profile, dtype=np.float64)

    # 初始猜测
    half_w = max(1.0, pp_guess * 2)  # 半宽估计 ~ 峰间距 / 2
    A0 = pp_guess * 5.0              # 振幅初始估计
    x1_0 = x_center_guess - half_w
    x2_0 = x_center_guess + half_w
    h0 = 5.0                         # 有效深度初始 ~5mm

    p0 = [A0, x1_0, x2_0, h0]

    # 边界
    bounds_lower = [0, x_arr.min(), x_arr.min(), 0.5]
    bounds_upper = [A0 * 100, x_arr.max(), x_arr.max(), 50.0]

    try:
        popt, pcov = curve_fit(
            dipole_bz_model, x_arr, bz_arr,
            p0=p0,
            bounds=(bounds_lower, bounds_upper),
            maxfev=2000,
        )
        A_fit, x1_fit, x2_fit, h_fit = popt

        # 确保 x1 < x2
        if x1_fit > x2_fit:
            x1_fit, x2_fit = x2_fit, x1_fit

        width_fit = abs(x2_fit - x1_fit)

        # 拟合优度
        fitted = dipole_bz_model(x_arr, *popt)
        ss_res = np.sum((bz_arr - fitted)**2)
        ss_tot = np.sum((bz_arr - np.mean(bz_arr))**2)
        r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

        # 深度估算：h_fit 包含提离 + 等效深度
        # 提离约 1mm，深度 ≈ (h_fit - 1.0)，限制在 0~10mm
        depth_est = max(0.0, min(10.0, h_fit - 1.0))

        return {
            'x1': float(x1_fit),
            'x2': float(x2_fit),
            'width': width_fit,
            'h_eff': float(h_fit),
            'A': float(A_fit),
            'depth_est': depth_est,
            'r_squared': r_squared,
            'success': r_squared > 0.3,
            'fitted_curve': fitted,
        }
    except Exception as e:
        return {
            'success': False,
            'error': str(e),
        }


def fit_all_channels(x, y, bz_grid, region_xs, region_xe, region_cs, region_ce,
                      max_channels=3, min_bpp=0.003):
    """
    对信号最强的几个通道分别拟合，取 R² 最高的作为结果。

    只拟合最强通道（默认 3 个），大幅加速。Bpp < min_bpp 的通道跳过。

    返回:
        dict 或 None
    """
    xc = float((x[region_xs] + x[region_xe]) / 2)

    # 计算每个通道的 Bpp，选最强的
    ch_pps = []
    for ch in range(region_cs, region_ce + 1):
        seg = bz_grid[region_xs:region_xe+1, ch]
        pp = float(seg.max() - seg.min())
        ch_pps.append((ch, pp))

    # 按 Bpp 降序，取前 max_channels 个
    ch_pps.sort(key=lambda x: x[1], reverse=True)
    top_channels = [ch for ch, pp in ch_pps[:max_channels] if pp >= min_bpp]

    if not top_channels:
        return None

    all_results = []
    for ch in top_channels:
        seg = bz_grid[region_xs:region_xe+1, ch]
        pp = float(seg.max() - seg.min())
        x_seg = x[region_xs:region_xe+1]
        r = fit_defect_profile(x_seg, seg, xc, pp)
        if r and r['success']:
            all_results.append(r)

    if not all_results:
        return None

    # 取 R² 最高的那个
    rs = [r['r_squared'] for r in all_results]
    best = all_results[np.argmax(rs)]

    return {
        'x1': best['x1'],
        'x2': best['x2'],
        'width': best['width'],
        'h_eff': best['h_eff'],
        'A': best['A'],
        'depth_est': best['depth_est'],
        'r_squared': best['r_squared'],
        'success': True,
        'n_channels_fitted': len(all_results),
        'fitted_curve': best['fitted_curve'],
    }


def estimate_depth_from_bpp(bpp, plate_thickness=None):
    """
    从峰峰值估算缺陷深度（旧方法，保留兼容，推荐用 fit_defect_profile）。
    """
    return bpp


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
                 min_bpp_ratio=0.15, merge_gap_mm=60,
                 detection_method='2d_connected',
                 use_model_fit=True):
        """
        参数:
            n_sigma: 异常检测阈值 (×噪声σ)，默认 2.0
            min_channels: 最少跨通道数，默认 3
            min_width_mm: 最小缺陷宽度 (mm)，默认 10
            min_bpp_ratio: 最小 Bpp 比例（相对最强峰的比值），用于过滤噪声
            merge_gap_mm: 合并相邻候选的间距 (mm)
            detection_method: 'multichannel' (推荐) 或 '2d_connected'
        """
        self.n_sigma = n_sigma
        self.min_channels = min_channels
        self.min_width_mm = min_width_mm
        self.min_bpp_ratio = min_bpp_ratio
        self.merge_gap_mm = merge_gap_mm
        self.detection_method = detection_method
        self.use_model_fit = use_model_fit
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

        # 2. 缺陷检测
        if self.detection_method == '2d_connected':
            raw_defects = find_defects_2d(
                x, y, bz, sigma,
                n_sigma=self.n_sigma,
                min_channels=self.min_channels,
                min_width_mm=self.min_width_mm,
            )
            print(f"  2D连通域候选缺陷: {len(raw_defects)}")
        else:
            raw_defects = find_defects_multichannel(
                x, y, bz, sigma,
                n_sigma=self.n_sigma,
                min_channels=self.min_channels,
                min_width_mm=self.min_width_mm,
            )
            print(f"  多通道融合候选缺陷: {len(raw_defects)}")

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

        # 5. 磁偶极子模型拟合 → 精确几何参数（可选）
        if defects and self.use_model_fit:
            for d_idx, d in enumerate(defects):
                candidate = candidates[d_idx]
                xs, xe, cs, ce, bpp_val = candidate

                fit_result = fit_all_channels(x, y, bz, xs, xe, cs, ce)

                if fit_result and fit_result['success']:
                    d.x_center = (fit_result['x1'] + fit_result['x2']) / 2
                    d.width_x = fit_result['width']
                    d.depth_est = round(fit_result['depth_est'], 2)
                    d.peak_distance = fit_result['width']
                    d.confidence = min(1.0, fit_result['r_squared'])
                    d.fit_x1 = round(fit_result['x1'], 2)
                    d.fit_x2 = round(fit_result['x2'], 2)
                    d.fit_h_eff = round(fit_result['h_eff'], 2)
                    d.fit_A = round(fit_result['A'], 4)
                    d.fit_r2 = round(fit_result['r_squared'], 3)
                else:
                    d.depth_est = round(d.bpp / max(d.bpp for d in defects) *
                                        PLATE_THICKNESS * 0.8, 2) if defects else 0.0
        elif defects:
            # 不用模型拟合时，Bpp 归一化估算深度
            max_bpp = max(d.bpp for d in defects)
            if max_bpp > 0:
                for d in defects:
                    d.depth_est = round(d.bpp / max_bpp * PLATE_THICKNESS * 0.8, 2)

            # 重新按 x 排序
            defects.sort(key=lambda d: d.x_center)
            for i, d in enumerate(defects):
                d.id = i + 1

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
            fit_info = ""
            if d.fit_r2 is not None:
                fit_info = (f" x1={d.fit_x1:.1f} x2={d.fit_x2:.1f} "
                           f"R²={d.fit_r2:.3f}")
            print(f"     #{d.id}: x={d.x_center:.0f}mm y={d.y_center:.1f}mm "
                  f"深~{d.depth_est:.1f}mm 宽x={d.width_x:.1f}mm "
                  f"宽y={d.width_y:.1f}mm 形={d.shape} "
                  f"Bpp={d.bpp:.4f}V 可信={d.confidence:.2f}"
                  + fit_info)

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


    @staticmethod
    def compare_with_ground_truth(detected_defects, gt_centers, gt_depths,
                                   tolerance_mm=50.0):
        """
        将检测结果与 ground truth 做定量对比。

        返回:
            dict 包含 matched_pairs, missed, false_positives,
            position_rmse, depth_correlation 等
        """
        from mfl_3d.verification import match_to_ground_truth

        det_positions = [d.x_center for d in detected_defects]
        match_result = match_to_ground_truth(det_positions, gt_centers, tolerance_mm)

        # 位置 RMSE
        pos_errors = [e for _, _, e in match_result['matched']]
        if pos_errors:
            position_rmse = float(np.sqrt(np.mean(np.array(pos_errors)**2)))
        else:
            position_rmse = float('inf')

        # 深度相关性
        det_depths = []
        gt_depths_matched = []
        for gt_idx, det_idx, _ in match_result['matched']:
            det_depths.append(detected_defects[det_idx].bpp)
            gt_depths_matched.append(gt_depths[gt_idx])

        depth_correlation = None
        if len(gt_depths_matched) >= 2:
            depth_correlation = float(np.corrcoef(gt_depths_matched, det_depths)[0, 1])

        # Bpp → 深度 线性拟合
        bpp_slope = None
        bpp_intercept = None
        if len(gt_depths_matched) >= 2:
            gt_arr = np.array(gt_depths_matched)
            bpp_arr = np.array(det_depths)
            A = np.vstack([bpp_arr, np.ones_like(bpp_arr)]).T
            bpp_slope, bpp_intercept = np.linalg.lstsq(A, gt_arr, rcond=None)[0]

        n_false = len(match_result['false_pos'])
        n_missed = len(match_result['missed'])

        return {
            'matched_pairs': [(gt_idx, det_idx, err) for gt_idx, det_idx, err
                              in match_result['matched']],
            'missed': match_result['missed'],
            'false_positives': match_result['false_pos'],
            'position_rmse': position_rmse,
            'depth_correlation': depth_correlation,
            'bpp_slope': float(bpp_slope) if bpp_slope is not None else None,
            'bpp_intercept': float(bpp_intercept) if bpp_intercept is not None else None,
            'n_matched': len(match_result['matched']),
            'n_gt': len(gt_centers),
            'n_detected': len(detected_defects),
            'n_false': n_false,
            'n_missed': n_missed,
        }

    def run_parameter_sweep(self, processor, n_sigma_values=None,
                             min_bpp_values=None):
        """
        参数网格搜索：测试多组 (n_sigma, min_bpp_ratio) 组合，
        找到最优检测参数。

        返回:
            list[dict]: 每组参数的结果摘要
        """
        from mfl_3d.verification import load_ground_truth
        gt = load_ground_truth()

        if n_sigma_values is None:
            n_sigma_values = [1.5, 2.0, 2.5, 3.0]
        if min_bpp_values is None:
            min_bpp_values = [0.10, 0.15, 0.20, 0.25]

        results = []
        total = len(n_sigma_values) * len(min_bpp_values)
        count = 0

        for ns in n_sigma_values:
            for mb in min_bpp_values:
                count += 1
                print(f"  [{count}/{total}] n_sigma={ns}, min_bpp_ratio={mb}")

                # 临时创建 inverter 并运行
                inv = DefectInverter(
                    n_sigma=ns, min_bpp_ratio=mb,
                    min_channels=self.min_channels,
                    min_width_mm=self.min_width_mm,
                    merge_gap_mm=self.merge_gap_mm,
                )
                inv.invert(processor)
                comparison = DefectInverter.compare_with_ground_truth(
                    inv.result.defects, gt['centers_mm'], gt['depths']
                )

                results.append({
                    'n_sigma': ns,
                    'min_bpp_ratio': mb,
                    'n_detected': inv.result.n_defects,
                    'n_matched': comparison['n_matched'],
                    'n_false': comparison['n_false'],
                    'n_missed': comparison['n_missed'],
                    'position_rmse': comparison['position_rmse'],
                    'depth_correlation': comparison['depth_correlation'],
                    'defects': inv.result.defects,
                    'comparison': comparison,
                })

        return results


def _extract_region_bpp(x, bz_channel, region):
    """提取区域内某通道的 Bpp。"""
    s, e, _ = region
    margin = max(50, (e - s) // 4)
    s2 = max(0, s - margin)
    e2 = min(len(x), e + margin)
    seg = bz_channel[s2:e2]
    return seg.max(), seg.min(), seg.max() - seg.min()


# ============================================================
# 验证脚本
# ============================================================
if __name__ == "__main__":
    import argparse
    from mfl_3d.data_loader import MFLDataLoader
    from mfl_3d.signal_processor import MFLProcessor
    from mfl_3d.verification import (
        get_verify_dir, load_ground_truth, plot_and_save,
        save_text_report, check_matplotlib,
        map_gt_to_x_axis,
    )

    parser = argparse.ArgumentParser(description='Step-04 缺陷反演验证')
    parser.add_argument('--file', type=int, default=1,
                        help='数据文件编号 (1-6)，默认 1')
    parser.add_argument('--n-sigma', type=float, default=2.0,
                        help='检测阈值 (×σ)，默认 2.0')
    parser.add_argument('--min-bpp-ratio', type=float, default=0.15,
                        help='最小Bpp比例过滤，默认 0.15')
    parser.add_argument('--sweep', action='store_true',
                        help='运行参数网格搜索')
    args = parser.parse_args()

    file_idx = args.file
    gt = load_ground_truth()
    step = "step04"
    HAS_MPL = check_matplotlib()

    print("=" * 60)
    print(f"STEP-04 缺陷反演验证 — 文件 {file_idx}")
    print("=" * 60)

    # ---- 加载 + 处理 ----
    loader = MFLDataLoader()
    loader.load_file(file_idx)
    proc = MFLProcessor(loader)
    proc.process(method='sg')

    x, y, bz = proc.x, proc.y, proc.bz_corrected

    # 将 GT 位置映射到实际 X 轴
    gt_x = map_gt_to_x_axis(gt['centers_mm'], x)

    from mfl_3d.config import FILE_SPEEDS, PLATE_THICKNESS
    speed_label = FILE_SPEEDS.get(file_idx, f"文件{file_idx}")

    # ---- 反演 ----
    inverter = DefectInverter(
        n_sigma=args.n_sigma,
        min_bpp_ratio=args.min_bpp_ratio,
    )
    inv_result = inverter.invert(proc)
    print(inverter.report())

    detected = inv_result.defects
    noise_sigma = inv_result.noise_sigma
    threshold = inv_result.detection_threshold

    # ================================================================
    # 输出 1: 检测热力图（Bz + ground truth 圆圈 + 检测红框）
    # ================================================================
    if HAS_MPL:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle, Ellipse

        fig, ax = plt.subplots(figsize=(16, 8))
        extent = [x[0], x[-1], y[0], y[-1]]
        im = ax.imshow(bz.T, aspect='auto', origin='lower', extent=extent,
                        cmap='coolwarm', interpolation='bilinear')
        cbar = fig.colorbar(im, ax=ax, label='Bz Corrected (V)', shrink=0.85)

        # Ground truth: 绿色圆圈
        for i, (cx, depth) in enumerate(zip(gt_x, gt['depths'])):
            cy = 0
            circle = Ellipse((cx, cy), width=gt['length_mm'], height=gt['width_mm']*3,
                              edgecolor='#2ecc71', facecolor='none',
                              linewidth=2.5, linestyle='-', alpha=0.9)
            ax.add_patch(circle)
            ax.annotate(f'GT #{i+1}\n{depth}mm', xy=(cx, y[-1]),
                         xytext=(0, 14), textcoords='offset points',
                         fontsize=9, color='#2ecc71', fontweight='bold',
                         ha='center', va='bottom')

        # 检测结果: 红色矩形
        colors_det = ['#e74c3c', '#e67e22', '#f39c12', '#c0392b',
                       '#d35400', '#a93226']
        for d in detected:
            rect = Rectangle(
                (d.x_center - d.width_x/2, d.y_center - d.width_y/2),
                d.width_x, d.width_y,
                edgecolor=colors_det[(d.id-1) % len(colors_det)],
                facecolor='none', linewidth=2, linestyle='--', alpha=0.8
            )
            ax.add_patch(rect)
            ax.annotate(f'D{d.id}', xy=(d.x_center, d.y_center + d.width_y/2),
                         xytext=(0, 5), textcoords='offset points',
                         fontsize=8, color='#e74c3c', fontweight='bold',
                         ha='center')

        ax.set_xlabel('X 位置 (mm)')
        ax.set_ylabel('Y 位置 (mm)')
        ax.set_title(f'缺陷检测验证 — {speed_label} | '
                      f'{len(detected)} 检出 / 4 GT | '
                      f'绿圈=GT, 红框=检测 (nσ={args.n_sigma}, bpp>{args.min_bpp_ratio})')
        plt.tight_layout()
        plot_and_save(fig, f"01_detection_heatmap_file{file_idx}.png", step)

    # ================================================================
    # 输出 2: Ground Truth 对比报告
    # ================================================================
    comparison = DefectInverter.compare_with_ground_truth(
        detected, gt_x, gt['depths'],
        tolerance_mm=50.0
    )

    comp_lines = []
    comp_lines.append("GROUND TRUTH COMPARISON REPORT")
    comp_lines.append("=" * 60)
    comp_lines.append(f"文件:    far_30kHz_150kS_{file_idx}.txt ({speed_label})")
    comp_lines.append(f"参数:    n_sigma={args.n_sigma}, min_bpp_ratio={args.min_bpp_ratio}")
    comp_lines.append(f"噪声 σ:  {noise_sigma:.5f} V")
    comp_lines.append(f"阈值:    {threshold:.5f} V")
    comp_lines.append("")

    if comparison['matched_pairs']:
        comp_lines.append(
            f"{'GT#':>4} {'GT X':>8} {'Det#':>6} {'Det X':>8} "
            f"{'Err mm':>8} {'GT深':>7} {'Bpp(V)':>10} {'形状':>6}"
        )
        comp_lines.append("-" * 60)
        for gt_idx, det_idx, err in comparison['matched_pairs']:
            d = detected[det_idx]
            comp_lines.append(
                f"{gt_idx+1:>4} {gt['centers_mm'][gt_idx]:>8.0f} "
                f"{d.id:>6} {d.x_center:>8.0f} {err:>8.1f} "
                f"{gt['depths'][gt_idx]:>7.0f} {d.bpp:>10.5f} "
                f"{d.shape:>6}"
            )

    comp_lines.append("")
    comp_lines.append("SUMMARY:")
    comp_lines.append(f"  Matched:         {comparison['n_matched']}/{comparison['n_gt']}")
    comp_lines.append(f"  Missed (FN):     {comparison['n_missed']}")
    comp_lines.append(f"  False Positives: {comparison['n_false']}")
    comp_lines.append(f"  Position RMSE:   {comparison['position_rmse']:.1f} mm "
                      f"({'PASS' if comparison['position_rmse'] < 50 else 'FAIL'})")
    if comparison['depth_correlation'] is not None:
        comp_lines.append(f"  Depth Corr (r):  {comparison['depth_correlation']:.3f} "
                          f"({'PASS' if comparison['depth_correlation'] > 0.7 else 'FAIL'})")
    if comparison['bpp_slope'] is not None:
        comp_lines.append(f"  Bpp→Depth:       depth = {comparison['bpp_slope']:.3f} × Bpp "
                          f"+ {comparison['bpp_intercept']:.3f}")

    # 对检测到的缺陷做简单诊断
    comp_lines.append("")
    if comparison['n_matched'] == 4 and comparison['n_false'] == 0:
        comp_lines.append("VERDICT: PASS — 4/4 检出，无假阳性")
    elif comparison['n_matched'] == 4 and comparison['n_false'] > 0:
        comp_lines.append(f"VERDICT: ACCEPTABLE — 4/4 检出，{comparison['n_false']} 假阳性")
    elif comparison['n_matched'] >= 3:
        comp_lines.append(f"VERDICT: PARTIAL — {comparison['n_matched']}/4 检出")
    else:
        comp_lines.append(f"VERDICT: FAIL — 仅 {comparison['n_matched']}/4 检出")
    comp_lines.append("=" * 60)

    report_text = '\n'.join(comp_lines)
    save_text_report(report_text, f"02_ground_truth_comparison_file{file_idx}.txt", step)
    print('\n' + report_text)

    # ================================================================
    # 输出 3: 参数扫描
    # ================================================================
    if args.sweep:
        print("\n运行参数网格搜索...")
        sweep_results = inverter.run_parameter_sweep(proc)

        if HAS_MPL:
            # 提取网格
            ns_vals = sorted(set(r['n_sigma'] for r in sweep_results))
            mb_vals = sorted(set(r['min_bpp_ratio'] for r in sweep_results))

            # RMSE 矩阵和 matched 矩阵
            rmse_grid = np.zeros((len(mb_vals), len(ns_vals)))
            matched_grid = np.zeros((len(mb_vals), len(ns_vals)), dtype=int)
            for r in sweep_results:
                i = mb_vals.index(r['min_bpp_ratio'])
                j = ns_vals.index(r['n_sigma'])
                rmse_grid[i, j] = (r['position_rmse']
                                   if r['position_rmse'] != float('inf') else 100)
                matched_grid[i, j] = r['n_matched']

            fig3, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 5))

            # 左: RMSE 热力图
            im_a = ax_a.imshow(rmse_grid, aspect='auto', origin='lower',
                                cmap='RdYlGn_r', vmin=0, vmax=100)
            ax_a.set_xticks(range(len(ns_vals)))
            ax_a.set_xticklabels([str(v) for v in ns_vals])
            ax_a.set_yticks(range(len(mb_vals)))
            ax_a.set_yticklabels([str(v) for v in mb_vals])
            ax_a.set_xlabel('n_sigma')
            ax_a.set_ylabel('min_bpp_ratio')
            ax_a.set_title('Position RMSE (mm) — 越低越好')
            for i in range(len(mb_vals)):
                for j in range(len(ns_vals)):
                    ax_a.text(j, i, f'{rmse_grid[i,j]:.0f}', ha='center',
                              va='center', fontsize=9, fontweight='bold')
            cbar_a = fig3.colorbar(im_a, ax=ax_a, shrink=0.85)

            # 右: 检出数
            im_b = ax_b.imshow(matched_grid, aspect='auto', origin='lower',
                                cmap='RdYlGn', vmin=0, vmax=4)
            ax_b.set_xticks(range(len(ns_vals)))
            ax_b.set_xticklabels([str(v) for v in ns_vals])
            ax_b.set_yticks(range(len(mb_vals)))
            ax_b.set_yticklabels([str(v) for v in mb_vals])
            ax_b.set_xlabel('n_sigma')
            ax_b.set_ylabel('min_bpp_ratio')
            ax_b.set_title('Matched Defects (目标=4)')
            for i in range(len(mb_vals)):
                for j in range(len(ns_vals)):
                    ax_b.text(j, i, str(matched_grid[i, j]), ha='center',
                              va='center', fontsize=11, fontweight='bold')
            cbar_b = fig3.colorbar(im_b, ax=ax_b, shrink=0.85)

            fig3.suptitle(f'参数网格搜索 — {speed_label}', fontsize=13,
                           fontweight='bold')
            plt.tight_layout()
            plot_and_save(fig3, f"03_parameter_sweep_file{file_idx}.png", step)
    else:
        sweep_results = None
        print("  (跳过参数扫描，加 --sweep 启用)")

    # ================================================================
    # 输出 4: 深度相关性散点图
    # ================================================================
    if HAS_MPL and comparison['matched_pairs']:
        fig4, ax4 = plt.subplots(figsize=(8, 6))

        gt_depths_list = []
        bpp_list = []
        det_ids = []
        for gt_idx, det_idx, _ in comparison['matched_pairs']:
            gt_depths_list.append(gt['depths'][gt_idx])
            bpp_list.append(detected[det_idx].bpp)
            det_ids.append(detected[det_idx].id)

        ax4.scatter(bpp_list, gt_depths_list, c='#e74c3c', s=100,
                     zorder=5, edgecolors='#2c3e50', linewidths=1)
        for i, did in enumerate(det_ids):
            ax4.annotate(f'D{did}', xy=(bpp_list[i], gt_depths_list[i]),
                          xytext=(5, 5), textcoords='offset points',
                          fontsize=9, fontweight='bold')

        # 线性拟合
        if len(bpp_list) >= 2:
            z = np.polyfit(bpp_list, gt_depths_list, 1)
            p = np.poly1d(z)
            x_fit = np.linspace(min(bpp_list)*0.8, max(bpp_list)*1.1, 100)
            ax4.plot(x_fit, p(x_fit), '--', color='#3498db', linewidth=1.5,
                      label=f'拟合: depth={z[0]:.1f}×Bpp + {z[1]:.1f}')

        ax4.set_xlabel('Bpp (V) — 信号强度')
        ax4.set_ylabel('Ground Truth 深度 (mm)')
        corr_str = (f'{comparison["depth_correlation"]:.3f}'
                     if comparison["depth_correlation"] is not None
                     else 'N/A (需≥2匹配)')
        ax4.set_title(f'深度 vs Bpp 相关性 — {speed_label} (r={corr_str})')
        ax4.legend(fontsize=9)
        ax4.grid(True, alpha=0.3)
        plt.tight_layout()
        plot_and_save(fig4, f"04_depth_correlation_file{file_idx}.png", step)

    # ================================================================
    # 输出 5: 四个 GT 位置的 Bz 剖面
    # ================================================================
    if HAS_MPL:
        fig5, axes5 = plt.subplots(2, 2, figsize=(16, 10))
        axes5 = axes5.flatten()

        window_half = 25  # mm
        colors_ch = plt.cm.viridis(np.linspace(0.1, 0.9, 10))

        for i, (cx, depth) in enumerate(zip(gt_x, gt['depths'])):
            ax = axes5[i]
            mask_w = (x >= cx - window_half) & (x <= cx + window_half)
            xs = x[mask_w]

            for ch in range(10):
                ch_bz = bz[mask_w, ch]
                ax.plot(xs, ch_bz, color=colors_ch[ch], linewidth=0.8,
                         alpha=0.7, label=f'ch{ch}')

            ax.set_title(f'Slot {i+1}: x={cx}mm, 深={depth}mm')
            ax.set_xlabel('X (mm)')
            ax.set_ylabel('Bz (V)')
            ax.axhline(y=0, color='#95a5a6', linestyle='-', linewidth=0.5)
            ax.grid(True, alpha=0.3)

        # 图例放外面
        handles, labels = axes5[0].get_legend_handles_labels()
        fig5.legend(handles, labels, loc='lower center', ncol=10,
                     fontsize=7, bbox_to_anchor=(0.5, -0.02))
        fig5.suptitle(f'Bz 多通道剖面 @ GT 缺陷位置 — {speed_label}',
                       fontsize=13, fontweight='bold')
        plt.tight_layout()
        plot_and_save(fig5, f"05_bz_profiles_at_defects_file{file_idx}.png", step)

    # ================================================================
    # 输出 6: 磁偶极子拟合曲线（实测 vs 模型）
    # ================================================================
    if HAS_MPL and detected:
        # 对每个检出缺陷，取中心通道画实测 + 拟合曲线
        n_det = len(detected)
        n_cols = min(3, n_det)
        n_rows = (n_det + n_cols - 1) // n_cols
        fig6, axes6 = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
        if n_det == 1:
            axes6 = np.array([axes6])
        axes6 = np.atleast_1d(axes6).flatten()

        for idx, d in enumerate(detected):
            ax = axes6[idx]
            # 找这个缺陷信号最强的通道
            ch_pps = d.channel_pps if d.channel_pps else []
            best_ch = int(np.argmax(ch_pps)) if len(ch_pps) > 0 else bz.shape[1] // 2

            window_mm = 30.0
            dx = x[1] - x[0]
            half_win = max(100, int(window_mm / dx))
            cx_idx = int(np.searchsorted(x, d.x_center))
            lo = max(0, cx_idx - half_win)
            hi = min(len(x), cx_idx + half_win)
            xs = x[lo:hi]
            ys = bz[lo:hi, best_ch]

            # 实测
            ax.plot(xs, ys, color='#2c3e50', linewidth=0.8, alpha=0.9,
                     label='实测 Bz')

            # 拟合曲线 — 用存储的拟合参数
            if d.fit_r2 is not None and d.fit_r2 > 0 and d.fit_A is not None:
                fitted = dipole_bz_model(xs, d.fit_A,
                                          d.fit_x1, d.fit_x2,
                                          d.fit_h_eff)
                ax.plot(xs, fitted, color='#e74c3c', linewidth=2.0, alpha=0.9,
                         linestyle='--', label=f'模型拟合 (R²={d.fit_r2:.3f})')
                # 标注边缘位置
                ax.axvline(x=d.fit_x1, color='#e74c3c', linestyle=':',
                            linewidth=1, alpha=0.5)
                ax.axvline(x=d.fit_x2, color='#e74c3c', linestyle=':',
                            linewidth=1, alpha=0.5)

            ax.axhline(y=0, color='#95a5a6', linewidth=0.5)
            ax.set_title(f'#{d.id}: x={d.x_center:.0f}mm 深~{d.depth_est:.1f}mm '
                          f'宽={d.width_x:.1f}mm  '
                          f'R²={d.fit_r2 if d.fit_r2 else "N/A"}')
            ax.set_xlabel('X (mm)')
            ax.set_ylabel('Bz (V)')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        # 隐藏多余的 subplot
        for idx in range(n_det, len(axes6)):
            axes6[idx].set_visible(False)

        fig6.suptitle(f'磁偶极子模型拟合 — {speed_label} | '
                       f'红色虚线=拟合, 竖线=边缘位置',
                       fontsize=13, fontweight='bold')
        plt.tight_layout()
        plot_and_save(fig6, f"06_dipole_fit_file{file_idx}.png", step)

    print(f"\n验证输出目录: {get_verify_dir(step)}")
    print("完成 — 检查检测热力图、GT对比报告、参数扫描结果判断反演是否准确。")
