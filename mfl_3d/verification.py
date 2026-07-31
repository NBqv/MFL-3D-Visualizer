"""
MFL 3D 可视化工具 — 验证辅助模块

提供各步骤共用的验证工具：输出目录管理、ground truth 加载、
matplotlib 绘图保存、编码器解包等。

用法:
    from mfl_3d.verification import get_verify_dir, load_ground_truth, plot_and_save
"""

import os
import sys
import numpy as np
from pathlib import Path

# ---- matplotlib 可选加载 ----
try:
    import matplotlib
    matplotlib.use('Agg')  # 无 GUI 后端
    import matplotlib.pyplot as plt
    HAS_MPL = True

    # 尝试设置中文字体
    _CHINESE_FONTS = ['Microsoft YaHei', 'SimHei', 'SimSun',
                      'WenQuanYi Micro Hei', 'Noto Sans CJK SC',
                      'Source Han Sans SC', 'Arial Unicode MS']
    _available_fonts = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    for _font in _CHINESE_FONTS:
        if _font in _available_fonts:
            matplotlib.rcParams['font.sans-serif'] = [_font, 'DejaVu Sans']
            matplotlib.rcParams['axes.unicode_minus'] = False
            break
except ImportError:
    HAS_MPL = False


# ============================================================
# 输出目录
# ============================================================

def get_verify_dir(step_name):
    """
    获取/创建验证输出目录。

    参数:
        step_name: "step02" / "step03" / "step04" / "step05" / "step07"

    返回:
        Path 对象，目录已确保存在
    """
    project_dir = Path(__file__).parent
    verify_dir = project_dir / "output" / "verify" / step_name
    os.makedirs(verify_dir, exist_ok=True)
    return verify_dir


# ============================================================
# Ground Truth 加载
# ============================================================

def load_ground_truth():
    """
    从 config 读取已知缺陷的 ground truth 参数。

    返回:
        dict: {
            'centers_mm': [230.0, 460.0, 690.0, 920.0],
            'depths':     [2, 4, 6, 8],
            'length_mm':  50.0,
            'width_mm':   2.0,
            'n_slots':    4,
        }
    """
    from mfl_3d.config import (
        SLOT_CENTERS_MM, SLOT_DEPTHS, SLOT_LENGTH, SLOT_WIDTH,
        PLATE_LENGTH, PLATE_WIDTH, PLATE_THICKNESS,
    )
    return {
        'centers_mm': list(SLOT_CENTERS_MM),
        'depths':     list(SLOT_DEPTHS),
        'length_mm':  SLOT_LENGTH,
        'width_mm':   SLOT_WIDTH,
        'n_slots':    len(SLOT_CENTERS_MM),
        'plate_length':   PLATE_LENGTH,
        'plate_width':    PLATE_WIDTH,
        'plate_thickness': PLATE_THICKNESS,
    }


def map_gt_to_x_axis(gt_centers, x_actual, plate_length=None):
    """
    将 ground truth 位置从 0~plate_length 坐标系映射到实际 X 轴。

    因为编码器给出的实际行程可能 ≠ 钢板长度（如编码器走了 1033mm
    但钢板是 1150mm），GT 位置需要按比例缩放。

    参数:
        gt_centers:    GT 中心位置列表（在 0~plate_length 坐标系）
        x_actual:      实际的 X 轴数组
        plate_length:  钢板长度，默认从 config 读取

    返回:
        list[float]: 映射后的 GT 位置
    """
    from mfl_3d.config import PLATE_LENGTH
    if plate_length is None:
        plate_length = PLATE_LENGTH

    x_min = float(np.min(x_actual))
    x_max = float(np.max(x_actual))
    x_range = x_max - x_min

    mapped = []
    for cx in gt_centers:
        frac = cx / plate_length  # GT 在钢板上的相对位置 (0~1)
        mapped.append(x_min + frac * x_range)
    return mapped


# ============================================================
# 通用绘图保存
# ============================================================

def plot_and_save(fig, filename, step_name, dpi=150, close=True):
    """
    保存 matplotlib figure 到验证目录。

    参数:
        fig:   matplotlib Figure
        filename: 文件名 (如 "01_heatmap.png")
        step_name: "step02" 等
        dpi:   分辨率
        close:  是否关闭 figure
    """
    if not HAS_MPL:
        print(f"  [跳过] matplotlib 未安装，无法保存: {filename}")
        if close and fig is not None:
            plt.close(fig)
        return None

    verify_dir = get_verify_dir(step_name)
    filepath = verify_dir / filename
    fig.savefig(str(filepath), dpi=dpi, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"  [OK] {filepath}")
    if close:
        plt.close(fig)
    return filepath


def check_matplotlib():
    """返回 matplotlib 是否可用。"""
    return HAS_MPL


# ============================================================
# 编码器信号处理
# ============================================================

def unwrap_encoder(encoder_signal, jump_threshold=-1.0):
    """
    解包编码器信号：检测大幅负跳变（编码器重置），累积补偿。

    原理:
      - 编码器在工作范围内递增计数
      - 到达上限后重置归零（产生大幅负跳变）
      - 检测这些跳变，累加跳变量，使信号单调递增

    参数:
        encoder_signal: (N,) 原始编码器信号
        jump_threshold: 跳变阈值，低于此值的 diff 视为重置

    返回:
        unwrapped: (N,) 解包后的单调递增信号
    """
    signal = np.asarray(encoder_signal, dtype=np.float64)
    N = len(signal)

    if N < 2:
        return signal.copy()

    diff = np.diff(signal)
    # 大幅负跳变 = 编码器重置
    jumps = diff < jump_threshold
    n_jumps = int(np.sum(jumps))
    print(f"  编码器解包: 检测到 {n_jumps} 次重置跳变 (阈值 < {jump_threshold})")

    if n_jumps == 0:
        return signal.copy()

    # 累积补偿
    jump_indices = np.where(jumps)[0]
    correction = np.zeros(N, dtype=np.float64)
    cumsum_jump = 0.0
    for idx in jump_indices:
        cumsum_jump += -diff[idx]  # diff[idx] 是负值，-diff 是跳变量
        correction[idx + 1:] = cumsum_jump

    unwrapped = signal + correction
    return unwrapped


def encoder_to_position_mm(encoder_unwrapped, step_mm=0.115):
    """
    将解包后的编码器信号转换为毫米位置。

    参数:
        encoder_unwrapped: (N,) 解包后编码器
        step_mm: 每编码器单位对应的毫米数

    返回:
        pos_mm: (N,) 绝对位置 (mm)
    """
    return encoder_unwrapped * step_mm


def encoder_stats(encoder_raw, unwrapped, step_mm=0.115):
    """
    返回编码器统计信息字典。
    """
    return {
        'raw_min':     float(np.min(encoder_raw)),
        'raw_max':     float(np.max(encoder_raw)),
        'n_resets':    int(np.sum(np.diff(encoder_raw) < -1.0)),
        'total_travel_mm': float((unwrapped[-1] - unwrapped[0]) * step_mm),
        'unwrapped_range': (float(unwrapped[0]), float(unwrapped[-1])),
    }


# ============================================================
# 文字报告
# ============================================================

def save_text_report(lines, filename, step_name):
    """
    保存文字报告到验证目录。

    参数:
        lines:    str 或 list[str]
        filename: 文件名
        step_name: "step02" 等
    """
    if isinstance(lines, list):
        lines = '\n'.join(lines)
    verify_dir = get_verify_dir(step_name)
    filepath = verify_dir / filename
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(lines)
    print(f"  [OK] {filepath}")
    return filepath


# ============================================================
# 通用距离匹配
# ============================================================

def match_to_ground_truth(detected_positions, gt_centers, tolerance_mm=50.0):
    """
    将检测到的缺陷位置与 ground truth 做贪心匹配。

    参数:
        detected_positions: list[float] — 检测到的 X 中心
        gt_centers:         list[float] — ground truth X 中心
        tolerance_mm:       匹配容忍度

    返回:
        dict: {
            'matched':   list[(gt_idx, det_idx, error_mm)],
            'missed':    list[gt_idx],
            'false_pos': list[det_idx],
        }
    """
    n_gt = len(gt_centers)
    n_det = len(detected_positions)

    # 距离矩阵
    dist = np.zeros((n_gt, n_det))
    for i, gt in enumerate(gt_centers):
        for j, det in enumerate(detected_positions):
            dist[i, j] = abs(gt - det)

    matched = []
    used_det = set()
    used_gt = set()

    # 贪心匹配：每次取最近的一对
    remaining_dist = dist.copy()
    while True:
        if remaining_dist.size == 0:
            break
        idx = np.argmin(remaining_dist)
        i, j = np.unravel_index(idx, dist.shape)
        if dist[i, j] > tolerance_mm or i in used_gt or j in used_det:
            break
        matched.append((i, j, float(dist[i, j])))
        used_gt.add(i)
        used_det.add(j)
        remaining_dist[i, :] = np.inf
        remaining_dist[:, j] = np.inf

    missed = [i for i in range(n_gt) if i not in used_gt]
    false_pos = [j for j in range(n_det) if j not in used_det]

    return {
        'matched': matched,
        'missed': missed,
        'false_pos': false_pos,
    }
