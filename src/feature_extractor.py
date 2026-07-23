"""
MFL-3D-Visualizer 缺陷特征提取模块 (defect-features)

主要功能:
  1. 用已知缺陷间距 (230mm) 精确校准 x 轴位置
  2. 提取每个缺陷的峰峰值、峰间距、面积
  3. 分析深度与信号幅值的关系

校准方法:
  由于远侧缺陷信号很弱（论文说约近侧的 8%），
  采用"已知位置匹配法"校准:
  - 已知 4 个缺陷中心在 100/330/560/790mm（论文参考点倒推）
  - 在信号中匹配最可能的位置
  - 线性拟合校准位置轴
"""

import numpy as np
from scipy import signal as scipy_signal

from src.config import (
    PLATE_LENGTH, SLOT_DEPTHS, SLOT_SPACING,
    N_CHANNELS
)

# 缺陷在 0~1150 坐标系下的理论中心位置
# 论文参考点: x1=200, x2=400, x3=600 (相邻缺陷中点)
# → 缺陷中心 ≈ 100, 300, 500, 700
# → 但实际上 Fig.4 标注的槽间距为 230mm
# → 已知第一个槽在 230mm，最后一个在 920mm
KNOWN_DEFECT_POSITIONS_MM = np.array([230, 460, 690, 920])


def calibrate_by_matching(
    position_mm: np.ndarray,
    bz_signal: np.ndarray,
    known_positions: np.ndarray = KNOWN_DEFECT_POSITIONS_MM,
    defect_width: float = 60
) -> tuple:
    """
    通过在 Bz 信号中搜索与已知位置最匹配的峰来校准位置。

    参数:
        position_mm: 原始位置 (N,)
        bz_signal: Bz 信号 (N,)
        known_positions: 已知缺陷中心位置 (mm)
        defect_width: 每个缺陷的搜索宽度 (mm)

    返回:
        calibrated_pos: 校准后的位置
        match_score: 匹配质量 (0~1)
    """
    N = len(bz_signal)

    # 对每个已知位置，在附近找 Bz 的峰-谷对
    # 然后调整位置偏移和缩放
    best_offset = 0
    best_scale = 1.0
    best_score = -1

    # 搜索偏移和缩放范围
    offsets = np.linspace(-200, 200, 41)
    scales = np.linspace(0.8, 1.2, 21)

    for offset_idx, offset in enumerate(offsets):
        pos_candidate = position_mm + offset

        for scale in scales:
            # 用当前偏移和缩放计算搜索范围
            score = 0
            for kp in known_positions:
                # 找 kp 附近 Bz 峰峰值最大的区域
                mask = (pos_candidate > kp - defect_width) & \
                       (pos_candidate < kp + defect_width)
                if mask.sum() > 10:
                    seg = bz_signal[mask]
                    pp = seg.max() - seg.min()
                    score += pp

            if score > best_score:
                best_score = score
                best_offset = offset
                best_scale = scale

    # 应用最优参数
    calibrated_pos = position_mm * best_scale + best_offset
    calibrated_pos = calibrated_pos - calibrated_pos.min()

    return calibrated_pos, best_score


class DefectAnalyzer:
    """
    基于已知缺陷位置分析的缺陷特征提取器。
    """

    def __init__(self, position_mm: np.ndarray, bz_grid: np.ndarray):
        """
        参数:
            position_mm: x 位置 (N,)
            bz_grid: Bz 值 (N, 10)
        """
        self.pos = position_mm
        self.bz = bz_grid
        self.features = []
        self.defect_regions = []

    def ac_couple(self, channel: int = None):
        """高通滤波去除趋势"""
        from scipy import signal

        if channel is not None:
            sig = self.bz[:, channel].copy()
            b, a = signal.butter(4, 0.0005, 'high')
            ac = signal.filtfilt(b, a, sig)
            return ac
        else:
            result = self.bz.copy()
            for ch in range(N_CHANNELS):
                b, a = signal.butter(4, 0.0005, 'high')
                result[:, ch] = signal.filtfilt(b, a, self.bz[:, ch])
            return result

    def extract_at_known_positions(
        self,
        known_positions: np.ndarray = KNOWN_DEFECT_POSITIONS_MM,
        channel: int = 5,
        window_mm: float = 60
    ) -> list:
        """
        在已知缺陷位置提取特征。

        参数:
            known_positions: 已知缺陷中心 (mm)
            channel: Bz 通道
            window_mm: 每个缺陷的分析窗口 (mm)

        返回:
            features: list[dict]
        """
        self.features = []
        bz_ac = self.ac_couple(channel)

        for i, (kp, depth) in enumerate(zip(known_positions, SLOT_DEPTHS)):
            mask = (self.pos > kp - window_mm/2) & \
                   (self.pos < kp + window_mm/2)

            if mask.sum() < 10:
                print(f"  警告: 缺陷 {depth}mm (x={kp}mm) 附近找不到数据")
                continue

            seg = bz_ac[mask]
            pos_seg = self.pos[mask]

            # 正峰和负峰
            pos_peak_idx = np.argmax(seg)
            neg_peak_idx = np.argmin(seg)

            pos_peak = seg[pos_peak_idx]
            neg_peak = seg[neg_peak_idx]
            pp = pos_peak - neg_peak

            # 峰间距
            peak_dist = abs(pos_seg[pos_peak_idx] - pos_seg[neg_peak_idx])

            # 信号宽度 (半高宽)
            half_height = pp / 2
            above_half = np.abs(seg) > half_height
            width = (pos_seg[above_half].max() - pos_seg[above_half].min()) \
                if above_half.sum() > 1 else 0

            # 信号面积
            area = np.trapz(np.abs(seg), pos_seg)

            # 信噪比
            noise = np.std(bz_ac[~mask]) if (~mask).sum() > 10 else 0.001
            snr = pp / noise if noise > 0 else 0

            feat = {
                'defect_id': i + 1,
                'depth_mm': depth,
                'position_mm': kp,
                'pos_peak_V': pos_peak,
                'neg_peak_V': neg_peak,
                'peak_to_peak_V': pp,
                'peak_distance_mm': peak_dist,
                'width_mm': width,
                'area_Vmm': area,
                'SNR': snr,
                'n_samples': mask.sum(),
            }
            self.features.append(feat)
            self.defect_regions.append(mask)

        return self.features

    def summary(self) -> str:
        """生成特征摘要"""
        if not self.features:
            return "未检测到缺陷"

        lines = [
            f"\n{'='*65}",
            "缺陷特征分析结果",
            f"{'='*65}",
            f"{'ID':>3} {'深度':>4} {'位置':>8} {'峰峰值(V)':>10} "
            f"{'正峰(V)':>9} {'负峰(V)':>9} {'峰间距':>7} {'信噪比':>7}",
            "-"*65
        ]

        for d in self.features:
            lines.append(
                f"{d['defect_id']:>3} {d['depth_mm']:>3}mm "
                f"{d['position_mm']:>6.0f}mm "
                f"{d['peak_to_peak_V']:>9.4f} "
                f"{d['pos_peak_V']:>8.4f} "
                f"{d['neg_peak_V']:>8.4f} "
                f"{d['peak_distance_mm']:>5.1f}mm "
                f"{d['SNR']:>6.1f}"
            )

        # 深度趋势
        pps = [d['peak_to_peak_V'] for d in self.features]
        if pps:
            lines.extend([
                "-"*65,
                "深度 → 峰峰值趋势: "
                + " → ".join([f"{d['depth_mm']}mm={p:.4f}V"
                              for d, p in zip(self.features, pps)])
            ])

        return "\n".join(lines)

    def plot_analysis(self, save_path: str = None, channel: int = 5):
        """绘制特征分析图"""
        import matplotlib.pyplot as plt

        bz_ac = self.ac_couple(channel)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 图1: 信号 + 特征标记
        ax = axes[0, 0]
        ax.plot(self.pos, bz_ac, 'b-', lw=0.8, alpha=0.7)
        for d in self.features:
            ax.axvline(x=d['position_mm'], color='r', linestyle='--', alpha=0.5)
            if d['pos_peak_V'] > 0:
                ax.scatter([d['position_mm']], [d['pos_peak_V']],
                          color='red', s=60, zorder=5)
            ax.scatter([d['position_mm']], [d['neg_peak_V']],
                      color='blue', s=60, zorder=5)
            ax.text(d['position_mm'], d['pos_peak_V'],
                    f" {d['depth_mm']}mm", fontsize=9, color='darkred')
        ax.set_title(f'Bz Signal with Defect Markers (Ch{channel})')
        ax.set_xlabel('Position (mm)')
        ax.set_ylabel('Bz AC (V)')
        ax.grid(True, alpha=0.3)

        # 图2: 峰峰值 vs 深度
        ax = axes[0, 1]
        depths = [d['depth_mm'] for d in self.features]
        pps = [d['peak_to_peak_V'] for d in self.features]
        if len(depths) > 1:
            ax.plot(depths, pps, 'ro-', linewidth=2, markersize=8)
            for d in self.features:
                ax.text(d['depth_mm'], d['peak_to_peak_V'],
                        f'  {d["peak_to_peak_V"]:.4f}V', ha='left')
            # 添加拟合线
            z = np.polyfit(depths, pps, 1)
            p = np.poly1d(z)
            x_fit = np.linspace(min(depths), max(depths), 100)
            ax.plot(x_fit, p(x_fit), 'r--', alpha=0.5,
                    label=f'Linear fit: {z[0]:.4f}x+{z[1]:.4f}')
            ax.legend()
        ax.set_title('Bz Peak-to-Peak vs Defect Depth')
        ax.set_xlabel('Depth (mm)')
        ax.set_ylabel('Bz PP (V)')
        ax.grid(True, alpha=0.3)

        # 图3: 多通道对比
        ax = axes[1, 0]
        for ch in [0, 2, 4, 5, 6, 8]:
            bz_ch = self.ac_couple(ch)
            ch_pps = []
            for kp in KNOWN_DEFECT_POSITIONS_MM:
                mask = (self.pos > kp - 25) & (self.pos < kp + 25)
                if mask.sum() > 5:
                    seg = bz_ch[mask]
                    ch_pps.append(seg.max() - seg.min())
                else:
                    ch_pps.append(0)
            if len(ch_pps) == len(depths):
                ax.plot(depths, ch_pps, 'o-', label=f'Ch{ch}',
                        markersize=4, linewidth=1)
        ax.set_title('Multi-channel Peak-to-Peak Comparison')
        ax.set_xlabel('Depth (mm)')
        ax.set_ylabel('Bz PP (V)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 图4: 信噪比
        ax = axes[1, 1]
        snrs = [d['SNR'] for d in self.features]
        if snrs:
            bars = ax.bar([str(d['depth_mm']) for d in self.features], snrs)
            for bar, d in zip(bars, self.features):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                        f'{d["SNR"]:.1f}', ha='center', va='bottom')
            ax.axhline(y=3, color='r', linestyle='--', alpha=0.5,
                       label='SNR=3 (detection limit)')
            ax.axhline(y=10, color='g', linestyle='--', alpha=0.5,
                       label='SNR=10 (reliable)')
            ax.legend()
        ax.set_title('Signal-to-Noise Ratio by Defect')
        ax.set_xlabel('Depth (mm)')
        ax.set_ylabel('SNR')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"  ✅ Feature analysis saved: {save_path}")
        plt.close(fig)
