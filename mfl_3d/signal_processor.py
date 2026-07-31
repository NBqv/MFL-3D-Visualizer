"""
MFL 3D 可视化工具 — 信号处理模块

功能:
  - 基线校正（Savitzky-Golay 滤波 / 多项式拟合分离趋势）
  - AC 耦合（高通滤波去除 DC）
  - 平滑去噪
  - 速度补偿
  - 差分处理（缺陷 - 参考）
  - SNR 计算

所有函数支持 1D 和 2D 输入（2D 时对每列独立处理）。
"""

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

from mfl_3d.config import (
    BASELINE_WINDOW, BASELINE_ORDER,
    VEL_COMP_COEFF, SMOOTH_WINDOW,
)


# ============================================================
# 基线校正
# ============================================================

def remove_baseline_sg(data, window=None, order=None):
    """
    Savitzky-Golay 滤波分离基线（低频趋势）。

    原理: SG 滤波拟合局部多项式，提取缓慢变化的基线，
         原始信号减去基线 = 缺陷引起的交流分量。

    参数:
        data: (N,) 或 (N, C) — 信号
        window: 窗口点数（奇数），默认 5001
        order: 多项式阶数，默认 3

    返回:
        corrected: 基线校正后的信号（与 data 同形状）
        baseline:  提取的基线
    """
    w = window or BASELINE_WINDOW
    o = order or BASELINE_ORDER

    if w % 2 == 0:
        w += 1

    data = np.asarray(data, dtype=np.float64)
    ndim = data.ndim

    if ndim == 1:
        baseline = signal.savgol_filter(data, w, o)
        corrected = data - baseline
        return corrected, baseline

    elif ndim == 2:
        N, C = data.shape
        baseline = np.zeros_like(data)
        corrected = np.zeros_like(data)
        for c in range(C):
            baseline[:, c] = signal.savgol_filter(data[:, c], w, o)
            corrected[:, c] = data[:, c] - baseline[:, c]
        return corrected, baseline

    else:
        raise ValueError(f"不支持 {ndim} 维数据")


def remove_baseline_mean(data, n_samples=500):
    """
    前 N 点均值作为 DC 偏移，直接减去。

    适用于信号基线本身接近常数的场景。

    参数:
        data: (N,) 或 (N, C)
        n_samples: 用于估算 DC 的前 N 个采样点

    返回:
        corrected, dc_offset
    """
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        offset = data[:n_samples].mean()
        return data - offset, offset
    else:
        offset = data[:n_samples, :].mean(axis=0)
        return data - offset[None, :], offset


# ============================================================
# AC 耦合（高通滤波）
# ============================================================

def ac_couple(data, fs=None, cutoff=None):
    """
    Butterworth 高通滤波去除直流和极低频漂移。

    参数:
        data: (N,) 或 (N, C)
        fs: 采样率 (Hz)，默认 30000
        cutoff: 截止频率 (Hz)，默认 0.015（去除 >1分钟 的趋势）

    返回:
        filtered: 滤波后数据
    """
    fs = fs or 30000.0
    cutoff = cutoff or 0.015
    nyq = fs / 2.0
    Wn = cutoff / nyq
    b, a = signal.butter(4, Wn, 'high')

    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        return signal.filtfilt(b, a, data)
    else:
        out = np.zeros_like(data)
        for c in range(data.shape[1]):
            out[:, c] = signal.filtfilt(b, a, data[:, c])
        return out


# ============================================================
# 平滑
# ============================================================

def smooth(data, window=None):
    """
    均值滤波平滑（保留边缘）。

    参数:
        data: (N,) 或 (N, C)
        window: 窗口大小，默认 200

    返回:
        smoothed
    """
    w = window or SMOOTH_WINDOW
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        return uniform_filter1d(data, size=w)
    else:
        out = np.zeros_like(data)
        for c in range(data.shape[1]):
            out[:, c] = uniform_filter1d(data[:, c], size=w)
        return out


def smooth_savgol(data, window=None, order=None):
    """
    Savitzky-Golay 平滑（保留峰形）。

    参数:
        data: (N,) 或 (N, C)
        window: 窗口点数，默认 51
        order: 多项式阶数，默认 3

    返回:
        smoothed
    """
    w = window or 51
    o = order or 3
    if w % 2 == 0:
        w += 1
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        return signal.savgol_filter(data, w, o)
    else:
        out = np.zeros_like(data)
        for c in range(data.shape[1]):
            out[:, c] = signal.savgol_filter(data[:, c], w, o)
        return out


# ============================================================
# 速度补偿
# ============================================================

def compensate_velocity(bz, velocity, coeff=None):
    """
    速度补偿: 减去速度引起的基线漂移。

    论文公式: Bz_comp = Bz_raw - k × v
    其中 k = 0.446 V/(m/s)，由线性回归得到 (R²=0.994)。

    参数:
        bz: (N,) 或 (N, C) — Bz 原始信号
        velocity: (N,) — 扫描速度 (m/s)
        coeff: 补偿系数，默认 0.446

    返回:
        bz_comp: 速度补偿后的信号
    """
    k = coeff if coeff is not None else VEL_COMP_COEFF
    bz = np.asarray(bz, dtype=np.float64)
    v = np.asarray(velocity, dtype=np.float64)

    if bz.ndim == 1:
        return bz - k * v
    else:
        out = np.zeros_like(bz)
        for c in range(bz.shape[1]):
            out[:, c] = bz[:, c] - k * v
        return out


# ============================================================
# 差分处理
# ============================================================

def compute_differential(defect_data, reference_data):
    """
    缺陷板数据 - 参考板数据。

    对应实验方案中的:
      ΔBz = Bz_defect - Bz_reference

    参数:
        defect_data: (N,) 或 (N, C)
        reference_data: 同形状

    返回:
        delta: 差分信号
    """
    return np.asarray(defect_data) - np.asarray(reference_data)


# ============================================================
# SNR 计算
# ============================================================

def compute_snr(signal_data, noise_region=None, axis=0):
    """
    信号的信噪比估算。

    SNR = (max(signal) - min(signal)) / std(noise)

    参数:
        signal_data: (N,) 或 (N, C)
        noise_region: (slice, int, tuple) — 噪声区域索引，默认前 500 点
        axis: 用于 2D 数据时计算每列 SNR 的轴

    返回:
        snr: float 或 (C,) numpy array
    """
    data = np.asarray(signal_data)
    if noise_region is None:
        noise = data[:500]
    elif isinstance(noise_region, int):
        noise = data[:noise_region]
    else:
        noise = data[noise_region]

    pp = data.max(axis=axis) - data.min(axis=axis)
    sigma = np.std(noise, axis=axis)
    sigma = np.where(sigma < 1e-12, 1e-12, sigma)
    return pp / sigma


# ============================================================
# 批处理器
# ============================================================

class MFLProcessor:
    """
    MFL 信号批处理器。

    将 data_loader 的输出传入，一键完成基线校正等处理。

    用法:
        loader = MFLDataLoader().load_file(1)
        proc = MFLProcessor(loader)
        proc.process()
        x, bz_ac = proc.x, proc.bz_corrected
    """

    def __init__(self, loader):
        """
        参数:
            loader: MFLDataLoader 实例（已调用 load_file）
        """
        self.loader = loader
        self.x = loader.x_pos
        self.y = loader.y_pos
        self.bz_raw = loader.bz_grid
        self.bz_corrected = None
        self.baseline = None
        self.bz_smooth = None
        self.bz_ac = None
        self.snr_per_channel = None

    def process(self, method='sg', smooth_first=True):
        """
        执行全部处理流程:
          1. 基线校正 (SG 滤波)
          2. 平滑去噪
          3. 计算每通道 SNR

        参数:
            method: 'sg' 或 'mean' 或 'ac'
            smooth_first: 是否先平滑再去基线
        """
        print(f"  信号处理: method={method}, 10通道")

        if method == 'sg':
            self.bz_corrected, self.baseline = remove_baseline_sg(self.bz_raw)
        elif method == 'mean':
            self.bz_corrected, self.baseline = remove_baseline_mean(self.bz_raw)
        elif method == 'ac':
            self.bz_corrected = ac_couple(self.bz_raw)
            self.baseline = None
        else:
            raise ValueError(f"未知方法: {method}")

        # 平滑
        self.bz_smooth = smooth_savgol(self.bz_corrected, window=51)

        # SNR
        self.snr_per_channel = compute_snr(self.bz_corrected)

        print(f"    Bz 校正后范围: [{self.bz_corrected.min():.5f}, "
              f"{self.bz_corrected.max():.5f}] V")
        print(f"    通道 SNR: [{', '.join(f'{s:.1f}' for s in self.snr_per_channel)}]")

        return self

    def get_center_profile(self):
        """返回中心通道 (x, bz_corrected)。"""
        center_ch = self.bz_raw.shape[1] // 2
        return self.x, self.bz_corrected[:, center_ch]

    def get_grid(self):
        """返回处理后数据 (x, y, Bz_corrected)。"""
        return self.x, self.y, self.bz_corrected

    def summary(self):
        """打印处理摘要。"""
        if self.bz_corrected is None:
            print("  未处理，请先调用 process()")
            return

        bz = self.bz_corrected
        pp = bz.max(axis=0) - bz.min(axis=0)
        print(f"""
{'='*50}
信号处理摘要
{'='*50}
  方法:     Savitzky-Golay 基线校正
  窗口/阶数: {BASELINE_WINDOW}/{BASELINE_ORDER}
  Bz 校正后: [{bz.min():.5f}, {bz.max():.5f}] V
  各通道峰峰值: {[f'{p:.4f}' for p in pp]}
  平均 SNR:      {np.mean(self.snr_per_channel):.1f}
{'='*50}
""")

    def diagnose_baseline(self, windows=None):
        """
        用多个窗口大小运行基线校正，返回结果供对比。

        参数:
            windows: list[int] — 要测试的 SG 窗口大小

        返回:
            dict: {window_size: {'corrected': array, 'baseline': array, 'snr': array}}
        """
        if windows is None:
            windows = [1001, 5001, 10001, 25001]

        results = {}
        for w in windows:
            if w % 2 == 0:
                w += 1
            corrected, baseline = remove_baseline_sg(self.bz_raw, window=w)
            snr = compute_snr(corrected)
            results[w] = {
                'corrected': corrected,
                'baseline': baseline,
                'snr': snr,
            }
            print(f"  窗口 {w}: 校正后范围 [{corrected.min():.4f}, "
                  f"{corrected.max():.4f}] V, 平均SNR={snr.mean():.1f}")
        return results

    def verify_against_raw(self):
        """
        对比处理前后的关键指标。

        返回:
            dict: {
                'dc_removed': float — DC 偏移量 (V)
                'snr_raw': array — 处理前每通道 SNR
                'snr_corrected': array — 处理后每通道 SNR
                'snr_improvement': array — SNR 提升比例
            }
        """
        snr_raw = compute_snr(self.bz_raw)
        snr_corrected = self.snr_per_channel
        dc_offset = float(self.bz_raw.mean() - self.bz_corrected.mean())

        improvement = np.where(snr_raw > 0, snr_corrected / snr_raw, 1.0)

        return {
            'dc_removed': dc_offset,
            'snr_raw': snr_raw,
            'snr_corrected': snr_corrected,
            'snr_improvement': improvement,
        }


# ============================================================
# 验证脚本
# ============================================================
if __name__ == "__main__":
    import argparse
    from mfl_3d.data_loader import MFLDataLoader
    from mfl_3d.verification import (
        get_verify_dir, load_ground_truth, plot_and_save,
        save_text_report, check_matplotlib,
        map_gt_to_x_axis,
    )

    parser = argparse.ArgumentParser(description='Step-03 信号处理验证')
    parser.add_argument('--file', type=int, default=1,
                        help='数据文件编号 (1-6)，默认 1')
    parser.add_argument('--method', type=str, default='sg',
                        choices=['sg', 'mean', 'ac'],
                        help='基线校正方法，默认 sg')
    args = parser.parse_args()

    file_idx = args.file
    gt = load_ground_truth()
    step = "step03"
    HAS_MPL = check_matplotlib()

    print("=" * 60)
    print(f"STEP-03 信号处理验证 — 文件 {file_idx}")
    print("=" * 60)

    # ---- 加载 + 处理 ----
    loader = MFLDataLoader()
    loader.load_file(file_idx)
    x, y, bz_raw = loader.x_pos, loader.y_pos, loader.bz_grid

    proc = MFLProcessor(loader)
    proc.process(method=args.method)

    xc, bz_cent_corr = proc.get_center_profile()
    _, bz_cent_raw = loader.get_center_profile()

    # 将 GT 位置映射到实际 X 轴
    gt_x = map_gt_to_x_axis(gt['centers_mm'], x)

    from mfl_3d.config import FILE_SPEEDS, BASELINE_WINDOW
    speed_label = FILE_SPEEDS.get(file_idx, f"文件{file_idx}")

    # ================================================================
    # 输出 1: 基线提取验证（中心通道 3 面板）
    # ================================================================
    if HAS_MPL:
        import matplotlib.pyplot as plt

        # 只显示前 10% 和后 10%，避免 150k 点过于密集
        N = len(xc)
        n_show = N // 10
        mask = np.zeros(N, dtype=bool)
        mask[:n_show] = True
        mask[-n_show:] = True
        mask[::20] = True  # 均匀采样

        fig, axes = plt.subplots(3, 1, figsize=(16, 10))

        # --- 面板1: 原始 + 基线 ---
        ax = axes[0]
        ax.plot(xc[mask], bz_cent_raw[mask], color='#3498db', linewidth=0.4,
                alpha=0.7, label='原始 Bz')
        if proc.baseline is not None:
            ch_center = bz_raw.shape[1] // 2
            ax.plot(xc[mask], proc.baseline[mask, ch_center],
                    color='#e74c3c', linewidth=1.5, alpha=0.9,
                    linestyle='--', label='提取的基线')
        ax.set_ylabel('Bz (V)')
        ax.set_title(f'原始信号 + 基线 (SG window={BASELINE_WINDOW})')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        for i, cx in enumerate(gt_x):
            ax.axvline(x=cx, color='#27ae60', linestyle=':', linewidth=1, alpha=0.6)

        # --- 面板2: 校正后 ---
        ax = axes[1]
        ax.plot(xc[mask], bz_cent_corr[mask], color='#2c3e50', linewidth=0.4, alpha=0.7)
        ax.axhline(y=0, color='#95a5a6', linestyle='-', linewidth=0.5)
        ax.set_ylabel('Bz (V)')
        ax.set_title('校正后 Bz（应围绕 0 振荡）')
        ax.grid(True, alpha=0.3)
        for i, (cx, depth) in enumerate(zip(gt_x, gt['depths'])):
            ax.axvline(x=cx, color='#27ae60', linestyle=':', linewidth=1, alpha=0.6)
            ax.annotate(f'{depth}mm', xy=(cx, bz_cent_corr[mask].max() * 0.8),
                         fontsize=8, color='#27ae60', ha='center')

        # --- 面板3: |Bz| + ground truth ---
        ax = axes[2]
        abs_bz = np.abs(bz_cent_corr[mask])
        ax.fill_between(xc[mask], 0, abs_bz, color='#8e44ad', alpha=0.3)
        ax.plot(xc[mask], abs_bz, color='#8e44ad', linewidth=0.6, alpha=0.8)
        ax.set_xlabel('X 位置 (mm)')
        ax.set_ylabel('|Bz| (V)')
        ax.set_title('|Bz| 绝对值（缺陷位置应有明显峰值）')
        ax.grid(True, alpha=0.3)
        for i, (cx, depth) in enumerate(zip(gt_x, gt['depths'])):
            ax.axvline(x=cx, color='#27ae60', linestyle='--', linewidth=1.5, alpha=0.7)
            ax.annotate(f'Slot {i+1} ({depth}mm)', xy=(cx, abs_bz.max() * 0.9),
                         fontsize=8, color='#27ae60', ha='center',
                         fontweight='bold')

        plt.tight_layout()
        plot_and_save(fig, f"01_baseline_extraction_file{file_idx}.png", step)

    # ================================================================
    # 输出 2: 处理前后热力图对比
    # ================================================================
    if HAS_MPL:
        fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
        extent = [x[0], x[-1], y[0], y[-1]]

        # 上图：原始 Bz — 用 plasma（全正值，深紫→亮黄）
        im1 = ax1.imshow(bz_raw.T, aspect='auto', origin='lower', extent=extent,
                          cmap='plasma', interpolation='bilinear',
                          vmin=bz_raw.min(), vmax=bz_raw.max())
        cbar1 = fig2.colorbar(im1, ax=ax1, label='原始 Bz (V)', shrink=0.85)
        ax1.set_title('原始 Bz — 全部偏正，缓慢上扬', fontsize=12)
        ax1.set_xlabel('X (mm)')
        ax1.set_ylabel('Y (mm), 10通道 间距2.5mm')
        for cx in gt_x:
            ax1.axvline(x=cx, color='#2ecc71', linestyle='--', linewidth=1.5, alpha=0.7)

        # 下图：校正后 Bz — 用 coolwarm（正=红，负=蓝，0=白）
        bz_min = proc.bz_corrected.min()
        bz_max = proc.bz_corrected.max()
        bz_abs = max(abs(bz_min), abs(bz_max))
        im2 = ax2.imshow(proc.bz_corrected.T, aspect='auto', origin='lower',
                          extent=extent, cmap='coolwarm', interpolation='bilinear',
                          vmin=-bz_abs, vmax=bz_abs)
        cbar2 = fig2.colorbar(im2, ax=ax2, label='校正后 Bz (V)', shrink=0.85)
        ax2.set_title('校正后 Bz — 围绕 0 振荡，缺陷处红蓝相间', fontsize=12)
        ax2.set_xlabel('X (mm)')
        for cx in gt_x:
            ax2.axvline(x=cx, color='#2ecc71', linestyle='--', linewidth=1.5, alpha=0.7)

        fig2.suptitle(f'信号处理前后对比 — {speed_label}', fontsize=13, fontweight='bold')
        plt.tight_layout()
        plot_and_save(fig2, f"02_before_after_heatmap_file{file_idx}.png", step)

    # ================================================================
    # 输出 3: SNR 报告
    # ================================================================
    verify = proc.verify_against_raw()

    snr_lines = []
    snr_lines.append("Channel SNR Comparison")
    snr_lines.append("-" * 50)
    snr_lines.append(f"{'Ch':>4s}  {'SNR Raw':>10s}  {'SNR Corr':>10s}  "
                     f"{'Improve':>10s}  {'Status':>8s}")
    snr_lines.append("-" * 50)
    for ch in range(10):
        raw_s = verify['snr_raw'][ch]
        corr_s = verify['snr_corrected'][ch]
        imp = verify['snr_improvement'][ch]
        status = "OK" if imp >= 1.0 else "DEGRADED"
        snr_lines.append(
            f"{ch:4d}  {raw_s:10.1f}  {corr_s:10.1f}  "
            f"{imp:10.2f}x  {status:>8s}"
        )
    snr_lines.append("-" * 50)
    mean_imp = float(np.mean(verify['snr_improvement']))
    snr_lines.append(f"Mean SNR: raw={verify['snr_raw'].mean():.1f} → "
                     f"corrected={verify['snr_corrected'].mean():.1f} "
                     f"(×{mean_imp:.2f})")
    snr_lines.append(f"DC removed: {verify['dc_removed']:.4f} V")

    report = f"""SNR REPORT — Step 03 (Signal Processor)
{'='*60}
文件:         far_30kHz_150kS_{file_idx}.txt ({speed_label})
方法:         Savitzky-Golay 基线校正 (window={BASELINE_WINDOW})
Bz 原始范围:  [{bz_raw.min():.4f}, {bz_raw.max():.4f}] V
Bz 校正范围:  [{proc.bz_corrected.min():.5f}, {proc.bz_corrected.max():.5f}] V

{chr(10).join(snr_lines)}

判定标准: 所有通道 SNR 提升 ≥ 1.0x = PASS
          有通道退化 = 需调整处理参数
{'='*60}
"""
    save_text_report(report, f"03_snr_report_file{file_idx}.txt", step)
    print("\n" + report)

    # ================================================================
    # 输出 4: 窗口敏感度分析
    # ================================================================
    if HAS_MPL:
        windows = [1001, 5001, 10001, 25001]
        results = proc.diagnose_baseline(windows=windows)

        n_win = len(windows)
        fig3, axes = plt.subplots(n_win, 1, figsize=(16, 10))

        ch_center = bz_raw.shape[1] // 2
        for idx, w in enumerate(windows):
            ax = axes[idx]
            r = results[w]
            ax.plot(xc[mask], r['corrected'][mask, ch_center],
                    color='#2c3e50', linewidth=0.4, alpha=0.7)
            ax.axhline(y=0, color='#95a5a6', linestyle='-', linewidth=0.5)
            ax.set_ylabel('Bz (V)')
            ax.set_title(f'Window = {w}  |  SNR mean = {r["snr"].mean():.1f}')
            for cx in gt_x:
                ax.axvline(x=cx, color='#27ae60', linestyle=':', linewidth=0.8, alpha=0.5)
            ax.grid(True, alpha=0.3)

        axes[-1].set_xlabel('X 位置 (mm)')
        fig3.suptitle(f'窗口大小敏感度分析 — {speed_label}', fontsize=13,
                       fontweight='bold')
        plt.tight_layout()
        plot_and_save(fig3, f"04_window_sensitivity_file{file_idx}.png", step)

    print(f"\n验证输出目录: {get_verify_dir(step)}")
    print("完成 — 检查基线校正、SNR、窗口敏感度图判断处理是否合理。")
