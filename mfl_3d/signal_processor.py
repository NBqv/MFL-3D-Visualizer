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


# ============================================================
# 自测
# ============================================================
if __name__ == "__main__":
    from mfl_3d.data_loader import MFLDataLoader

    loader = MFLDataLoader()
    loader.load_file(1)
    loader.summary()

    proc = MFLProcessor(loader)
    proc.process(method='sg')
    proc.summary()

    # 输出中心通道的峰峰值便于确认缺陷可见
    x, bz_c = proc.get_center_profile()
    pp = bz_c.max() - bz_c.min()
    print(f"  中心通道峰峰值: {pp:.5f} V")
