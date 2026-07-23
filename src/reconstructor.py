"""
MFL-3D-Visualizer 2D 磁场重建模块 (2d-reconstruction)

功能: 将标准 (x, y, Bz) 数据重建为 2D 磁场分布热力图。

流程:
  1. 数据重采样 → 规整的 2D 网格
  2. 可选插值 → 提高空间分辨率
  3. 绘制热力图 → 保存为 PNG
  4. 导出网格数据 → 供下游 3D 建模使用

缺陷位置已知（来自 Fig.4）:
  槽中心 x: -345, -115, +115, +345 mm (在 -575~575 坐标系)
  槽深度:   2, 4, 6, 8 mm
  槽尺寸:   50×2 mm，沿 y=0 中轴线排布
"""

import os
import numpy as np
from pathlib import Path
from scipy import interpolate
import warnings

from src.config import (
    N_CHANNELS, PLATE_LENGTH, PLATE_WIDTH,
    SLOT_CENTERS_X, SLOT_DEPTHS, SLOT_LENGTH
)

# ============ 配置 ============
# Y通道间距 — 基于10个霍尔传感器的物理排列
# 论文未明确给出，默认值后续可标定
Y_CHANNEL_SPACING = 2.5  # mm (中心通道在 y=0)

# 热力图参数
HEATMAP_DPI = 150
HEATMAP_CMAP = 'RdBu_r'  # 红蓝渐变（红正蓝负）
HEATMAP_FIGSIZE = (14, 5)

# 插值分辨率
INTERP_RESOLUTION_X = 500   # X方向插值点数
INTERP_RESOLUTION_Y = 100   # Y方向插值点数


def get_y_positions(channel_spacing: float = Y_CHANNEL_SPACING) -> np.ndarray:
    """
    获取 10 个通道的 Y 方向位置 (mm)。
    中心通道 (ch4, ch5) 在 y≈0。
    """
    return (np.arange(N_CHANNELS) - (N_CHANNELS - 1) / 2) * channel_spacing


def resample_to_grid(x: np.ndarray, y_chan: np.ndarray, bz_grid: np.ndarray,
                     n_x: int = None) -> tuple:
    """
    将非均匀 x 数据重采样到均匀 x 网格。

    参数:
        x: 原始 x 位置 (N,)
        y_chan: 通道 y 位置 (10,)
        bz_grid: Bz 值 (N, 10)
        n_x: 目标 x 网格点数，默认保持原样

    返回:
        X: (n_x,) — 均匀 x 网格
        Y: (10,)  — y 位置
        Z: (n_x, 10) — 重采样后的 Bz
    """
    if n_x is None:
        n_x = len(x)

    # 创建均匀 x 网格
    x_uniform = np.linspace(x.min(), x.max(), n_x)

    # 对每个通道插值（使用 np.interp 替代 scipy，更能处理重复x值）
    Z = np.zeros((n_x, N_CHANNELS))
    for c in range(N_CHANNELS):
        valid = ~np.isnan(bz_grid[:, c])
        if valid.sum() > 1:
            # 先去除重复的 x 值（保留第一个）
            _, unique_idx = np.unique(x[valid], return_index=True)
            unique_idx.sort()
            x_u = x[valid][unique_idx]
            z_u = bz_grid[valid, c][unique_idx]
            Z[:, c] = np.interp(x_uniform, x_u, z_u, left=z_u[0], right=z_u[-1])
        else:
            Z[:, c] = np.mean(bz_grid[~np.isnan(bz_grid[:, c])])

    return x_uniform, y_chan, Z


def interpolate_to_full_grid(x: np.ndarray, y_chan: np.ndarray, z: np.ndarray,
                              nx: int = INTERP_RESOLUTION_X,
                              ny: int = INTERP_RESOLUTION_Y
                              ) -> tuple:
    """
    把 10 通道的条带状数据插值到完整的矩形网格。

    参数:
        x: (nx,) — 重采样后的 x 网格
        y_chan: (10,) — 通道 y 位置
        z: (nx, 10) — 重采样后的 Bz
        nx, ny: 输出网格尺寸

    返回:
        X: (ny, nx) — x 坐标网格
        Y: (ny, nx) — y 坐标网格
        Z: (ny, nx) — 插值后的 Bz
    """
    # 构建输入网格
    X_in, Y_in = np.meshgrid(x, y_chan, indexing='ij')
    points = np.column_stack([X_in.ravel(), Y_in.ravel()])
    values = z.ravel()

    # 构建输出网格
    y_min, y_max = y_chan.min(), y_chan.max()
    # 稍微扩展一点边界
    y_margin = (y_max - y_min) * 0.1
    y_out = np.linspace(y_min - y_margin, y_max + y_margin, ny)
    x_out = np.linspace(x.min(), x.max(), nx)
    X_out, Y_out = np.meshgrid(x_out, y_out, indexing='ij')

    # 插值
    try:
        Z_out = interpolate.griddata(points, values, (X_out, Y_out),
                                     method='cubic', fill_value=0)
    except Exception:
        # 降级为线性插值
        Z_out = interpolate.griddata(points, values, (X_out, Y_out),
                                     method='linear', fill_value=0)

    return X_out.T, Y_out.T, Z_out.T  # 转回 (ny, nx)


def add_defect_markers(ax, y_min: float, y_max: float):
    """
    在热力图上标记已知缺陷位置和深度。
    """
    from matplotlib.patches import Rectangle

    # 4个槽的位置（在 -575~575 坐标系）
    for cx, depth in zip(SLOT_CENTERS_X, SLOT_DEPTHS):
        rect = Rectangle(
            (cx - SLOT_LENGTH/2, y_min),
            SLOT_LENGTH, y_max - y_min,
            linewidth=1.5, edgecolor='lime',
            facecolor='none', linestyle='--', alpha=0.7
        )
        ax.add_patch(rect)
        ax.text(cx, y_max - (y_max - y_min) * 0.05,
                f'{depth}mm', ha='center', va='top',
                color='lime', fontsize=8, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2',
                          facecolor='black', alpha=0.6))


def plot_heatmap(x, y, z, title: str,
                 save_path: str = None,
                 show_defects: bool = True,
                 vmin: float = None, vmax: float = None):
    """
    绘制 2D Bz 热力图。

    参数:
        x: (nx,) — x 位置
        y: (ny,) — y 位置
        z: (ny, nx) — Bz 值
        title: 图标题
        save_path: 保存路径 (None=不保存)
        show_defects: 是否标记缺陷位置
        vmin, vmax: 颜色范围
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    fig, ax = plt.subplots(1, 1, figsize=HEATMAP_FIGSIZE)

    # 自动确定颜色范围（对称）
    abs_max = max(abs(z.min()), abs(z.max())) if vmin is None else max(abs(vmin), abs(vmax))
    norm = TwoSlopeNorm(vmin=-abs_max, vcenter=0, vmax=abs_max)

    im = ax.pcolormesh(x, y, z, cmap=HEATMAP_CMAP, norm=norm,
                        shading='auto')

    if show_defects:
        add_defect_markers(ax, y.min(), y.max())

    # 标记4个缺陷中心的x位置
    for cx in SLOT_CENTERS_X:
        ax.axvline(x=cx, color='gray', linestyle=':', alpha=0.3)

    ax.set_xlabel('X position (mm)')
    ax.set_ylabel('Y position (mm)')
    ax.set_title(title, fontsize=12)
    ax.set_aspect('equal')

    # 颜色条
    cbar = fig.colorbar(im, ax=ax, label='Bz (V)', shrink=0.8)
    cbar.ax.tick_params(labelsize=8)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=HEATMAP_DPI, bbox_inches='tight')
        print(f"  ✅ 热力图已保存: {save_path}")

    plt.close(fig)


def plot_defect_profiles(x, z, title: str, save_path: str = None):
    """
    绘制中心线 Bz 剖面图（一维），方便看峰峰值和峰间距。
    这是论文中使用的主要分析方法。
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 4))

    # 中心通道（索引 4 或 5）
    center_idx = N_CHANNELS // 2
    ax.plot(x, z[:, center_idx], 'b-', linewidth=1.2, label=f'Ch{center_idx} (中心)')

    # 标记缺陷位置
    for cx, depth in zip(SLOT_CENTERS_X, SLOT_DEPTHS):
        ax.axvline(x=cx, color='r', linestyle='--', alpha=0.5)
        ax.text(cx, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else z[:, center_idx].max(),
                f'{depth}mm', ha='center', fontsize=9, color='r')

    ax.set_xlabel('X 位置 (mm)')
    ax.set_ylabel('Bz (V)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  ✅ 剖面图已保存: {save_path}")

    plt.close(fig)


class Reconstructor:
    """
    2D 磁场重建器。

    用法:
        rec = Reconstructor()
        rec.load_data(dataset, file_idx=1)
        rec.reconstruct()
        rec.plot_heatmap('output/figures/heatmap.png')
    """

    def __init__(self, channel_spacing: float = Y_CHANNEL_SPACING):
        self.channel_spacing = channel_spacing
        self.x = None          # 重采样后的 x (nx,)
        self.y = None          # 重采样后的 y (10,)
        self.z = None          # 重采样后的 Bz (nx, 10)
        self.x_full = None     # 插值后的 x (nx_full,)
        self.y_full = None     # 插值后的 y (ny_full,)
        self.z_full = None     # 插值后的 Bz (ny_full, nx_full)
        self.file_idx = None
        self.vel_comp = True

    def load_data(self, dataset, file_idx: int,
                  vel_comp: bool = True,
                  n_x: int = None,
                  remove_baseline: bool = True):
        """
        从 MFLDataset 加载数据。

        参数:
            dataset: MFLDataset 实例（需已调用 load()）
            file_idx: 文件编号 1-6
            vel_comp: 是否速度补偿
            n_x: x方向重采样点数
            remove_baseline: 是否减去Bz基线（只看交流信号）
        """
        self.file_idx = file_idx
        self.vel_comp = vel_comp
        x, y_chan, bz = dataset.get_xyz_grid(
            file_idx, self.channel_spacing, vel_comp
        )

        # 减去基线：取前500点均值作为基线
        if remove_baseline:
            baseline = np.mean(bz[:min(500, len(bz))], axis=0)
            bz = bz - baseline[None, :]
            self.baseline_removed = True
        else:
            self.baseline_removed = False

        self.y = get_y_positions(self.channel_spacing)
        self.x, self.y, self.z = resample_to_grid(x, y_chan, bz, n_x)
        print(f"  加载: 文件{file_idx}, {len(self.x)}×{len(self.y)} 网格"
              f" Bz=[{self.z.min():.4f}, {self.z.max():.4f}]")
        print(f"  (基线{'已' if self.baseline_removed else '未'}移除)")

    def reconstruct(self, nx: int = INTERP_RESOLUTION_X,
                    ny: int = INTERP_RESOLUTION_Y):
        """
        执行 2D 重建 → 插值到完整网格。
        """
        self.x_full, self.y_full, self.z_full = interpolate_to_full_grid(
            self.x, self.y, self.z, nx, ny
        )
        print(f"  重建: {nx}×{ny} 网格 (x={self.x_full.shape[0]}×y={self.y_full.shape[1]})")

    def plot_heatmap(self, save_path: str = None, title: str = None):
        """绘制热力图"""
        if self.z_full is None:
            self.reconstruct()

        if title is None:
            comp = "速度补偿" if self.vel_comp else "原始"
            title = f"Bz 分布 — 文件{self.file_idx} ({comp})"

        plot_heatmap(
            self.x_full[0, :] if self.x_full.ndim > 1 else self.x_full,
            self.y_full[:, 0] if self.y_full.ndim > 1 else self.y_full,
            self.z_full,
            title=title,
            save_path=save_path
        )

    def plot_profile(self, save_path: str = None, title: str = None):
        """绘制中心通道剖面图"""
        if title is None:
            comp = "速度补偿" if self.vel_comp else "原始"
            title = f"Bz 中心线剖面 — 文件{self.file_idx} ({comp})"

        plot_defect_profiles(self.x, self.z, title=title, save_path=save_path)

    def export_grid(self, save_path: str):
        """导出重建后的网格数据为 NPZ 格式（供下游使用）"""
        np.savez(save_path,
                 x=self.x_full, y=self.y_full, z=self.z_full,
                 x_1d=self.x, y_1d=self.y, z_2d=self.z,
                 file_idx=self.file_idx,
                 vel_comp=self.vel_comp)
        print(f"  ✅ 网格数据已导出: {save_path}")
