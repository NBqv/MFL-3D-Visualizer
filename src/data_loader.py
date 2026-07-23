"""
MFL-3D-Visualizer 数据加载模块 (data-ingestion)

读取 MOST Wiedzy 远侧缺陷 MFL 数据集，解析为标准内部格式 (x, y, Bz)。

31列原始格式:
  1-10: Bx (切向分量, V)
  11-20: Bz1 (法向分量, V)
  21-30: 梯度 (Bz1-Bz2, V)
  31:    编码器输出 (用于速度和位移计算)
"""

import numpy as np
import os
from pathlib import Path

from src.config import (
    DATA_DIR, DATA_FILES, SAMPLING_FREQ, ENCODER_STEP_MM,
    N_CHANNELS, TOTAL_SAMPLES,
    COL_BX_START, COL_BZ_START, COL_GRADIENT_START, COL_ENCODER,
    PLATE_LENGTH
)

# ============ 配置 ============
Y_CHANNEL_SPACING = 5.0       # 10通道间Y间距 (mm)，待标定


def load_raw_file(filepath: str) -> np.ndarray:
    """加载单个TXT，返回 (N, 31) 数组"""
    filepath = str(filepath)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"文件不存在: {filepath}")
    data = np.loadtxt(filepath, delimiter='\t', dtype=np.float64)
    if data.shape[1] != 31:
        raise ValueError(f"期望31列，实际{data.shape[1]}列: {filepath}")
    if data.shape[0] != TOTAL_SAMPLES:
        raise ValueError(f"期望{TOTAL_SAMPLES}行，实际{data.shape[0]}行")
    return data


def split_channels(data: np.ndarray) -> dict:
    """拆分31列 → (Bx, Bz1, gradient, encoder)"""
    return {
        'Bx':       data[:, COL_BX_START:COL_BX_START + N_CHANNELS],
        'Bz1':      data[:, COL_BZ_START:COL_BZ_START + N_CHANNELS],
        'gradient': data[:, COL_GRADIENT_START:COL_GRADIENT_START + N_CHANNELS],
        'encoder':  data[:, COL_ENCODER],
    }


def estimate_position(encoder: np.ndarray) -> np.ndarray:
    """
    从编码器估计扫描位置。

    编码器值在 ~0.2 ↔ ~5.4 之间振荡（计数器回绕）。
    正向移动累积 ≈ 9292 步 × 0.115mm = 1068mm（接近板长1150mm）。

    策略:
      1. 检测回绕并移除 → 得到净累积步数
      2. 累积绝对值 → 总行程
      3. 归一化到板长

    返回:
        position_mm: shape (N,)，从0开始 (mm)
    """
    N = len(encoder)
    diffs = np.diff(encoder, prepend=encoder[0])

    # 移除回绕 (|diff| > 0.5)
    clean = diffs.copy()
    np.abs(clean, out=clean)
    below_thresh = clean < 0.5
    clean = np.where(below_thresh, diffs, 0)

    # 累积绝对值 = 总行程
    travel_mm = np.cumsum(np.abs(clean)) * ENCODER_STEP_MM

    # 归一化: 假设最大行程 = 板长 + 两端余量
    max_travel = travel_mm.max()
    if max_travel < 1:
        # 编码器信号太弱，回退到等间距假设
        pos_mm = np.linspace(0, PLATE_LENGTH, N)
    else:
        # 缩放到板长
        pos_mm = travel_mm / max_travel * PLATE_LENGTH

    return pos_mm


def compute_velocity(position_mm: np.ndarray, fs: float = SAMPLING_FREQ) -> np.ndarray:
    """从位置序列计算速度 (m/s)，含平滑滤波"""
    # 先平滑位置，避免编码器噪声导致的速度尖峰
    from scipy.ndimage import uniform_filter1d
    pos_smooth = uniform_filter1d(position_mm, size=501)
    vel = np.abs(np.gradient(pos_smooth, 1.0 / fs)) / 1000.0
    return vel


def compensate_velocity(bz_signal: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """
    速度补偿: 减去速度引起的基线漂移。
    论文公式: Bz_comp = Bz_raw - 0.446 × v
    系数 0.446 V/(m/s) 来自论文线性拟合 (R²=0.994)。
    """
    return bz_signal - 0.446 * velocity


class MFLDataset:
    """MOST Wiedzy 远侧缺陷 MFL 数据集加载器"""

    def __init__(self, data_dir: str = None):
        self.data_dir = Path(data_dir or DATA_DIR)
        self.raw_data: dict[int, np.ndarray] = {}
        self.channels: dict[int, dict] = {}
        self.position_mm: dict[int, np.ndarray] = {}
        self.velocity_ms: dict[int, np.ndarray] = {}

    def load(self, file_indices: list[int] | None = None):
        """加载指定编号的数据文件"""
        if file_indices is None:
            file_indices = list(range(1, len(DATA_FILES) + 1))

        for idx in file_indices:
            fname = DATA_FILES[idx - 1]
            candidates = [
                self.data_dir / fname,
                Path("D:/磁探伤/MFL_dataset") / fname,
            ]
            fpath = None
            for c in candidates:
                if c.exists():
                    fpath = c
                    break
            if fpath is None:
                raise FileNotFoundError(f"文件 {fname} 未找到")

            print(f"  加载: {fpath.name}")
            raw = load_raw_file(str(fpath))
            ch = split_channels(raw)
            pos = estimate_position(ch['encoder'])
            vel = compute_velocity(pos)

            self.raw_data[idx] = raw
            self.channels[idx] = ch
            self.position_mm[idx] = pos
            self.velocity_ms[idx] = vel

    def get_xyz_grid(self, file_idx: int,
                     y_spacing: float = Y_CHANNEL_SPACING,
                     vel_comp: bool = True
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        获取 (X, Y, Bz_grid)。

        参数:
            file_idx: 文件编号 1-6
            y_spacing: 通道Y间距 (mm)
            vel_comp: 是否进行速度补偿

        返回:
            X: (N,) — x方向位置 (mm)
            Y: (10,) — y方向位置 (mm)
            Bz: (N, 10) — Bz值 (V)
        """
        bz = self.channels[file_idx]['Bz1'].copy()
        if vel_comp:
            vel = self.velocity_ms[file_idx]
            for c in range(N_CHANNELS):
                bz[:, c] = compensate_velocity(bz[:, c], vel)

        y_pos = (np.arange(N_CHANNELS) - N_CHANNELS // 2) * y_spacing
        return self.position_mm[file_idx], y_pos, bz

    def to_standard_format(self, file_idx: int,
                           y_spacing: float = Y_CHANNEL_SPACING,
                           vel_comp: bool = True
                           ) -> np.ndarray:
        """
        输出标准格式 (x, y, Bz) 结构化数组。

        下游模块（2D重建、3D建模）统一使用此格式。
        """
        x, y, grid = self.get_xyz_grid(file_idx, y_spacing, vel_comp)
        n = len(x)
        out = np.zeros(n * N_CHANNELS,
                       dtype=[('x', 'f8'), ('y', 'f8'), ('Bz', 'f8')])
        for ch in range(N_CHANNELS):
            s, e = ch * n, (ch + 1) * n
            out['x'][s:e] = x
            out['y'][s:e] = y[ch]
            out['Bz'][s:e] = grid[:, ch]
        return out

    def summary(self):
        """打印数据集摘要"""
        print(f"\n{'=' * 50}")
        print("MFL 数据集加载摘要")
        print(f"{'=' * 50}")
        for idx in sorted(self.raw_data):
            pos = self.position_mm[idx]
            vel = self.velocity_ms[idx]
            print(f"\n  [文件 {idx}]")
            print(f"    位置: {pos.min():.0f} ~ {pos.max():.0f} mm")
            print(f"    速度: {np.mean(vel):.3f} m/s (max {vel.max():.2f})")


# ============ 测试 ============
if __name__ == "__main__":
    ds = MFLDataset("D:/磁探伤/MFL_dataset")
    ds.load([1, 6])
    ds.summary()

    fmt = ds.to_standard_format(1)
    print(f"\n标准格式: {len(fmt)} 行")
    print("前5行:")
    for i in range(5):
        print(f"  x={fmt[i]['x']:7.1f}  y={fmt[i]['y']:7.1f}  Bz={fmt[i]['Bz']:7.4f}")
