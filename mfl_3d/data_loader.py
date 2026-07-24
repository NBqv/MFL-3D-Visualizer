"""
MFL 3D 可视化工具 — 通用数据加载模块

支持格式:
  1. Usarek 2019: 31列 TAB 分隔 TXT（10通道 Bx/Bz/梯度 + 编码器）
  2. 未来自定义: 3列 CSV（x, y, Bz）或 2D 网格矩阵

输出统一标准格式: (x, y, Bz_grid) 供下游模块使用。
"""

import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from mfl_3d.config import (
    DATA_DIR, DATA_FILES,
    N_COLUMNS, N_CHANNELS, TOTAL_SAMPLES,
    COL_BX_START, COL_BZ_START, COL_GRAD_START, COL_ENCODER,
    SAMPLING_FREQ, ENCODER_STEP_MM, Y_CHANNEL_SPACING,
    PLATE_LENGTH,
)


def load_raw(filepath):
    """
    加载单个 Usarek 格式 TXT 文件。

    参数:
        filepath: str 或 Path

    返回:
        data: (150000, 31) numpy 数组

    异常:
        FileNotFoundError: 文件不存在
        ValueError: 列数或行数不匹配
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"文件不存在: {filepath}")

    data = np.loadtxt(str(filepath), delimiter='\t', dtype=np.float64)

    if data.ndim == 1:
        raise ValueError(f"数据只有1列，期望 {N_COLUMNS} 列: {filepath}")
    if data.shape[1] != N_COLUMNS:
        raise ValueError(
            f"列数不匹配: 期望 {N_COLUMNS}，实际 {data.shape[1]}: {filepath}"
        )
    if data.shape[0] != TOTAL_SAMPLES:
        raise ValueError(
            f"行数不匹配: 期望 {TOTAL_SAMPLES}，实际 {data.shape[0]}: {filepath}"
        )
    return data


def split_channels(data):
    """
    将 31 列原始数据拆分为各信号分量。

    参数:
        data: (N, 31)

    返回:
        dict: {
            'Bx':       (N, 10) — 切向分量
            'Bz':       (N, 10) — 法向分量
            'gradient': (N, 10) — 梯度
            'encoder':  (N,)    — 编码器
        }
    """
    return {
        'Bx':       data[:, COL_BX_START : COL_BX_START + N_CHANNELS],
        'Bz':       data[:, COL_BZ_START : COL_BZ_START + N_CHANNELS],
        'gradient': data[:, COL_GRAD_START : COL_GRAD_START + N_CHANNELS],
        'encoder':  data[:, COL_ENCODER],
    }


def estimate_position_uniform(n_samples=None):
    """
    基于均匀采样假设估算 X 位置。

    当编码器不可用时使用此方法:
      N 个采样点 @30kHz = T 秒 @0.23m/s (平均) = 1150mm
      均匀分布映射到钢板长度。

    返回:
        pos_mm: (N,) 0 ~ PLATE_LENGTH (mm)
    """
    N = n_samples if n_samples else TOTAL_SAMPLES
    return np.linspace(0, PLATE_LENGTH, N)


def get_y_positions(spacing=None):
    """
    获取 10 个通道的 Y 坐标。

    中心通道 (4, 5) 对齐 y=0。

    返回:
        y_mm: (10,) 从负到正的 Y 坐标 (mm)
    """
    s = spacing if spacing else Y_CHANNEL_SPACING
    return (np.arange(N_CHANNELS) - (N_CHANNELS - 1) / 2) * s


class MFLDataLoader:
    """
    MFL 数据加载器。

    用法:
        loader = MFLDataLoader()
        loader.load_file(1)                        # 加载文件1
        x, y, bz_grid = loader.get_grid_data()     # 获取标准格式
        info = loader.summary()                    # 查看摘要
    """

    def __init__(self, data_dir=None):
        self.data_dir = Path(data_dir) if data_dir else DATA_DIR
        self.raw = None           # (N, 31)
        self.channels = None      # dict
        self.x_pos = None         # (N,)
        self.y_pos = None         # (10,)
        self.bz_grid = None       # (N, 10)
        self.bx_grid = None       # (N, 10)
        self.current_file = None
        self.current_speed = None

    # ---- 加载 ----

    def load_file(self, file_idx):
        """
        加载指定编号的数据文件 (1~6)。

        参数:
            file_idx: 1-6
        """
        if file_idx < 1 or file_idx > len(DATA_FILES):
            raise ValueError(f"file_idx 必须在 1~{len(DATA_FILES)} 之间")

        fname = DATA_FILES[file_idx - 1]
        fpath = self.data_dir / fname

        print(f"  加载: {fname} ({self.data_dir})")
        self.raw = load_raw(fpath)
        self.channels = split_channels(self.raw)
        self.current_file = file_idx
        self.current_speed = f"文件 {file_idx}"

        # 估算 X 位置
        self.x_pos = estimate_position_uniform(len(self.raw))
        # 计算 Y 位置
        self.y_pos = get_y_positions()
        # 提取 Bz
        self.bz_grid = self.channels['Bz'].copy()
        self.bx_grid = self.channels['Bx'].copy()

        return self

    def load_custom_grid(self, x, y, bz):
        """
        加载自定义格式数据（用于未来自研装置）。

        参数:
            x: (nx,)  — X 坐标 (mm)
            y: (ny,)  — Y 坐标 (mm)
            bz: (nx, ny) 或 (ny, nx) — Bz 值 (V)

        返回:
            self
        """
        self.x_pos = np.asarray(x, dtype=np.float64)
        self.y_pos = np.asarray(y, dtype=np.float64)
        bz_arr = np.asarray(bz, dtype=np.float64)

        # 确保形状为 (nx, ny)
        if bz_arr.shape[0] == len(self.y_pos) and bz_arr.shape[1] == len(self.x_pos):
            bz_arr = bz_arr.T
        if bz_arr.shape[0] != len(self.x_pos):
            raise ValueError(
                f"Bz 形状 {bz_arr.shape} 与 X={len(self.x_pos)} Y={len(self.y_pos)} 不匹配"
            )

        self.bz_grid = bz_arr
        self.raw = None
        self.channels = None
        self.current_file = "自定义数据"
        self.current_speed = "静态/自定义"

        return self

    # ---- 获取数据 ----

    def get_grid_data(self):
        """返回 (x, y, Bz_grid) 三元组。"""
        if self.x_pos is None or self.bz_grid is None:
            raise RuntimeError("请先调用 load_file() 或 load_custom_grid()")
        return self.x_pos, self.y_pos, self.bz_grid

    def get_center_profile(self, channel=None):
        """返回中心通道 (x, Bz) 用于一维剖面分析。"""
        if channel is None:
            channel = N_CHANNELS // 2 - 1  # ch4 (0-indexed)
        return self.x_pos, self.bz_grid[:, channel]

    def get_all_profiles(self):
        """返回 (x, dict[ch_num -> Bz])。"""
        return self.x_pos, {ch: self.bz_grid[:, ch] for ch in range(N_CHANNELS)}

    # ---- 摘要 ----

    def summary(self):
        """打印数据摘要。"""
        x = self.x_pos
        bz = self.bz_grid
        print(f"""
{'='*50}
MFL 数据加载摘要
{'='*50}
  文件:  {self.current_file} ({self.current_speed})
  点数:  {len(x)}
  X 范围: {x.min():.0f} ~ {x.max():.0f} mm
  Y 通道: {len(self.y_pos)} 个, 间距 {Y_CHANNEL_SPACING} mm
  Bz 范围: {bz.min():.4f} ~ {bz.max():.4f} V
  Bz 均值: {bz.mean():.4f} V
{'='*50}
""")
        return self


# ============================================================
# 自测
# ============================================================
if __name__ == "__main__":
    loader = MFLDataLoader()
    loader.load_file(1)
    loader.summary()

    x, y, bz = loader.get_grid_data()
    xc, bz_center = loader.get_center_profile()
    print(f"  中心通道 Bz: min={bz_center.min():.4f} max={bz_center.max():.4f}")
    print(f"  数据形状: {bz.shape}")
