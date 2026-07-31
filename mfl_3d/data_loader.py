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
    USE_ENCODER_POSITION,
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


def estimate_position_from_encoder(encoder_signal, step_mm=None, jump_threshold=None):
    """
    从编码器信号估算真实 X 位置（含解包处理）。

    编码器在扫描过程中递增计数，到达上限后重置归零。
    通过检测大幅负跳变，累积补偿量，获得单调递增的真实位置。

    参数:
        encoder_signal: (N,) 原始编码器信号（列30）
        step_mm:        每编码器单位对应 mm，默认 0.115
        jump_threshold: 跳变检测阈值，默认 -1.0

    返回:
        pos_mm: (N,) 绝对位置 (mm)
    """
    from mfl_3d.verification import unwrap_encoder, encoder_to_position_mm

    s = step_mm if step_mm else ENCODER_STEP_MM
    jt = jump_threshold if jump_threshold is not None else -1.0
    unwrapped = unwrap_encoder(encoder_signal, jump_threshold=jt)
    return encoder_to_position_mm(unwrapped, step_mm=s)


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
        self.x_pos = None         # (N,) 主位置（默认用编码器，回退到均匀）
        self.x_pos_uniform = None # (N,) 均匀位置（供对比）
        self.x_pos_encoder = None # (N,) 编码器位置（可能为 None）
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

        # 估算 X 位置：均匀 + 编码器 两种方法
        self.x_pos_uniform = estimate_position_uniform(len(self.raw))
        self.y_pos = get_y_positions()

        # 尝试编码器位置
        if USE_ENCODER_POSITION and 'encoder' in self.channels:
            try:
                self.x_pos_encoder = estimate_position_from_encoder(
                    self.channels['encoder']
                )
                print(f"  编码器位置范围: {self.x_pos_encoder.min():.0f} ~ "
                      f"{self.x_pos_encoder.max():.0f} mm")
            except Exception as e:
                print(f"  [警告] 编码器位置估算失败: {e}")
                self.x_pos_encoder = None
        else:
            self.x_pos_encoder = None

        # 主位置默认用编码器，回退到均匀
        self.x_pos = (self.x_pos_encoder if self.x_pos_encoder is not None
                      else self.x_pos_uniform)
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
# 验证脚本
# ============================================================
if __name__ == "__main__":
    import argparse
    from mfl_3d.verification import (
        get_verify_dir, load_ground_truth, plot_and_save,
        save_text_report, check_matplotlib, encoder_stats,
        map_gt_to_x_axis,
    )

    parser = argparse.ArgumentParser(description='Step-02 数据加载验证')
    parser.add_argument('--file', type=int, default=1,
                        help='数据文件编号 (1-6)，默认 1')
    args = parser.parse_args()

    file_idx = args.file
    gt = load_ground_truth()
    step = "step02"
    HAS_MPL = check_matplotlib()

    print("=" * 60)
    print(f"STEP-02 数据加载验证 — 文件 {file_idx}")
    print("=" * 60)

    # ---- 加载 ----
    loader = MFLDataLoader()
    loader.load_file(file_idx)
    loader.summary()

    x, y, bz = loader.get_grid_data()
    xc, bz_center = loader.get_center_profile()

    # 将 GT 位置从 0~1150mm 坐标系映射到实际 X 轴
    gt_x = map_gt_to_x_axis(gt['centers_mm'], x)

    speed_label = f"文件{file_idx}"
    from mfl_3d.config import FILE_SPEEDS
    if file_idx in FILE_SPEEDS:
        speed_label = FILE_SPEEDS[file_idx]

    # ================================================================
    # 输出 1: Bz 原始热力图 + ground truth 标记
    # ================================================================
    if HAS_MPL:
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 9),
                                        gridspec_kw={'height_ratios': [3, 1]})

        # --- 上图: 10通道 Bz 热力图 ---
        extent = [x[0], x[-1], y[0], y[-1]]
        im = ax1.imshow(bz.T, aspect='auto', origin='lower', extent=extent,
                         cmap='plasma', interpolation='bilinear')
        cbar = fig.colorbar(im, ax=ax1, label='Bz (V)', shrink=0.92)
        ax1.set_ylabel('Y 位置 (mm)')
        ax1.set_title(f'原始 Bz 热力图 (10通道) — {speed_label} | '
                       f'虚线 = Ground Truth 缺陷位置', fontsize=12)

        # Ground truth 竖虚线 + 标注
        colors_gt = ['#2ecc71', '#27ae60', '#1abc9c', '#16a085']
        for i, (cx, depth) in enumerate(zip(gt_x, gt['depths'])):
            color = colors_gt[i % len(colors_gt)]
            ax1.axvline(x=cx, color=color, linestyle='--', linewidth=2, alpha=0.8)
            ax1.annotate(f'Slot {i+1}\n{depth}mm',
                         xy=(cx, y[-1]), xytext=(0, 12),
                         textcoords='offset points', fontsize=9,
                         color=color, fontweight='bold',
                         ha='center', va='bottom')
            # 也标宽度范围
            ax1.axvspan(cx - gt['length_mm']/2, cx + gt['length_mm']/2,
                         alpha=0.08, color=color)

        # --- 下图: 中心通道一维剖面 ---
        ax2.plot(xc, bz_center, color='#2c3e50', linewidth=0.5, alpha=0.8)
        ax2.set_xlabel('X 位置 (mm)')
        ax2.set_ylabel('Bz (V)')
        ax2.set_title(f'中心通道 (ch4) Bz 剖面')
        for i, (cx, depth) in enumerate(zip(gt_x, gt['depths'])):
            color = colors_gt[i % len(colors_gt)]
            ax2.axvline(x=cx, color=color, linestyle='--', linewidth=1.5, alpha=0.8)
            ax2.annotate(f'{depth}mm', xy=(cx, bz_center.max()),
                         fontsize=8, color=color, ha='center',
                         xytext=(0, -15), textcoords='offset points')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        fname = f"01_raw_bz_heatmap_file{file_idx}.png"
        plot_and_save(fig, fname, step)
    else:
        print("  [跳过] matplotlib 未安装，不生成热力图")

    # ================================================================
    # 输出 2: 位置估算对比图
    # ================================================================
    if HAS_MPL:
        fig2, axes = plt.subplots(2, 1, figsize=(16, 8))

        # --- 上图: 均匀位置 ---
        x_uni = loader.x_pos_uniform
        gt_uni = map_gt_to_x_axis(gt['centers_mm'], x_uni)
        ax = axes[0]
        ax.plot(x_uni, bz_center, color='#3498db', linewidth=0.5, alpha=0.8)
        ax.set_ylabel('Bz (V)')
        ax.set_title('均匀位置估算 (150k samples → 0~1150mm)', fontsize=11)
        for i, (cx, depth) in enumerate(zip(gt_uni, gt['depths'])):
            ax.axvline(x=cx, color='#e74c3c', linestyle='--', linewidth=1.5, alpha=0.7)
            ax.annotate(f'Slot {i+1} ({depth}mm)', xy=(cx, bz_center.max()*0.85),
                         fontsize=8, color='#e74c3c', ha='center')
        ax.grid(True, alpha=0.3)

        # --- 下图: 编码器位置 ---
        if loader.x_pos_encoder is not None:
            x_enc = loader.x_pos_encoder
            gt_enc = map_gt_to_x_axis(gt['centers_mm'], x_enc)
            ax = axes[1]
            ax.plot(x_enc, bz_center, color='#e67e22', linewidth=0.5, alpha=0.8)
            ax.set_xlabel('X 位置 (mm)')
            ax.set_ylabel('Bz (V)')
            ax.set_title('编码器位置估算 (解包 → mm)', fontsize=11)
            for i, (cx, depth) in enumerate(zip(gt_enc, gt['depths'])):
                ax.axvline(x=cx, color='#e74c3c', linestyle='--', linewidth=1.5, alpha=0.7)
                ax.annotate(f'Slot {i+1} ({depth}mm)', xy=(cx, bz_center.max()*0.85),
                             fontsize=8, color='#e74c3c', ha='center')
            ax.grid(True, alpha=0.3)
        else:
            axes[1].text(0.5, 0.5, '编码器位置不可用',
                         ha='center', va='center', fontsize=14)
            axes[1].set_title('编码器位置 — 不可用')

        plt.tight_layout()
        fname2 = f"02_position_comparison_file{file_idx}.png"
        plot_and_save(fig2, fname2, step)

    # ================================================================
    # 输出 3: 加载报告
    # ================================================================
    enc_raw = loader.channels.get('encoder', None)
    enc_info = ""
    if enc_raw is not None and loader.x_pos_encoder is not None:
        from mfl_3d.verification import encoder_stats as enc_stat_fn
        estats = enc_stat_fn(enc_raw, loader.x_pos_encoder / ENCODER_STEP_MM)
        enc_info = f"""
编码器统计:
  原始范围:      {estats['raw_min']:.2f} ~ {estats['raw_max']:.2f}
  重置次数:      {estats['n_resets']}
  总行程:        {estats['total_travel_mm']:.0f} mm
  解包后范围:    {estats['unwrapped_range'][0]:.0f} ~ {estats['unwrapped_range'][1]:.0f} mm
"""

    # 每通道 Bz 统计
    ch_stats = []
    for ch in range(N_CHANNELS):
        ch_bz = bz[:, ch]
        ch_stats.append(
            f"  ch{ch}:  min={ch_bz.min():.4f}  max={ch_bz.max():.4f}  "
            f"mean={ch_bz.mean():.4f}  std={ch_bz.std():.4f}  "
            f"pp={ch_bz.max()-ch_bz.min():.4f}"
        )
    ch_stats_str = '\n'.join(ch_stats)

    nan_count = int(np.isnan(bz).sum())
    inf_count = int(np.isinf(bz).sum())

    report = f"""LOAD REPORT — Step 02 (Data Loader)
{'='*60}
文件:         far_30kHz_150kS_{file_idx}.txt ({speed_label})
维度:         {len(x)} 行 × {N_COLUMNS} 列
Bz 形状:      {bz.shape}
Y 通道数:     {N_CHANNELS}, 间距 {Y_CHANNEL_SPACING} mm

Bz 每通道统计:
{ch_stats_str}

Bz 全局:     min={bz.min():.4f}  max={bz.max():.4f}  mean={bz.mean():.4f}
NaN 计数:    {nan_count}
Inf 计数:    {inf_count}
{enc_info}
Ground Truth (已知):
  缺陷位置 (mm): {gt['centers_mm']}
  缺陷深度 (mm): {gt['depths']}
  槽长 × 宽:    {gt['length_mm']} × {gt['width_mm']} mm
  钢板:          {gt['plate_length']} × {gt['plate_width']} × {gt['plate_thickness']} mm

位置估算方法:
  均匀映射:     {loader.x_pos_uniform[0]:.0f} ~ {loader.x_pos_uniform[-1]:.0f} mm
  编码器:       {'可用' if loader.x_pos_encoder is not None else '不可用'}
  主位置:       {'编码器' if loader.x_pos_encoder is not None else '均匀'}
{'='*60}
"""
    fname3 = f"03_load_report_file{file_idx}.txt"
    save_text_report(report, fname3, step)

    print(report)
    print(f"\n验证输出目录: {get_verify_dir(step)}")
    print("完成 — 请检查以上图片和报告判断数据加载是否正确。")
