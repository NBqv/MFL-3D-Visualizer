"""MFL-3D-Visualizer 全局配置文件"""

# ============ 数据集参数（MOST Wiedzy 远侧缺陷） ============
DATA_DIR = "data/far_side"           # 原始数据目录
DATA_FILES = [                       # 6个文件对应6种扫描速度
    "far_30kHz_150kS_1.txt",
    "far_30kHz_150kS_2.txt",
    "far_30kHz_150kS_3.txt",
    "far_30kHz_150kS_4.txt",
    "far_30kHz_150kS_5.txt",
    "far_30kHz_150kS_6.txt",
]

# ============ 采样参数 ============
SAMPLING_FREQ = 30_000               # 采样率 30 kHz
ENCODER_STEP_MM = 0.115              # 编码器每步 = 0.115 mm
TOTAL_SAMPLES = 150_000              # 每个文件的总采样点数
N_CHANNELS = 10                      # 每个信号分量的通道数

# ============ 信号分量列索引 ============
COL_BX_START = 0                     # 列 1-10: Bx
COL_BZ_START = 10                    # 列 11-20: Bz1
COL_GRADIENT_START = 20              # 列 21-30: 梯度
COL_ENCODER = 30                     # 列 31: 编码器

# ============ 钢板参数（来自 Fig.4） ============
PLATE_LENGTH = 1150.0                # X方向 (mm)
PLATE_WIDTH  = 500.0                 # Y方向 (mm)
PLATE_THICK  = 10.0                  # Z方向 (mm)

# ============ 槽参数 ============
SLOT_LENGTH  = 50.0                  # X方向 (mm)
SLOT_WIDTH   = 2.0                   # Y方向 (mm)
SLOT_DEPTHS  = [2, 4, 6, 8]         # 4个槽的深度 (mm)
SLOT_SPACING = 230.0                 # 槽中心间距 (mm)

# 槽中心 X 坐标（自动计算）
import numpy as np
_total_span = (len(SLOT_DEPTHS) - 1) * SLOT_SPACING
_first_cx = (PLATE_LENGTH - _total_span) / 2.0
SLOT_CENTERS_X = [_first_cx + i * SLOT_SPACING - PLATE_LENGTH/2
                   for i in range(len(SLOT_DEPTHS))]

# ============ 扫描参数 ============
Y_CHANNEL_SPACING = None             # 待定：10通道间的Y方向间距
SCAN_STEP_X = None                   # 待定：X方向重采样步长
