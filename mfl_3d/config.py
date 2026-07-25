"""
MFL 3D 可视化工具 — 全局配置

所有可调参数集中在此文件，其他模块 import 使用。
"""

import os
from pathlib import Path

# ============================================================
# 项目路径
# ============================================================
PROJECT_DIR = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = PROJECT_DIR / "MFL_dataset"
OUTPUT_DIR = PROJECT_DIR / "mfl_3d" / "output"

# ============================================================
# 数据文件（Usarek 2019 数据集）
# ============================================================
DATA_FILES = [
    "far_30kHz_150kS_1.txt",
    "far_30kHz_150kS_2.txt",
    "far_30kHz_150kS_3.txt",
    "far_30kHz_150kS_4.txt",
    "far_30kHz_150kS_5.txt",
    "far_30kHz_150kS_6.txt",
]

# ============================================================
# 原始数据列格式（31列 TAB 分隔）
# ============================================================
N_COLUMNS = 31
N_CHANNELS = 10                    # 霍尔传感器通道数

COL_BX_START = 0                   # 列 0-9:   Bx 切向分量 (V)
COL_BZ_START = 10                  # 列 10-19: Bz 法向分量 (V)
COL_GRAD_START = 20                # 列 20-29: 梯度信号 (V)
COL_ENCODER = 30                   # 列 30:    编码器

SAMPLING_FREQ = 30_000             # 采样率 30 kHz
TOTAL_SAMPLES = 150_000            # 每文件总采样点
ENCODER_STEP_MM = 0.115            # 编码器每步 = 0.115 mm
Y_CHANNEL_SPACING = 2.5            # 10 通道 Y 方向间距 (mm)

# 扫描速度 → 文件名映射
FILE_SPEEDS = {
    1: "v=0.1 m/s",
    2: "v=0.5 m/s",
    3: "v=1.0 m/s",
    4: "v=1.5 m/s",
    5: "v=2.0 m/s",
    6: "v=2.3 m/s",
}

# ============================================================
# 钢板参数（Usarek 2019 — S355 钢）
# ============================================================
PLATE_LENGTH = 1150.0              # X 方向 (mm)
PLATE_WIDTH = 500.0                # Y 方向 (mm)
PLATE_THICKNESS = 10.0             # Z 方向 (mm)

# ============================================================
# 缺陷参数（4个矩形槽，从钢板背面加工）
# ============================================================
SLOT_LENGTH = 50.0                 # X 方向 (mm)
SLOT_WIDTH = 2.0                   # Y 方向 (mm)
SLOT_DEPTHS = [2, 4, 6, 8]        # 从背面算起的深度 (mm)
SLOT_SPACING = 230.0               # 相邻槽中心距 (mm)

# 槽中心在 0~1150 坐标系下的位置
SLOT_CENTERS_MM = [230.0, 460.0, 690.0, 920.0]

# 转为以钢板中心为原点的坐标系 (-575 ~ 575)
CENTER = PLATE_LENGTH / 2.0
SLOT_CENTERS_CENTERED = [c - CENTER for c in SLOT_CENTERS_MM]

# ============================================================
# 信号处理参数
# ============================================================
BASELINE_WINDOW = 5001             # Savitzky-Golay 窗口（奇数）
BASELINE_ORDER = 3                 # 多项式阶数
VEL_COMP_COEFF = 0.446             # 速度补偿系数 V/(m/s), R²=0.994
SMOOTH_WINDOW = 200                # |Bz| 平滑窗口

# ============================================================
# Blender 3D 可视化参数
# ============================================================
BZ_Z_SCALE = 100.0                 # Bz(V) → 高度(mm) 放大倍数
PLATE_ALPHA = 0.25                 # 钢板透明度
COLORMAP_NAME = "RdBu_r"           # 红=正峰 蓝=负峰
RENDER_RES = (1920, 1080)          # 渲染分辨率
RENDER_SAMPLES = 512               # Cycles 采样数
RENDER_ENGINE = "CYCLES"

# 默认多视角 (名称, 相机位置)
DEFAULT_VIEWS = [
    ("overview",  (700, -500, 500)),
    ("top_down",  (0, 0, 900)),
    ("front",     (900, 0, 0)),
    ("side",      (0, 900, 0)),
    ("bottom_up", (0, -600, -100)),
]

# ============================================================
# 未来自研装置（Q235 钢 160×80×8mm, 51×51 网格）
# ============================================================
FUTURE = {
    "plate_length": 160.0,
    "plate_width": 80.0,
    "plate_thickness": 8.0,
    "scan_points": 51,
    "scan_step": 1.0,
    "lift_off": 1.0,
}

# ============================================================
# 验证参数
# ============================================================
VERIFY_DIR = OUTPUT_DIR / "verify"           # 验证输出目录

# 编码器位置估算
ENCODER_JUMP_THRESHOLD = -1.0                # 编码器重置跳变阈值
USE_ENCODER_POSITION = True                  # 是否使用编码器推算位置

# Ground truth 容忍度
GT_POSITION_TOLERANCE_MM = 50.0              # 检测位置 vs 真实位置容忍度

# ============================================================
# 初始化
# ============================================================
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(VERIFY_DIR, exist_ok=True)
