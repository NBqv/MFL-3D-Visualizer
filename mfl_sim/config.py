"""仿真配置 — 所有用户可调参数集中在这里

设计原则:
    - 每个物理概念对应一个 dataclass
    - 所有字段都有合理的默认值
    - 用户只需改关心的字段，其余用默认值
    - 类型标注让 IDE 有自动补全
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# ============================================================
# 1. 钢板几何
# ============================================================

@dataclass
class PlateConfig:
    """钢板的几何尺寸。

    坐标约定 (右手系):
        X → 扫描方向 (钢板长边)
        Y → 传感器阵列排列方向 (钢板宽边)
        Z → 厚度方向 (向上为正)

    钢板顶面在 z = 0，底面在 z = -thickness
    """

    length: float = 200.0
    """mm, X 方向长度 (扫描方向)"""

    width: float = 100.0
    """mm, Y 方向宽度"""

    thickness: float = 10.0
    """mm, Z 方向厚度"""


# ============================================================
# 2. 缺陷定义
# ============================================================

@dataclass
class DefectConfig:
    """钢板上的一个缺陷 (槽/孔/坑)。

    槽的位置在钢板底面 (z = -thickness)，从底面向上挖入。
    槽内部是空气 (μ = μ₀)。
    """

    type: str = "slot"
    """缺陷类型: "slot" (矩形槽) | "hole" (圆柱孔) | "pit" (球形坑)"""

    x_center: float = 100.0
    """mm, 缺陷中心 X 坐标"""

    y_center: float = 0.0
    """mm, 缺陷中心 Y 坐标 (0 = 板宽中心)"""

    length_x: float = 20.0
    """mm, 槽长 (沿 X / 扫描方向) — 仅对 slot 有效"""

    width_y: float = 2.0
    """mm, 槽宽 (沿 Y / 传感器排列方向)"""

    depth: float = 5.0
    """mm, 从底面向上挖入的深度 (必须 < plate.thickness)"""

    diameter: float = 10.0
    """mm, 孔径 — 仅对 hole/pit 有效"""


# ============================================================
# 3. 材料性质
# ============================================================

@dataclass
class MaterialConfig:
    """钢材的磁特性。

    两种方式指定材料:
      1) 内置预设: name="S355" (从内置库加载)
      2) 自定义:   bh_csv="path/to/my_steel.csv" (用户提供 BH 数据)
    """

    name: str = "S355"
    """内置材料名: "S355" | "Q235" | "1018" | "SS400"
       设为 "custom" 时需提供 bh_csv"""

    bh_csv: Optional[str] = None
    """自定义 BH 曲线 CSV 路径。CSV 格式: 两列，H[A/m], B[T]"""

    # 线性近似 (忽略 BH 曲线时使用)
    linear_mu_r: float = 500.0
    """线性近似相对磁导率 — 仅在不使用 BH 曲线时有效"""


# ============================================================
# 4. 外加磁场
# ============================================================

@dataclass
class MagnetizerConfig:
    """外加磁场的配置。

    三种类型:
      - "uniform":  均匀外加场 (最简单，远场 Dirichlet BC)
      - "yoke":     磁轭 (两个磁极在钢板表面)
      - "permanent_magnet": 永磁体 (需指定剩磁和尺寸)
    """

    type: str = "uniform"
    """磁化类型: "uniform" | "yoke" | "permanent_magnet" """

    direction: str = "x"
    """磁场方向: "x" (沿扫描方向) | "y" (横向)"""

    # ---- 均匀场参数 ----
    h_field: float = 30_000.0
    """A/m, 均匀外加磁场强度。30 kA/m ≈ 0.038 T in air"""

    # ---- 磁轭参数 ----
    pole_spacing: float = 80.0
    """mm, 两磁极间距 (仅 yoke 模式)"""

    pole_offset_z: float = 2.0
    """mm, 磁极离板面高度 (仅 yoke 模式)"""

    # ---- 永磁体参数 ----
    pm_br: float = 1.2
    """T, 永磁体剩磁 (如 N35 NdFeB = 1.17-1.21 T)"""

    pm_length: float = 50.0
    """mm, 永磁体长度"""

    pm_width: float = 20.0
    """mm, 永磁体宽度"""

    pm_height: float = 20.0
    """mm, 永磁体高度 (磁化方向)"""


# ============================================================
# 5. 虚拟传感器阵列
# ============================================================

@dataclass
class SensorConfig:
    """虚拟传感器 (Hall 探头) 阵列配置。

    传感器位于 z = lift_off 的高度平面上 (板面以上)。
    扫描方向为 X，传感器沿 Y 方向排列。
    """

    n_channels: int = 10
    """传感器通道数 (Y 方向)"""

    channel_spacing: float = 2.5
    """mm, 相邻通道 Y 间距"""

    lift_off: float = 1.0
    """mm, 传感器离钢板顶面的高度 (Z 方向)"""

    scan_start: Optional[float] = None
    """mm, X 扫描起点 (默认: 0)"""

    scan_end: Optional[float] = None
    """mm, X 扫描终点 (默认: plate.length)"""

    scan_step: float = 0.5
    """mm, X 方向扫描步长 (越小 → 分辨率越高 → 提取越慢)"""

    measure_components: Tuple[str, ...] = ("Bz",)
    """需要提取的 B 场分量: 可选 "Bx", "By", "Bz" 任意组合"""

    def __post_init__(self):
        """验证传感器参数合法性"""
        if self.n_channels < 1:
            raise ValueError(f"n_channels 必须 ≥ 1，当前值: {self.n_channels}")
        if self.channel_spacing <= 0:
            raise ValueError(f"channel_spacing 必须 > 0，当前值: {self.channel_spacing}")
        if self.lift_off < 0:
            raise ValueError(f"lift_off 必须 ≥ 0，当前值: {self.lift_off}")
        if self.scan_step <= 0:
            raise ValueError(f"scan_step 必须 > 0，当前值: {self.scan_step}")
        for comp in self.measure_components:
            if comp not in ("Bx", "By", "Bz"):
                raise ValueError(
                    f"不支持的场分量: '{comp}'，可选: Bx, By, Bz"
                )


# ============================================================
# 6. 网格参数
# ============================================================

@dataclass
class MeshConfig:
    """FEM 网格生成参数。

    网格越密 → 精度越高 → 计算越慢。
    通过调整这些值来权衡精度与速度。
    """

    maxh_steel: float = 2.0
    """mm, 钢板域最大单元边长"""

    maxh_air: float = 10.0
    """mm, 空气域 (远场) 最大单元边长"""

    maxh_defect: float = 0.5
    """mm, 缺陷边界最大单元边长 (加密区)"""

    maxh_sensor: float = 1.0
    """mm, 传感器扫描面最大单元边长"""

    far_field_ratio: float = 5.0
    """空气域尺寸 = far_field_ratio × max(板长, 板宽, 板厚)"""

    order: int = 2
    """Nédélec 单元阶次 (1=线性, 2=二次, 推荐 2)"""

    def __post_init__(self):
        if self.order not in (1, 2, 3):
            raise ValueError(f"order 必须是 1, 2, 或 3，当前值: {self.order}")
        if self.maxh_defect > self.maxh_steel:
            raise ValueError("maxh_defect 应 ≤ maxh_steel (缺陷区网格应更密)")


# ============================================================
# 7. 求解器参数
# ============================================================

@dataclass
class SolverConfig:
    """非线性 FEM 求解器参数。"""

    max_iterations: int = 50
    """Newton 迭代最大步数"""

    tolerance: float = 1e-6
    """相对残差收敛容限"""

    damping: float = 0.7
    """Newton 阻尼系数 (0 < damping ≤ 1)。
       接近 1 → 更快但可能发散
       接近 0 → 更稳但收敛慢"""

    continuation_steps: int = 1
    """H 场 ramp 步数 (>1 时从低场逐步增加，提高收敛性)"""

    verbose: bool = True
    """是否打印 Newton 迭代信息"""

    def __post_init__(self):
        if not (0 < self.damping <= 1):
            raise ValueError(f"damping 必须在 (0, 1] 范围内，当前值: {self.damping}")
        if self.tolerance <= 0:
            raise ValueError(f"tolerance 必须 > 0，当前值: {self.tolerance}")


# ============================================================
# 8. 顶层聚合配置
# ============================================================

@dataclass
class SimulationConfig:
    """仿真总配置 — 聚合所有子配置。

    这是用户使用的唯一入口:

        config = SimulationConfig(
            plate=PlateConfig(length=300),
            defects=[DefectConfig(x_center=150, depth=5)],
            magnetizer=MagnetizerConfig(type="uniform", h_field=40e3),
        )
        result = run_simulation(config)
    """

    plate: PlateConfig = field(default_factory=PlateConfig)
    """钢板几何"""

    defects: List[DefectConfig] = field(default_factory=list)
    """缺陷列表 (空列表 = 无缺陷钢板)"""

    material: MaterialConfig = field(default_factory=MaterialConfig)
    """材料磁特性"""

    magnetizer: MagnetizerConfig = field(default_factory=MagnetizerConfig)
    """外加磁场"""

    sensor: SensorConfig = field(default_factory=SensorConfig)
    """虚拟传感器"""

    mesh: MeshConfig = field(default_factory=MeshConfig)
    """网格参数"""

    solver: SolverConfig = field(default_factory=SolverConfig)
    """求解器参数"""

    def __post_init__(self):
        """全局参数一致性验证"""
        # 如果用户没设 scan_start/end，自动设为板长范围
        if self.sensor.scan_start is None:
            self.sensor.scan_start = 0.0
        if self.sensor.scan_end is None:
            self.sensor.scan_end = self.plate.length

        # 验证缺陷不超出钢板边界
        for i, d in enumerate(self.defects):
            if d.depth >= self.plate.thickness:
                raise ValueError(
                    f"缺陷 #{i}: depth({d.depth}) 必须 < plate.thickness({self.plate.thickness})，"
                    f"否则会打穿钢板"
                )
            half_lx = d.length_x / 2 if d.type == "slot" else d.diameter / 2
            half_wy = d.width_y / 2 if d.type == "slot" else d.diameter / 2
            if not (half_lx <= d.x_center <= self.plate.length - half_lx):
                raise ValueError(
                    f"缺陷 #{i}: X 坐标 {d.x_center} 超出钢板范围 [0, {self.plate.length}]"
                )
            if not (half_wy <= d.y_center + self.plate.width/2 <= self.plate.width - half_wy):
                raise ValueError(
                    f"缺陷 #{i}: Y 坐标 {d.y_center} 超出钢板范围 "
                    f"[{-self.plate.width/2}, {self.plate.width/2}]"
                )
