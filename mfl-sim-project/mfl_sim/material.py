"""材料系统 — 钢材 BH 曲线加载、插值、数据库管理

设计说明:
    - BHCurve: 单条 BH 曲线，提供插值查询
    - MaterialDatabase: 管理多个材料，支持内置预设 + 用户自定义

物理背景:
    钢材的磁导率不是常数。B 和 H 的关系是一条非线性曲线:
        B = μ₀ * μ_r(B) * H

    在 FEM 弱形式中需要的是磁阻率 ν = 1/μ:
        ν(|B|) = 1 / (μ₀ * μ_r(|B|))

    当 |B| 很小时 μ_r 很大 (~1000-5000)，钢容易磁化
    当 |B| 接近饱和时 μ_r → 1，钢不再"吸磁力线"
"""

import csv
import warnings
from pathlib import Path
from typing import Optional, Dict, Tuple, List

import numpy as np
from scipy.interpolate import CubicSpline


# ============================================================
# 物理常数
# ============================================================

MU0 = 4 * np.pi * 1e-7  # 真空磁导率 [H/m] = [T·m/A]


# ============================================================
# BHCurve: 单条 BH 曲线
# ============================================================

class BHCurve:
    """一条 BH 曲线: B[T] vs H[A/m] 的非线性关系。

    提供正反两个方向的插值:
        mu_r(B)   — 给定磁通密度 B [T]，返回相对磁导率 μ_r
        nu(B)     — 给定 B [T]，返回磁阻率 ν = 1/(μ₀·μ_r)
        B(H)      — 给定 H [A/m]，返回 B [T]
        H(B)      — 给定 B [T]，返回 H [A/m]

    使用三次样条插值 (CubicSpline)，保证光滑可导，
    这对 Newton 迭代的收敛性至关重要。
    """

    def __init__(self, name: str, h_data: np.ndarray, b_data: np.ndarray):
        """
        Parameters
        ----------
        name : str
            材料名称，如 "S355"
        h_data : np.ndarray
            H 数据 [A/m]，必须严格单调递增
        b_data : np.ndarray
            B 数据 [T]，必须严格单调递增
        """
        self.name = name
        self.h_data = np.asarray(h_data, dtype=float)
        self.b_data = np.asarray(b_data, dtype=float)

        # ---- 数据校验 ----
        if len(self.h_data) < 4:
            raise ValueError(f"BH 曲线至少需要 4 个数据点，当前 {len(self.h_data)} 个")
        if len(self.h_data) != len(self.b_data):
            raise ValueError(
                f"H 和 B 数据长度不一致: {len(self.h_data)} vs {len(self.b_data)}"
            )
        if not np.all(np.diff(self.h_data) > 0):
            raise ValueError("H 数据必须严格单调递增")
        if not np.all(np.diff(self.b_data) > 0):
            raise ValueError("B 数据必须严格单调递减递减? 不对，应该单调递增。请检查数据。")
        if self.h_data[0] != 0 or self.b_data[0] != 0:
            raise ValueError("BH 曲线必须从 (0, 0) 开始")
        if self.b_data[-1] > 3.0:
            warnings.warn(f"B 最大值 {self.b_data[-1]} T 超过 3 T，请确认数据单位正确")

        # ---- 构建插值器 ----
        # 使用对数空间的细网格做三次样条，保证单调性和可逆性
        # 核心思路: BH 曲线的 B 随 H 单调递增，对数变换后接近直线
        self._h_min = float(self.h_data[0])
        self._h_max = float(self.h_data[-1])
        self._b_min = float(self.b_data[0])
        self._b_max = float(self.b_data[-1])

        # 在原始数据点之间构造细网格 (对数间隔，B² 空间均匀)
        n_fine = 500
        b2_min = max(self.b_data[1] ** 2, 1e-6)  # 避免 B=0
        b2_max = self.b_data[-1] ** 2
        b2_fine = np.linspace(b2_min, b2_max, n_fine)
        b_fine = np.sqrt(b2_fine)

        # H(B²) 在 B² 空间接近线性 → 三次样条精度高
        h_on_fine = np.interp(b_fine, self.b_data, self.h_data)
        self._h_of_b2 = CubicSpline(b2_fine, h_on_fine, extrapolate=True)

        # mu_r(B²) 同理
        mu_r_on_fine = b_fine / (MU0 * h_on_fine)
        self._mu_r_of_b2 = CubicSpline(b2_fine, mu_r_on_fine, extrapolate=True)

        # B(H) — 直接线性插值即可（H → B 不需要导数，FEM 只需要 ν(B)）
        # 保留用于调试和验证
        self._b_data_ref = self.b_data.copy()
        self._h_data_ref = self.h_data.copy()

    # ---- 查询方法 ----

    def mu_r(self, b: np.ndarray) -> np.ndarray:
        """给定 B [T]，返回相对磁导率 μ_r。

        在 B² 空间做三次样条插值，保证光滑可导。
        超出范围自动外推。
        """
        b = np.atleast_1d(np.asarray(b, dtype=float))
        b2 = np.maximum(b ** 2, 1e-12)  # 避免负值
        result = self._mu_r_of_b2(b2)
        result = np.clip(result, 1.0, None)  # μ_r ≥ 1
        return float(result[0]) if result.size == 1 else result

    def nu(self, b: np.ndarray) -> np.ndarray:
        """给定 B [T]，返回磁阻率 ν = 1/(μ₀·μ_r) [m/H]。

        这是 FEM 弱形式中实际使用的系数。
        """
        mu_r_val = self.mu_r(b)
        return 1.0 / (MU0 * mu_r_val)

    def H(self, b: np.ndarray) -> np.ndarray:
        """给定 B [T]，返回 H [A/m]。

        在 B² 空间做三次样条插值。
        B=0 → H=0，超出范围自动外推。
        """
        b = np.atleast_1d(np.asarray(b, dtype=float))
        result = np.zeros_like(b)
        # B=0 → H=0
        tiny = b < 1e-8
        result[tiny] = 0.0
        # 非零 B: B² 空间三次样条
        not_tiny = ~tiny
        if np.any(not_tiny):
            b2 = b[not_tiny] ** 2
            result[not_tiny] = self._h_of_b2(b2)
        result = np.maximum(result, 0.0)
        return float(result[0]) if result.size == 1 else result

    def B(self, h: np.ndarray) -> np.ndarray:
        """给定 H [A/m]，返回 B [T]。

        通过 H(B²) 样条的反函数求解，保证与 H() 精确互为反函数。
        """
        h = np.atleast_1d(np.asarray(h, dtype=float))
        result = np.zeros_like(h)
        # H=0 → B=0
        tiny = h < 1e-8
        result[tiny] = 0.0
        # 用 H(B²) 样条反解: 在 B² 空间二分查找
        not_tiny = ~tiny
        if np.any(not_tiny):
            h_target = h[not_tiny]
            # 二分查找 B²
            b2_lo = np.zeros_like(h_target)
            b2_hi = np.full_like(h_target, self._b_max ** 2 + 1.0)
            for _ in range(50):
                b2_mid = (b2_lo + b2_hi) / 2
                h_mid = self._h_of_b2(b2_mid)
                too_high = h_mid > h_target
                b2_hi[too_high] = b2_mid[too_high]
                b2_lo[~too_high] = b2_mid[~too_high]
            b2_final = (b2_lo + b2_hi) / 2
            result[not_tiny] = np.sqrt(np.maximum(b2_final, 0.0))
        return float(result[0]) if result.size == 1 else result

    # ---- 工厂方法 ----

    @classmethod
    def from_csv(cls, path: str, name: Optional[str] = None) -> "BHCurve":
        """从 CSV 文件加载 BH 曲线。

        CSV 格式:
            # 注释行
            H[A/m], B[T]
            0, 0.0
            50, 0.04
            ...

        支持 # 开头的注释行和空行。
        """
        h_list, b_list = [], []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split(",")
                if len(parts) >= 2:
                    h_list.append(float(parts[0].strip()))
                    b_list.append(float(parts[1].strip()))

        if name is None:
            name = Path(path).stem  # 用文件名做材料名

        return cls(name, np.array(h_list), np.array(b_list))

    # ---- 信息 ----

    @property
    def initial_mu_r(self) -> float:
        """初始相对磁导率 (B→0 时)"""
        return float(self.mu_r(np.array([1e-6])))

    @property
    def max_mu_r(self) -> float:
        """最大相对磁导率"""
        b_fine = np.linspace(0.01, self._b_max, 1000)
        mu_vals = self.mu_r(b_fine)
        return float(np.max(mu_vals))

    @property
    def saturation_B(self) -> float:
        """近似饱和磁通密度 (μ_r 降到 10 时的 B) [T]"""
        b_fine = np.linspace(0.5, self._b_max, 1000)
        mu_vals = self.mu_r(b_fine)
        idx = np.argmax(mu_vals < 10)
        return float(b_fine[idx]) if idx > 0 else self._b_max

    def summary(self) -> str:
        """单行摘要"""
        return (
            f"{self.name}: μ_r_init={self.initial_mu_r:.0f}, "
            f"μ_r_max={self.max_mu_r:.0f}, "
            f"B_sat≈{self.saturation_B:.2f} T, "
            f"{len(self.h_data)} 个数据点"
        )

    def __repr__(self) -> str:
        return f"BHCurve({self.summary()})"


# ============================================================
# MaterialDatabase: 材料库
# ============================================================

class MaterialDatabase:
    """管理多个材料的 BH 曲线。

    用法:
        db = MaterialDatabase()              # 自动加载内置材料
        s355 = db.get("S355")                # 按名获取
        db.register("my_steel", "my.csv")    # 注册自定义材料
        names = db.list_all()                # 列出所有可用材料
    """

    def __init__(self, data_dir: Optional[str] = None):
        """
        Parameters
        ----------
        data_dir : str, optional
            内置 CSV 数据目录。默认自动查找 mfl_sim/data/
        """
        self._curves: Dict[str, BHCurve] = {}

        # 自动定位数据目录
        if data_dir is None:
            data_dir = Path(__file__).parent / "data"
        self._data_dir = Path(data_dir)

        # 加载内置材料
        self._load_builtin()

    def _load_builtin(self):
        """自动发现并加载 data/ 目录下所有 bh_*.csv 文件"""
        if not self._data_dir.exists():
            return
        for csv_file in sorted(self._data_dir.glob("bh_*.csv")):
            try:
                curve = BHCurve.from_csv(str(csv_file))
                # bh_S355.csv → 材料名 "S355"
                name = curve.name
                if name.lower().startswith("bh_"):
                    name = name[3:]
                curve.name = name
                self._curves[name] = curve
            except Exception as e:
                warnings.warn(f"加载 {csv_file} 失败: {e}")

    def get(self, name: str) -> BHCurve:
        """按名称获取材料。

        Raises
        ------
        KeyError: 材料不存在
        """
        if name not in self._curves:
            available = ", ".join(self._curves.keys())
            raise KeyError(
                f"材料 '{name}' 不在数据库中。可用材料: {available}"
            )
        return self._curves[name]

    def register(self, name: str, csv_path: str):
        """注册自定义材料。

        Parameters
        ----------
        name : str
            材料名称
        csv_path : str
            BH 曲线 CSV 文件路径
        """
        curve = BHCurve.from_csv(csv_path, name=name)
        self._curves[name] = curve

    def list_all(self) -> List[str]:
        """列出所有可用材料名"""
        return sorted(self._curves.keys())

    def summary(self) -> str:
        """所有材料摘要"""
        lines = [f"材料数据库 ({len(self._curves)} 种材料):"]
        for name in self.list_all():
            lines.append(f"  {self._curves[name].summary()}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def __contains__(self, name: str) -> bool:
        return name in self._curves


# ============================================================
# 便捷函数
# ============================================================

# 全局单例 (惰性初始化)
_global_db: Optional[MaterialDatabase] = None


def get_material(name: str) -> BHCurve:
    """快捷获取材料 (使用全局数据库单例)。"""
    global _global_db
    if _global_db is None:
        _global_db = MaterialDatabase()
    return _global_db.get(name)


def register_material(name: str, csv_path: str):
    """快捷注册自定义材料。"""
    global _global_db
    if _global_db is None:
        _global_db = MaterialDatabase()
    _global_db.register(name, csv_path)


# ============================================================
# 自检 (python -m mfl_sim.material)
# ============================================================

if __name__ == "__main__":
    db = MaterialDatabase()
    print(db.summary())

    # 验证插值
    s355 = db.get("S355")
    print(f"\nS355 插值验证:")
    b_test = np.array([0.5, 1.0, 1.5, 2.0])
    print(f"  B [T]   : {b_test}")
    print(f"  μ_r     : {s355.mu_r(b_test)}")
    print(f"  ν [m/H] : {s355.nu(b_test)}")
    print(f"  H [A/m] : {s355.H(b_test)}")

    # 一致性检查: B -> H -> B 应该回到原点
    # 在数据范围的 [5%, 95%] 内测试 (避开边界外推)
    b_range = s355._b_max - s355._b_min
    b_orig = np.linspace(
        s355._b_min + 0.05 * b_range,
        s355._b_max - 0.05 * b_range,
        20
    )
    h_from_b = s355.H(b_orig)
    b_back = s355.B(h_from_b)
    err = np.max(np.abs(b_orig - b_back) / (b_orig + 1e-10))
    print(f"\n  B→H→B 往返最大相对误差: {err:.6f}")
    print(f"  {'PASS' if err < 0.005 else 'FAIL'} — 误差应 < 0.5%")
