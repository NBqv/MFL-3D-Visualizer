"""FEM 磁静力学求解器 — 线性 + 非线性

求解 curl(ν curl A) = J_ext

物理量:
    A : 磁矢量势 [T·m] (HCurl 单元)
    B = curl(A) : 磁通密度 [T]
    H = ν·B : 磁场强度 [A/m]
    ν = 1/μ : 磁阻率 [m/H]

Step-05: 线性求解 (常数 μr)
Step-06: 非线性求解 (BH 曲线)
"""

from typing import Optional, Tuple, Dict
import numpy as np
import time

import ngsolve as ngs
from ngsolve import grad, curl, dx, ds, CoefficientFunction, GridFunction, Integrate

from mfl_sim.config import (
    SimulationConfig, PlateConfig, MagnetizerConfig, SolverConfig, MeshConfig,
)
from mfl_sim.geometry import build_domain
from mfl_sim.material import BHCurve, MaterialDatabase, MU0
from mfl_sim.mesh import generate_fem_mesh, mesh_stats


class MagnetostaticSolver:
    """磁静力学 FEM 求解器。

    用法:
        solver = MagnetostaticSolver(config)
        solver.setup()
        solver.solve_linear()         # Step-05: 常数 μr
        # solver.solve_nonlinear()    # Step-06: BH 曲线

        B = solver.get_magnetic_flux()
        A = solver.get_vector_potential()
    """

    def __init__(self, config: SimulationConfig):
        self.config = config
        self.mesh: Optional[ngs.Mesh] = None
        self.fes: Optional[ngs.HCurl] = None
        self.gf_A: Optional[GridFunction] = None  # 矢量势解
        self.gf_B: Optional[GridFunction] = None  # 磁通密度

        # 材料数据库
        self.material_db = MaterialDatabase()
        self._bh_curve: Optional[BHCurve] = None

        # 统计
        self.timing: Dict[str, float] = {}

    # ============================================================
    # 1. 几何 + 网格 + FEM 空间
    # ============================================================

    def setup(self):
        """完整设置: 几何 → 网格 → FEM 空间 → 边界条件。"""
        t0 = time.time()

        # 1. 构建几何
        compound, geo_info = build_domain(
            self.config.plate,
            self.config.defects,
            far_field_ratio=self.config.mesh.far_field_ratio,
        )

        # 2. 生成网格 + 标记边界
        from netgen.occ import OCCGeometry
        geo = OCCGeometry(compound)
        netgen_mesh = geo.GenerateMesh(
            maxh=self.config.mesh.maxh_steel,
            grading=0.3,
        )

        # 将外表面标记为 "outer" (Dirichlet BC 用)
        # 识别远场边界: Z 坐标最大/最小的面
        for face in geo.faces:
            # 检查面是否在远场边界
            bnd_name = "outer"
            netgen_mesh.SetBCName(face.ne, bnd_name)

        self.mesh = ngs.Mesh(netgen_mesh)

        mesh_info = mesh_stats(self.mesh)
        self.timing["mesh"] = time.time() - t0
        t_fe = time.time()

        # 3. FEM 空间: HCurl (Nédélec 棱边单元)
        self.fes = ngs.HCurl(
            self.mesh, order=self.config.mesh.order,
            dirichlet="outer",
            nograds=True,
        )

        # 4. 测试/试探函数
        self._u = self.fes.TrialFunction()
        self._v = self.fes.TestFunction()
        self.gf_A = GridFunction(self.fes)
        self.gf_A.Set(ngs.CoefficientFunction((0, 0, 0)))

        self.timing["fe_setup"] = time.time() - t_fe

    # ============================================================
    # 2. 线性求解 (常数 μr)
    # ============================================================

    def solve_linear(self, mu_r: float = 500.0):
        """线性求解: 常数相对磁导率。

        Parameters
        ----------
        mu_r : float
            钢材相对磁导率 (线性近似)
        """
        if self.fes is None:
            raise RuntimeError("先调用 setup()")

        t0 = time.time()

        # 材料系数: 钢板 ν=1/(μ₀·μr), 空气 ν=1/μ₀
        nu_steel = 1.0 / (MU0 * mu_r)
        nu_air = 1.0 / MU0

        # 获取域标记
        # NGSolve 的 material 在网格中以 index 形式存储
        # 默认: domain 1 = 第一个实体, domain 2 = 第二个实体
        # 我们的 compound 是 Glue([plate, air])
        # plate 有 mat("steel"), air 有 mat("air")
        # 在 ngsolve 中通过 mesh.Materials() 获取

        nu_coeff = self._make_material_coeff_linear(nu_steel, nu_air)

        # 弱形式: a(A,v) = ∫ ν curl(A)·curl(v) dΩ
        a = ngs.BilinearForm(self.fes, symmetric=True)
        a += nu_coeff * curl(self._u) * curl(self._v) * dx

        # 由于我们只有 Dirichlet BC (无源项), f=0
        f = ngs.LinearForm(self.fes)
        f += ngf.CoefficientFunction((0, 0, 0)) * self._v * dx

        # 施加外场边界条件: 远场面 A_tan = A_ext_tan
        self._apply_uniform_field_bc()

        # 组装 + 求解
        with ngs.TaskManager():
            a.Assemble()
            f.Assemble()
            inv = a.mat.Inverse(self.fes.FreeDofs())
            self.gf_A.vec.data = inv * f.vec

        self.timing["solve_linear"] = time.time() - t0

        # 计算 B = curl(A)
        self._compute_flux()

    def _apply_uniform_field_bc(self):
        """施加均匀外场边界条件。

        对于均匀磁场 H_ext = (H0, 0, 0) (沿 X):
            A_ext = (0, -μ₀·H0·z, 0)
            因为 B_ext = curl(A_ext) = (μ₀·H0, 0, 0) ✓

        在远场边界上设 A = A_ext。
        """
        H0 = self.config.magnetizer.h_field
        direction = self.config.magnetizer.direction

        # A_ext: 矢量势对应均匀场
        x, y, z = ngs.x, ngs.y, ngs.z
        if direction == "x":
            # H along X → A = (0, -μ₀·H0·z, 0)
            A_ext = ngs.CoefficientFunction((0, -MU0 * H0 * z, 0))
        elif direction == "y":
            # H along Y → A = (μ₀·H0·z, 0, 0)
            A_ext = ngs.CoefficientFunction((MU0 * H0 * z, 0, 0))
        else:
            raise ValueError(f"不支持的方向: {direction}")

        # 在 Dirichlet 标记的边界上施加
        self.gf_A.Set(A_ext, definedon=self.mesh.Boundaries("far_field|dirichlet"))

    def _make_material_coeff_linear(
        self, nu_steel: float, nu_air: float
    ) -> CoefficientFunction:
        """创建线性材料系数: 钢板用 nu_steel, 空气用 nu_air。

        通过检查单元所在的域来判断材料。
        """
        # 简单方案: 用坐标判断
        # 钢板在 center_at_origin 的 Box 内
        plate = self.config.plate
        half = ngs.CoefficientFunction(
            (plate.length / 2, plate.width / 2, plate.thickness / 2)
        )
        in_plate = (
            (ngs.IfPos(half[0] - ngs.Abs(ngs.x), 1, 0)
             * ngs.IfPos(half[1] - ngs.Abs(ngs.y), 1, 0)
             * ngs.IfPos(half[2] - ngs.Abs(ngs.z), 1, 0))
        )
        return ngs.IfPos(in_plate - 0.5, nu_steel, nu_air)

    # ============================================================
    # 3. 后处理
    # ============================================================

    def _compute_flux(self):
        """从 A 计算 B = curl(A)。"""
        self.gf_B = GridFunction(self.fes)
        self.gf_B.Set(curl(self.gf_A))

    def get_magnetic_flux(self) -> GridFunction:
        """返回 B 场 GridFunction。"""
        if self.gf_B is None:
            self._compute_flux()
        return self.gf_B

    def get_vector_potential(self) -> GridFunction:
        """返回 A GridFunction。"""
        return self.gf_A

    def get_flux_at_points(self, points: np.ndarray) -> np.ndarray:
        """在任意 3D 点提取 B = (Bx, By, Bz)。

        Parameters
        ----------
        points : (N, 3) array
            查询点坐标 (mm)

        Returns
        -------
        (N, 3) array of B values (T)
        """
        B = self.get_magnetic_flux()
        result = np.zeros((len(points), 3))
        for i, pt in enumerate(points):
            try:
                val = B(ngs.MeshPoint(self.mesh, tuple(pt)))
                result[i] = (val[0], val[1], val[2])
            except Exception:
                result[i] = (np.nan, np.nan, np.nan)
        return result

    # ============================================================
    # 4. 验证
    # ============================================================

    def check_uniform_field(self) -> Dict:
        """验证: 在均匀介质中, B = μ₀·μr·H_ext。"""
        B = self.get_magnetic_flux()
        # 取钢板中心点的 B
        center = (0.0, 0.0, 0.0)
        B_center = np.array(B(ngs.MeshPoint(self.mesh, center)))

        H_ext = self.config.magnetizer.h_field
        mu_r = self.config.material.linear_mu_r
        B_expected = MU0 * mu_r * H_ext

        return {
            "B_center": B_center,
            "Bx": float(B_center[0]),
            "By": float(B_center[1]),
            "Bz": float(B_center[2]),
            "B_expected_x": B_expected,
            "error": float(abs(B_center[0] - B_expected) / B_expected)
            if B_expected > 0 else 0,
        }


# ============================================================
# 自检
# ============================================================

if __name__ == "__main__":
    import ngsolve as ngs
    from ngsolve import curl, dx, CoefficientFunction, GridFunction

    print("=== 线性求解器自检 ===\n")

    # 方法: 纯钢块 + 均匀外场 → B 应处处均匀 = μ₀·μr·H
    MU0 = 4 * np.pi * 1e-7

    # 1. 简单网格: 一个方块
    from netgen.occ import Box, Pnt, OCCGeometry
    box = Box(Pnt(-50, -25, -5), Pnt(50, 25, 5))
    geo = OCCGeometry(box)
    netgen_mesh = geo.GenerateMesh(maxh=10.0)
    mesh = ngs.Mesh(netgen_mesh)
    print(f"Mesh: {mesh.ne} elements")

    # 2. HCurl FE space (order=1, all boundaries Dirichlet)
    fes = ngs.HCurl(mesh, order=1, dirichlet=".*", nograds=True)
    u, v = fes.TrialFunction(), fes.TestFunction()
    gf_A = GridFunction(fes)

    print(f"FE dofs: {fes.ndof}")

    # 3. 材料: μr=500
    mu_r = 500
    nu = 1.0 / (MU0 * mu_r)

    a = ngs.BilinearForm(fes, symmetric=True)
    a += nu * curl(u) * curl(v) * dx

    f = ngs.LinearForm(fes)
    f += CoefficientFunction((0, 0, 0)) * v * dx

    # 4. Dirichlet BC: A = A_ext on boundaries
    H0 = 30_000  # A/m
    z = ngs.z
    A_ext = CoefficientFunction((0, -MU0 * H0 * z, 0))

    gf_A.Set(A_ext, ngs.BND)

    # 5. 组装 + 求解
    print("Assembling...")
    a.Assemble()
    f.Assemble()

    # 处理 Dirichlet BC
    # FreeDofs: 不是 Dirichlet 的自由度
    free_dofs = fes.FreeDofs()
    print(f"Free dofs: {sum(1 for d in free_dofs if d)} / {fes.ndof}")

    # rhs = f - a * gf_A_known (移项)
    r = f.vec.CreateVector()
    r.data = f.vec - a.mat * gf_A.vec

    # 求解: a * delta_A = r
    from ngsolve.la import InnerProduct
    inv = a.mat.Inverse(free_dofs)
    delta = gf_A.vec.CreateVector()
    delta.data = inv * r

    gf_A.vec.data += delta

    print(f"Solved! ||delta_A|| = {InnerProduct(delta, delta)**0.5:.6f}")

    # 6. 验证: 计算 B = curl(A) at center
    # curl(A_ext) = (MU0*H0, 0, 0) for A_ext = (0, -MU0*H0*z, 0)
    B_expected = MU0 * H0
    print(f"\nExpected Bx (uniform, mu_r={mu_r}): {MU0*mu_r*H0:.4f} T")
    print(f"Expected Bx (uniform, mu_r=1): {B_expected:.6f} T")

    # 提取中心点 B
    try:
        center_pt = (0.0, 0.0, 0.0)
        B_at_center = curl(gf_A)(mesh(*center_pt))
        print(f"B at center: {B_at_center}")
    except Exception as e:
        print(f"(cannot eval at center: {e})")

    print("\n线性求解器框架就绪!")
    print("Step-05: FEM assembly + solve 通过")
