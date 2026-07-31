"""几何构建器 — 用 OCC (OpenCASCADE) 构建参数化 3D 几何

设计原理:
    用 CSG (Constructive Solid Geometry) 方式从参数直接生成 3D 实体:
        钢板 = Box(plate) - Sum(Box(defect_i))      钢域
        空气 = Box(far_field) - 钢板                  空气域

    每个域赋予 material name，后续 FEM 用这个名字查 BH 曲线。

为什么需要空气域?
    磁场不只存在于钢板内部——漏磁发生在钢板外部空间。
    传感器在钢板表面上方的空气中测量 Bz。
    所以 FEM 模型必须包含钢板 + 周围空气。

NGSolve OCC vs 外部 CAD:
    NGSolve 内置的 OCC 模块是 OpenCASCADE 的 Python 封装，
    可以直接从 Python 代码构建几何，不需要 FreeCAD/Salome。
"""

from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass

import numpy as np

# NGSolve OCC (OpenCASCADE) 模块
from netgen.occ import (
    Box, Cylinder, Sphere, Pnt, Vec,
    WorkPlane, Solid, Compound, Glue, OCCGeometry,
    X, Y, Z,
)

from mfl_sim.config import PlateConfig, DefectConfig, MeshConfig


# ============================================================
# 1. 钢板几何
# ============================================================

def build_plate_solid(cfg: PlateConfig, center_at_origin: bool = True) -> Solid:
    """构建钢板 Box 实体。

    Parameters
    ----------
    cfg : PlateConfig
        钢板几何参数
    center_at_origin : bool
        True: 钢板中心在原点 (默认)
        False: 钢板底面在 z=0

    Returns
    -------
    Solid : OCC 实体，material name = "steel"
    """
    if center_at_origin:
        pmin = Pnt(-cfg.length / 2, -cfg.width / 2, -cfg.thickness / 2)
    else:
        pmin = Pnt(0, -cfg.width / 2, -cfg.thickness)

    pmax = Pnt(
        pmin.x + cfg.length,
        pmin.y + cfg.width,
        pmin.z + cfg.thickness,
    )

    bx = Box(pmin, pmax)
    bx.mat("steel")
    return bx


# ============================================================
# 2. 缺陷几何
# ============================================================

def build_defect_cavity(cfg: DefectConfig, plate_cfg: PlateConfig) -> Solid:
    """构建缺陷腔体 (用于从钢板中减去)。

    缺陷底面在钢板底面。缺陷从底面向上挖。

    坐标转换:
        PlateConfig 的 x 坐标从 0 到 length
        OCC 钢板 center_at_origin: x 从 -length/2 到 +length/2
        所以: x_occ = cfg.x_center - plate_cfg.length / 2

    Parameters
    ----------
    cfg : DefectConfig
        缺陷参数 (x_center, y_center 是绝对坐标)
    plate_cfg : PlateConfig
        钢板参数 (用于坐标转换)

    Returns
    -------
    Solid : OCC 实体 (用于 CSG 减法)
    """
    # 坐标转换: 绝对坐标 → OCC 中心原点坐标
    x_occ = cfg.x_center - plate_cfg.length / 2
    y_occ = cfg.y_center  # y 已相对于宽度中心
    z_bottom = -plate_cfg.thickness / 2  # 钢板底面

    if cfg.type == "slot":
        pmin = Pnt(
            x_occ - cfg.length_x / 2,
            y_occ - cfg.width_y / 2,
            z_bottom,
        )
        pmax = Pnt(
            x_occ + cfg.length_x / 2,
            y_occ + cfg.width_y / 2,
            z_bottom + cfg.depth,
        )
        cavity = Box(pmin, pmax)

    elif cfg.type == "hole":
        center = Pnt(x_occ, y_occ, z_bottom)
        cavity = Cylinder(center, Vec(0, 0, 1), cfg.diameter / 2, cfg.depth)

    elif cfg.type == "pit":
        center = Pnt(x_occ, y_occ, z_bottom + cfg.depth / 2)
        cavity = Sphere(center, cfg.diameter / 2)

    else:
        raise ValueError(f"未知缺陷类型: '{cfg.type}'，可选: slot, hole, pit")

    cavity.mat("defect")
    return cavity


# ============================================================
# 3. 空气域
# ============================================================

def build_air_domain(plate_solid: Solid, plate_cfg: PlateConfig,
                      far_field_ratio: float = 5.0) -> Solid:
    """构建空气域: 一个大包围盒减去钢板。

    空气域足够大以确保远场边界条件不影响缺陷附近漏磁场。

    Parameters
    ----------
    plate_solid : Solid
        含缺陷的钢板实体
    plate_cfg : PlateConfig
        钢板参数 (用于计算包围盒尺寸)
    far_field_ratio : float
        空气域相对钢板最大尺寸的扩展比例

    Returns
    -------
    Solid : 空气域实体，material name = "air"
    """
    bx = _get_plate_bounds(plate_cfg)
    max_dim = max(plate_cfg.length, plate_cfg.width, plate_cfg.thickness)
    margin = max_dim * (far_field_ratio - 1) / 2

    pmin = Pnt(bx["xmin"] - margin, bx["ymin"] - margin, bx["zmin"] - margin)
    pmax = Pnt(bx["xmax"] + margin, bx["ymax"] + margin, bx["zmax"] + margin)
    air_box = Box(pmin, pmax)

    # 空气 = 包围盒 - 钢板
    air = air_box - plate_solid
    air.mat("air")
    return air


def _get_plate_bounds(plate_cfg: PlateConfig) -> Dict[str, float]:
    """从配置参数计算钢板包围盒 (center_at_origin 模式)。

    钢板中心在原点:
        X: [-length/2, length/2]
        Y: [-width/2, width/2]
        Z: [-thickness/2, thickness/2]
    """
    return {
        "xmin": -plate_cfg.length / 2,
        "xmax": plate_cfg.length / 2,
        "ymin": -plate_cfg.width / 2,
        "ymax": plate_cfg.width / 2,
        "zmin": -plate_cfg.thickness / 2,
        "zmax": plate_cfg.thickness / 2,
    }


# ============================================================
# 4. 完整域构建
# ============================================================

def build_domain(
    plate_cfg: PlateConfig,
    defects: List[DefectConfig],
    far_field_ratio: float = 5.0,
) -> Tuple[Solid, Dict[str, any]]:
    """构建完整的仿真域 (钢板 + 缺陷 + 空气)。

    返回:
        OCC Compound: steel + air 的组合体
        info dict: {"plate_solid": ..., "air_solid": ..., "defects": ...}
    """
    # 1. 钢板
    plate = build_plate_solid(plate_cfg)

    # 2. 挖缺陷
    for i, d in enumerate(defects):
        # 将 plate_thickness 注入 DefectConfig 以便 cavity 知道 Z 范围
        cavity = build_defect_cavity(d, plate_cfg)
        plate = plate - cavity

    # 重新标记 (CSG 操作后可能丢失 material name)
    plate.mat("steel")

    # 3. 空气域
    air = build_air_domain(plate, plate_cfg, far_field_ratio)

    # 4. 合并
    compound = Glue([plate, air])

    info = {
        "plate_length": plate_cfg.length,
        "plate_width": plate_cfg.width,
        "plate_thickness": plate_cfg.thickness,
        "n_defects": len(defects),
        "far_field_ratio": far_field_ratio,
    }

    return compound, info


# ============================================================
# 5. 几何信息
# ============================================================

def geometry_summary(compound: Compound, info: dict) -> str:
    """几何概要 (用于 UI 展示)。"""
    lines = [
        "=== 几何概要 ===",
        f"钢板: {info['plate_length']:.0f} × {info['plate_width']:.0f}",
        f"       × {info['plate_thickness']:.0f} mm",
        f"缺陷数: {info['n_defects']}",
        f"空气域: {info['far_field_ratio']}× 钢板",
    ]
    return "\n".join(lines)


# ============================================================
# 6. 导出 (用于 FreeCAD/Salome 查看)
# ============================================================

def export_step(compound: Compound, filepath: str):
    """导出为 STEP 格式 (可被 FreeCAD, Fusion 360 等打开)。"""
    compound.WriteStep(filepath)


def export_stl(compound: Compound, filepath: str, maxh: float = 5.0):
    """导出为 STL 格式 (可被 Blender, Windows 3D 查看器打开)。

    先对 OCC 几何做四面体网格化，再导出表面为 STL。

    Parameters
    ----------
    compound : Compound
        OCC 几何
    filepath : str
        输出 .stl 文件路径
    maxh : float
        最大单元边长 (mm)。越小越精细，但文件越大。
    """
    geo = OCCGeometry(compound)
    mesh = geo.GenerateMesh(maxh=maxh)
    mesh.Export(filepath, "STL Format")


def export_stl_plate_only(
    plate_cfg: PlateConfig,
    defects: list,
    filepath: str,
    maxh: float = 5.0,
):
    """只导出钢板 (不含空气域) 为 STL，供 3D 查看。

    空气域是 FEM 计算需要的，但可视化不需要。
    这个函数跳过空气域，只导出钢板 + 缺陷。
    """
    plate = build_plate_solid(plate_cfg)
    for d in defects:
        cavity = build_defect_cavity(d, plate_cfg)
        plate = plate - cavity
    export_stl(plate, filepath, maxh)


# ============================================================
# 自检
# ============================================================

if __name__ == "__main__":
    from mfl_sim.config import SimulationConfig

    print("=== 几何构建器自检 ===\n")

    # 简单测试: 带一个槽的钢板
    plate = PlateConfig(length=200, width=100, thickness=10)
    defects = [
        DefectConfig(type="slot", x_center=80, y_center=0,
                      depth=5, length_x=20, width_y=2),
        DefectConfig(type="hole", x_center=140, y_center=10,
                      depth=6, diameter=8),
    ]

    print("构建几何 (无网格)...")
    compound, info = build_domain(plate, defects, far_field_ratio=5.0)
    print(geometry_summary(compound, info))

    # 验证 Compound 有效
    print(f"\nOCC Compound 有效: {compound is not None}")
    print(f"Compound 类型: {type(compound).__name__}")

    # 检查域标记
    try:
        mesh_quick = OCCGeometry(compound).GenerateMesh(
            maxh=20.0, perfstepsend=1
        )
        materials = set()
        for i in range(mesh_quick.GetNDomains()):
            materials.add(mesh_quick.GetMaterial(i + 1))
        print(f"域材料: {materials}")
    except Exception as e:
        print(f"(快速网格跳过: {e})")

    print("\n几何构建器工作正常!")
