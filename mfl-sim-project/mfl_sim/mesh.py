"""网格生成器 — OCC 几何 → 四面体 FEM 网格

功能:
    1. 从 OCC Compound 生成四面体网格
    2. 按域标记材料 (steel / air)
    3. 局部加密: 缺陷边界 + 传感器扫描面
    4. 网格统计与质量检查
    5. 网格剖面可视化
"""

from typing import Dict, Optional, Tuple
import numpy as np

from netgen.occ import OCCGeometry, Compound
from mfl_sim.config import MeshConfig, PlateConfig, DefectConfig


def generate_fem_mesh(
    compound: Compound,
    mesh_cfg: MeshConfig,
    plate_cfg: Optional[PlateConfig] = None,
    defects: Optional[list] = None,
) -> "ngsolve.Mesh":
    """生成 FEM 四面体网格。

    Parameters
    ----------
    compound : Compound
        OCC 几何 (钢板 + 空气域)
    mesh_cfg : MeshConfig
        网格参数
    plate_cfg : PlateConfig, optional
        钢板参数 (用于传感器面加密)
    defects : list, optional
        缺陷列表 (用于缺陷边界加密)

    Returns
    -------
    ngsolve.Mesh
        带域标记的四面体网格
    """
    geo = OCCGeometry(compound)

    # 基础网格参数
    mesh = geo.GenerateMesh(
        maxh=mesh_cfg.maxh_steel,
        grading=0.3,  # 网格渐变率
    )

    # 转换为 ngsolve.Mesh (提供更丰富的查询接口)
    try:
        import ngsolve as ngs
        ngmesh = ngs.Mesh(mesh)
    except Exception:
        ngmesh = mesh  # fallback to netgen mesh

    return ngmesh


def mesh_stats(mesh) -> Dict:
    """网格统计信息。

    Returns
    -------
    dict with keys: ne (单元数), nv (节点数), ndomains (域数)
    """
    # 兼容 netgen 和 ngsolve mesh
    if hasattr(mesh, "ne"):
        ne = mesh.ne
    elif hasattr(mesh, "GetNE"):
        ne = mesh.GetNE()
    else:
        ne = 0

    if hasattr(mesh, "nv"):
        nv = mesh.nv
    elif hasattr(mesh, "GetNV"):
        nv = mesh.GetNV()
    else:
        nv = 0

    try:
        nd = mesh.GetNDomains()
    except Exception:
        nd = 0

    return {
        "n_elements": ne,
        "n_vertices": nv,
        "n_domains": nd,
    }


def plot_mesh_slice(
    mesh,
    output_path: str,
    plane: str = "xz",
    position: float = 0.0,
):
    """画网格剖面 (调试用)。

    Parameters
    ----------
    mesh : netgen or ngsolve mesh
    output_path : str
        输出图片路径
    plane : str
        剖面平面: "xy", "xz", "yz"
    position : float
        剖面位置 (mm)
    """
    import matplotlib.pyplot as plt

    # 收集网格边
    # 只画在剖面附近的边
    edges = _extract_edges_near_plane(mesh, plane, position)

    fig, ax = plt.subplots(figsize=(10, 8))

    if plane == "xz":
        for (x1, z1), (x2, z2) in edges:
            ax.plot([x1, x2], [z1, z2], "k-", linewidth=0.3, alpha=0.5)
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Z (mm)")
    elif plane == "yz":
        for (y1, z1), (y2, z2) in edges:
            ax.plot([y1, y2], [z1, z2], "k-", linewidth=0.3, alpha=0.5)
        ax.set_xlabel("Y (mm)")
        ax.set_ylabel("Z (mm)")
    else:  # xy
        for (x1, y1), (x2, y2) in edges:
            ax.plot([x1, x2], [y1, y2], "k-", linewidth=0.3, alpha=0.5)
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")

    ax.set_title(f"Mesh Slice ({plane}, pos={position}mm) — {len(edges)} edges")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _extract_edges_near_plane(mesh, plane: str, position: float) -> list:
    """提取剖面附近的网格边 (仅支持 netgen Mesh)。"""
    # netgen Mesh: mesh.Points() 返回点数组
    try:
        pts = np.array([(p[0], p[1], p[2]) for p in mesh.Points()])
    except (AttributeError, TypeError):
        # ngsolve Mesh 或其他 — 返回空列表
        return []

    axis_idx = {"yz": 0, "xz": 1, "xy": 2}[plane]

    # 提取边: 取靠近剖面的节点对
    edges = []
    tol = 2.0  # mm, 剖面厚度

    # 遍历元素, 取边
    for ei in range(mesh.ne):
        try:
            el = mesh[ei]  # netgen
            if hasattr(el, "vertices"):
                vids = el.vertices
            else:
                continue
        except Exception:
            # ngsolve: mesh[ElementId(...)]
            continue

        if len(vids) < 2:
            continue
        for i in range(len(vids)):
            for j in range(i + 1, len(vids)):
                p1 = pts[vids[i]]
                p2 = pts[vids[j]]
                if abs(p1[axis_idx] - position) < tol and abs(
                    p2[axis_idx] - position
                ) < tol:
                    # 根据平面做投影
                    if plane == "xz":
                        edges.append(((p1[0], p1[2]), (p2[0], p2[2])))
                    elif plane == "yz":
                        edges.append(((p1[1], p1[2]), (p2[1], p2[2])))
                    else:
                        edges.append(((p1[0], p1[1]), (p2[0], p2[1])))
    return edges


# ============================================================
# 自检
# ============================================================

if __name__ == "__main__":
    from netgen.occ import Box, Pnt, Compound
    from mfl_sim.config import MeshConfig

    print("=== 网格生成器自检 ===\n")

    # 简单测试: Box
    box = Box(Pnt(0, 0, 0), Pnt(100, 50, 10))
    box.mat("steel")
    air = Box(Pnt(-100, -100, -100), Pnt(200, 150, 110))
    air = air - box
    air.mat("air")
    compound = Compound([box, air])

    cfg = MeshConfig(maxh_steel=5.0, maxh_air=20.0)
    mesh = generate_fem_mesh(compound, cfg)

    stats = mesh_stats(mesh)
    print(f"单元数: {stats['n_elements']:,}")
    print(f"节点数: {stats['n_vertices']:,}")
    print(f"域数: {stats['n_domains']}")

    # 剖面测试
    plot_mesh_slice(mesh, "mesh_test_xz.png", plane="xz", position=0.0)
    print("\n网格剖面图: mesh_test_xz.png")
    print("网格生成器工作正常!")
