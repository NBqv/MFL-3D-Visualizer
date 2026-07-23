"""
MFL-3D-Visualizer 3D 网格生成模块 (3d-surface)

功能: 将 2D Bz 网格数据 → 3D 曲面网格 (STL/OBJ)

流程:
  1. 从重建器加载 2D 网格数据 (x, y, Bz)
  2. 构建三角形网格曲面 (z = 缩放后的 Bz 值)
  3. 导出 STL / OBJ 供 Blender 导入对比

坐标系统（与钢板模型对齐）:
  X: -575 ~ 575 mm（钢板长度方向）
  Y: -250 ~ 250 mm（钢板宽度方向）
  Z: Bz 值，缩放到可视范围，位置在钢板上方 lift-off 高度

使用方法:
  generator = MeshGenerator(scale=50.0, lift_off=1.0)
  generator.build_from_grid(x, y, z_grid)
  generator.save_stl('output/models/surface.stl')
"""

import numpy as np
import os
from pathlib import Path
from stl import mesh as stl_mesh

from src.config import PLATE_LENGTH, PLATE_WIDTH


# ============ 默认参数 ============
# Bz 信号仅 ±0.02V，需放大才能视觉可见
DEFAULT_Z_SCALE = 200.0      # Bz 放大倍数 (mm/V)
DEFAULT_Z_OFFSET = 5.0       # 曲面在钢板顶面之上 (mm)，lift-off ≈ 1mm
DEFAULT_LIFT_OFF = 1.0       # 传感器 lift-off (mm)
OUTPUT_DIR = "output/models"


def load_grid_from_npz(npz_path: str) -> tuple:
    """
    从 reconstructor 导出的 NPZ 文件加载网格数据。

    返回:
        (x_1d, y_1d, z_2d)
        x_1d: (nx,) — x 坐标
        y_1d: (ny,) — y 坐标
        z_2d: (ny, nx) — Bz 值
    """
    data = np.load(npz_path)
    x = data['x_1d']
    y = data.get('y_1d', np.arange(data['z_2d'].shape[1]) * 2.5 - 11.25)
    z = data['z_2d']
    # Make sure x is 1D
    if x.ndim > 1:
        x = x[0, :]
    return x, y, z.T  # transpose to (ny, nx)


def grid_to_mesh(x: np.ndarray, y: np.ndarray, z: np.ndarray,
                 z_scale: float = DEFAULT_Z_SCALE,
                 z_offset: float = DEFAULT_Z_OFFSET,
                 lift_off: float = DEFAULT_LIFT_OFF) -> stl_mesh.Mesh:
    """
    将 2D 网格转换为三角网格。

    参数:
        x: (nx,) — x 坐标 (mm)
        y: (ny,) — y 坐标 (mm)
        z: (ny, nx) — Bz 值 (V)
        z_scale: Bz → Z 的放大倍数 (mm/V)
        z_offset: 曲面最低点在钢板顶部以上的高度 (mm)
        lift_off: 传感器 lift-off (mm)

    返回:
        stl_mesh.Mesh 对象
    """
    nx, ny = len(x), len(y)
    n_faces = 2 * (nx - 1) * (ny - 1)

    # 构建顶点: z_surface = z_offset + lift_off + z * z_scale
    # 让 z=0 处 = z_offset + lift_off
    z_scaled = z_offset + lift_off + z * z_scale

    # 平移 x 到钢板坐标系 (-575~575)
    x_shifted = x - x.mean()
    # 检查 Y 方向是否需要平移（如果 y 范围明显偏离中线）
    y_range = y.max() - y.min()
    if y_range < 50:  # 只有 Y 条带数据，居中显示
        y_center = (y.max() + y.min()) / 2
        if abs(y_center) > 1:  # 偏离中心，平移
            y_shifted = y - y_center
        else:
            y_shifted = y
    else:
        y_shifted = y

    # 平移 x 到钢板坐标系 (-575~575)
    x_shifted = x - x.mean()
    # 检查 Y 方向是否需要平移（如果 y 范围明显偏离中线）
    y_range = y.max() - y.min()
    if y_range < 50:  # 只有 Y 条带数据，居中显示
        y_center = (y.max() + y.min()) / 2
        if abs(y_center) > 1:  # 偏离中心，平移
            y_shifted = y - y_center
        else:
            y_shifted = y
    else:
        y_shifted = y

    mesh = stl_mesh.Mesh(np.zeros(n_faces, dtype=stl_mesh.Mesh.dtype))

    face_i = 0
    for i in range(nx - 1):
        for j in range(ny - 1):
            # 四个顶点（使用平移后的坐标）
            p1 = (x_shifted[i],  y_shifted[j],    z_scaled[j, i])
            p2 = (x_shifted[i+1], y_shifted[j],   z_scaled[j, i+1])
            p3 = (x_shifted[i+1], y_shifted[j+1], z_scaled[j+1, i+1])
            p4 = (x_shifted[i],   y_shifted[j+1], z_scaled[j+1, i])

            # 两个三角面
            mesh.vectors[face_i] = [p1, p2, p3]
            mesh.vectors[face_i + 1] = [p1, p3, p4]
            face_i += 2

    return mesh


def generate_colored_obj(x: np.ndarray, y: np.ndarray, z: np.ndarray,
                          filepath: str,
                          z_scale: float = DEFAULT_Z_SCALE,
                          z_offset: float = DEFAULT_Z_OFFSET,
                          lift_off: float = DEFAULT_LIFT_OFF):
    """
    导出带颜色映射的 OBJ 文件（可导入 Blender）。

    OBJ 格式说明:
      - v x y z   顶点坐标
      - vt u v    纹理坐标 (这里用 Bz 值)
      - f v1/vt1 v2/vt2 v3/vt3  面
    """
    nx, ny = len(x), len(y)
    n_faces = 2 * (nx - 1) * (ny - 1)
    z_scaled = z_offset + lift_off + z * z_scale

    # Bz 值归一化到 0~1 用于颜色映射
    z_min, z_max = z.min(), z.max()
    z_range = z_max - z_min if z_max > z_min else 1.0
    z_norm = (z - z_min) / z_range  # 0~1

    # 平移 x 到钢板坐标系
    x_shifted = x - x.mean()
    y_range = y.max() - y.min()
    if y_range < 50:
        y_center = (y.max() + y.min()) / 2
        y_shifted = y - y_center if abs(y_center) > 1 else y
    else:
        y_shifted = y

    os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)

    with open(filepath, 'w') as f:
        f.write(f"# MFL 3D Surface\n")
        f.write(f"# nx={nx} ny={ny}\n")
        f.write(f"# z_scale={z_scale} z_offset={z_offset} lift_off={lift_off}\n")
        f.write(f"# Bz range: {z_min:.6f} ~ {z_max:.6f} V\n\n")

        # 写顶点（使用平移后的坐标）
        for j in range(ny):
            for i in range(nx):
                f.write(f"v {x_shifted[i]:.2f} {y_shifted[j]:.2f} {z_scaled[j,i]:.4f}\n")

        # 写纹理坐标 (Bz 归一化值)
        for j in range(ny):
            for i in range(nx):
                f.write(f"vt {z_norm[j,i]:.6f} 0.0\n")

        # 写面
        for i in range(nx - 1):
            for j in range(ny - 1):
                # 顶点索引（OBJ 从1开始）
                idx = lambda i, j: j * nx + i + 1
                v1 = idx(i, j)
                v2 = idx(i+1, j)
                v3 = idx(i+1, j+1)
                v4 = idx(i, j+1)
                f.write(f"f {v1}/{v1} {v2}/{v2} {v3}/{v3}\n")
                f.write(f"f {v1}/{v1} {v3}/{v3} {v4}/{v4}\n")

    print(f"  ✅ OBJ 已导出: {filepath} ({os.path.getsize(filepath)//1024}KB)")


class MeshGenerator:
    """3D 网格生成器"""

    def __init__(self, z_scale: float = DEFAULT_Z_SCALE,
                 z_offset: float = DEFAULT_Z_OFFSET,
                 lift_off: float = DEFAULT_LIFT_OFF):
        """
        参数:
            z_scale: Bz 幅值放大倍数 (mm/V)，默认 200
            z_offset: 曲面底边在钢板顶面上的高度 (mm)
            lift_off: 传感器 lift-off (mm)
        """
        self.z_scale = z_scale
        self.z_offset = z_offset
        self.lift_off = lift_off
        self.mesh = None
        self.x = None
        self.y = None
        self.z = None

    def build_from_grid(self, x: np.ndarray, y: np.ndarray, z: np.ndarray):
        """
        从 2D 网格构建三角网格。

        参数:
            x: (nx,) — x 坐标 (mm)
            y: (ny,) — y 坐标 (mm)
            z: (ny, nx) — Bz 值 (V)
        """
        self.x = x
        self.y = y
        self.z = z
        self.mesh = grid_to_mesh(x, y, z, self.z_scale,
                                  self.z_offset, self.lift_off)
        print(f"  构建网格: {len(x)}×{len(y)} → {len(self.mesh.vectors)//2} 四边形"
              f" / {len(self.mesh.vectors)} 三角面")
        print(f"  Z 范围: {self.z_offset+self.lift_off+z.min()*self.z_scale:.2f} ~"
              f" {self.z_offset+self.lift_off+z.max()*self.z_scale:.2f} mm")

    def save_stl(self, filepath: str):
        """保存为 STL 文件"""
        filepath = str(filepath)
        os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
        self.mesh.save(filepath)
        print(f"  ✅ STL 已导出: {filepath} ({os.path.getsize(filepath)//1024}KB)")

    def save_binary_stl(self, filepath: str):
        """保存为二进制 STL（更小）"""
        filepath = str(filepath)
        os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
        self.mesh.save(filepath)
        print(f"  ✅ STL (binary) 已导出: {filepath} ({os.path.getsize(filepath)//1024}KB)")

    def save_obj(self, filepath: str):
        """保存为带颜色映射的 OBJ"""
        generate_colored_obj(self.x, self.y, self.z,
                              filepath, self.z_scale,
                              self.z_offset, self.lift_off)

    def load_from_npz(self, npz_path: str):
        """从 NPZ 文件加载网格"""
        x, y, z = load_grid_from_npz(npz_path)
        self.build_from_grid(x, y, z)
        return self

    def summary(self):
        """打印网格摘要"""
        if self.mesh is None:
            print("未加载网格")
            return

        area = np.sum(self.mesh.areas)
        volume = 0  # 曲面没有体积
        print(f"\n{'=' * 40}")
        print("3D 网格摘要")
        print(f"{'=' * 40}")
        print(f"  三角面: {len(self.mesh.vectors)}")
        print(f"  总面积: {area:.1f} mm²")
        print(f"  Z 范围: {self.mesh.z.min():.2f} ~ {self.mesh.z.max():.2f} mm")
        print(f"  X 范围: {self.mesh.x.min():.2f} ~ {self.mesh.x.max():.2f} mm")
        print(f"  Y 范围: {self.mesh.y.min():.2f} ~ {self.mesh.y.max():.2f} mm")
