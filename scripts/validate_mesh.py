"""
验证 3D 网格生成模块。

流程:
  1. 从重建器加载 2D 网格
  2. 生成 3D 曲面 (STL + OBJ)
  3. 用 Blender 自动叠到钢板模型上对比

用法:
    python scripts/validate_mesh.py
"""
import sys
sys.path.insert(0, '.')

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')

from src.data_loader import MFLDataset
from src.reconstructor import Reconstructor
from src.mesh_generator import MeshGenerator
from src.config import PLATE_LENGTH, PLATE_WIDTH

OUTPUT_DIR = "output/models"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============ 1. 加载并重建数据 ============
print("=" * 50)
print("3D 网格生成验证")
print("=" * 50)

ds = MFLDataset("D:/磁探伤/MFL_dataset")
ds.load([1, 6])

# ============ 2. 生成不同缩放比例的 3D 曲面 ============
for file_idx in [1, 6]:
    print(f"\n--- 文件 {file_idx} ---")

    # 重建 2D 网格
    rec = Reconstructor(channel_spacing=2.5)
    rec.load_data(ds, file_idx, vel_comp=True, n_x=300)
    rec.reconstruct(nx=300, ny=50)

    # 生成 3D 曲面
    gen = MeshGenerator(z_scale=200.0, z_offset=6.0, lift_off=1.0)
    gen.build_from_grid(rec.x_full[0, :], rec.y_full[:, 0], rec.z_full)

    # 导出
    base = os.path.join(OUTPUT_DIR, f"mfl_surface_file{file_idx}")

    # STL（ASCII，通用）
    gen.save_stl(f"{base}_ascii.stl")

    # STL（二进制，体积小）
    gen.save_binary_stl(f"{base}.stl")

    # OBJ（带颜色映射）
    gen.save_obj(f"{base}.obj")

    # 摘要
    gen.summary()

# ============ 3. Y 方向裁剪：只取缺陷区域附近 ============
print("\n--- 裁剪版 (y=±30mm, 只关注缺陷区域) ---")

rec1 = Reconstructor(channel_spacing=2.5)
rec1.load_data(ds, 1, vel_comp=True, n_x=500)

x_full = rec1.x_full[0, :]
y_full = rec1.y_full[:, 0]
z_full = rec1.z_full

# 取 y 在 ±30mm 范围内
y_mask = np.abs(y_full) < 30
x_cropped = x_full
y_cropped = y_full[y_mask]
z_cropped = z_full[y_mask, :]

gen_crop = MeshGenerator(z_scale=200.0, z_offset=6.0, lift_off=1.0)
gen_crop.build_from_grid(x_cropped, y_cropped, z_cropped)
gen_crop.save_binary_stl(os.path.join(OUTPUT_DIR, "mfl_surface_cropped.stl"))
gen_crop.save_obj(os.path.join(OUTPUT_DIR, "mfl_surface_cropped.obj"))

# ============ 4. 不同缩放倍数的对比 ============
print("\n--- 缩放倍数测试 ---")

for scale in [50, 100, 200, 500]:
    gen_test = MeshGenerator(z_scale=scale, z_offset=6.0, lift_off=1.0)
    gen_test.build_from_grid(x_cropped, y_cropped, z_cropped)
    gen_test.save_binary_stl(os.path.join(OUTPUT_DIR, f"mfl_surface_scale{scale}.stl"))

print(f"\n✅ 全部导出完成！")
print(f"   文件在: {OUTPUT_DIR}/")
