"""
验证 2D 重建模块：生成 Bz 热力图和剖面图。

用法:
    python scripts/validate_reconstruction.py

产出:
    output/figures/recon_heatmap_file1.png  — 文件1 热力图（低速）
    output/figures/recon_heatmap_file6.png  — 文件6 热力图（高速）
    output/figures/recon_profile.png         — 中心线剖面对比
    output/figures/recon_combined.png        — 完整对比网格图
"""
import sys
sys.path.insert(0, '.')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import MFLDataset
from src.reconstructor import Reconstructor, plot_heatmap
from src.config import PLATE_LENGTH

# ============ 1. 加载数据 ============
print("加载数据集...")
ds = MFLDataset("D:/磁探伤/MFL_dataset")
ds.load([1, 6])

# ============ 2. 重建热力图 ============
print("\n重建 2D 磁场分布...")

for idx in [1, 6]:
    rec = Reconstructor(channel_spacing=2.5)
    rec.load_data(ds, idx, vel_comp=True, n_x=1000)
    rec.reconstruct(nx=300, ny=50)

    # 保存热力图
    rec.plot_heatmap(f"output/figures/recon_heatmap_file{idx}.png")
    rec.plot_profile(f"output/figures/recon_profile_file{idx}.png")

    # 导出网格数据供后续使用
    rec.export_grid(f"output/figures/recon_grid_file{idx}.npz")

# ============ 3. 文件1 vs 文件6 对比 ============
print("\n生成对比图...")
rec1 = Reconstructor(channel_spacing=2.5)
rec1.load_data(ds, 1, vel_comp=True, n_x=1000)
rec1.reconstruct(nx=300, ny=50)

rec6 = Reconstructor(channel_spacing=2.5)
rec6.load_data(ds, 6, vel_comp=True, n_x=1000)
rec6.reconstruct(nx=300, ny=50)

fig, axes = plt.subplots(3, 2, figsize=(16, 10))
labels = {1: "低速 (<0.3 m/s)", 6: "高速 (~2 m/s)"}
recs = {1: rec1, 6: rec6}

from matplotlib.colors import TwoSlopeNorm

for col, idx in enumerate([1, 6]):
    r = recs[idx]
    # 热力图
    ax = axes[0, col]
    abs_max = max(abs(r.z_full.min()), abs(r.z_full.max()))
    norm = TwoSlopeNorm(vmin=-abs_max, vcenter=0, vmax=abs_max)
    im = ax.pcolormesh(r.x_full, r.y_full, r.z_full,
                       cmap='RdBu_r', norm=norm, shading='auto')
    ax.set_title(f"Bz 热力图 — 文件{idx} ({labels[idx]})")
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_aspect('equal')
    fig.colorbar(im, ax=ax, label='Bz (V)', shrink=0.8)

    # 剖面图
    ax2 = axes[1, col]
    center = r.z[:, r.z.shape[1]//2] if r.z.ndim == 2 else r.z[:, 0]
    ch5 = r.z[:, r.z.shape[1]//2] if r.z.ndim > 1 else r.z
    ax2.plot(r.x, ch5, 'b-', linewidth=1)
    ax2.set_title(f"Bz 中心剖面 — 文件{idx}")
    ax2.set_xlabel("X (mm)")
    ax2.set_ylabel("Bz (V)")
    ax2.grid(True, alpha=0.3)

    # 速度曲线
    ax3 = axes[2, col]
    vel = ds.velocity_ms[idx]
    pos = ds.position_mm[idx]
    ax3.plot(pos, vel, 'r-', linewidth=0.8)
    ax3.set_title(f"扫描速度 — 文件{idx}")
    ax3.set_xlabel("X (mm)")
    ax3.set_ylabel("速度 (m/s)")
    ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("output/figures/recon_combined.png", dpi=150, bbox_inches='tight')
print("  ✅ 保存: output/figures/recon_combined.png")

# ============ 4. 不同Y间距的对比测试 ============
print("\nY间距影响测试...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ci, spacing in enumerate([1.0, 2.5, 5.0]):
    r = Reconstructor(channel_spacing=spacing)
    r.load_data(ds, 1, vel_comp=True, n_x=500)
    r.reconstruct(nx=200, ny=30)

    ax = axes[ci]
    abs_max = max(abs(r.z_full.min()), abs(r.z_full.max())) + 0.001
    norm = TwoSlopeNorm(vmin=-abs_max, vcenter=0, vmax=abs_max)
    im = ax.pcolormesh(r.x_full, r.y_full, r.z_full,
                       cmap='RdBu_r', norm=norm, shading='auto')
    ax.set_title(f"Y间距={spacing}mm")
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_aspect('equal')
    fig.colorbar(im, ax=ax, label='Bz (V)', shrink=0.8)

plt.tight_layout()
plt.savefig("output/figures/recon_yspacing_test.png", dpi=150)
print("  ✅ 保存: output/figures/recon_yspacing_test.png")

print("\n✅ 2D 重建验证完成！")
