"""
验证数据加载结果：绘制1D信号图确认数据正确性。
"""
import sys
sys.path.insert(0, '.')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from src.data_loader import MFLDataset

ds = MFLDataset("D:/磁探伤/MFL_dataset")
ds.load([1, 6])

fig, axes = plt.subplots(3, 2, figsize=(16, 10))

labels = {1: "低速 (<0.3 m/s)", 6: "高速 (~2 m/s)"}

for col, idx in enumerate([1, 6]):
    ax = axes[0, col]
    # 原始Bz信号
    x = ds.position_mm[idx]
    bz = ds.channels[idx]['Bz1'][:, 5]  # 中心通道
    vel = ds.velocity_ms[idx]
    ax.plot(x, bz, 'b-', linewidth=0.8)
    ax.set_title(f"文件{idx} - {labels[idx]}\n原始Bz（中心通道）")
    ax.set_xlabel("位置 (mm)")
    ax.set_ylabel("Bz (V)")
    ax.grid(True, alpha=0.3)

    # 速度曲线
    ax2 = axes[1, col]
    ax2.plot(x, vel, 'r-', linewidth=0.8)
    ax2.set_title("扫描速度")
    ax2.set_xlabel("位置 (mm)")
    ax2.set_ylabel("速度 (m/s)")
    ax2.grid(True, alpha=0.3)

    # 速度补偿后的Bz
    ax3 = axes[2, col]
    pos, y_pos, bz_grid = ds.get_xyz_grid(idx)
    bz_comp = bz_grid[:, 5]
    ax3.plot(x, bz_comp, 'g-', linewidth=0.8)
    ax3.set_title("速度补偿后Bz")
    ax3.set_xlabel("位置 (mm)")
    ax3.set_ylabel("Bz (V)")
    ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("output/figures/validate_ingestion.png", dpi=150)
print("✅ 验证图已保存: output/figures/validate_ingestion.png")
print(f"  文件1 位置: {ds.position_mm[1][0]:.0f}~{ds.position_mm[1][-1]:.0f} mm")
print(f"  文件6 位置: {ds.position_mm[6][0]:.0f}~{ds.position_mm[6][-1]:.0f} mm")
