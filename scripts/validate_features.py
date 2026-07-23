"""
验证缺陷特征提取模块。

测试:
  1. 从梯度信号检测缺陷位置
  2. 用 230mm 间距校准位置轴
  3. 提取峰峰值、峰间距等特征
  4. 检查深度→峰峰值关系是否符合预期
  5. 和已知缺陷位置对比精度
"""
import sys
sys.path.insert(0, '.')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.data_loader import MFLDataset
from src.feature_extractor import (
    detect_defects_from_gradient,
    calibrate_position_from_defects,
    DefectFinder
)
from src.config import SLOT_DEPTHS, SLOT_SPACING

print("=" * 50)
print("缺陷特征提取验证")
print("=" * 50)

# 1. 加载数据
ds = MFLDataset("D:/磁探伤/MFL_dataset")
ds.load([1, 6])

# 2. 位置校准测试
print("\n--- 2. 位置校准 ---")
for file_idx in [1, 6]:
    raw = ds.raw_data[file_idx]
    print(f"\n文件 {file_idx}:")

    result = calibrate_position_from_defects(raw, channel=5)
    if result:
        pos_cal, coeffs = result
        # 检查4个缺陷应该在大致 230/460/690/920mm 位置
        # 用梯度法检测
        defects = detect_defects_from_gradient(raw, channel=5)
        if defects is not None:
            print(f"  检测到的采样点索引: {defects}")
            print(f"  对应的校准位置(mm): {[f'{pos_cal[d]:.0f}' for d in defects]}")

            # 计算误差
            expected = np.arange(len(defects)) * SLOT_SPACING
            actual = np.array([pos_cal[d] for d in defects])
            errors = actual - expected
            print(f"  期望位置(mm): {[f'{e:.0f}' for e in expected]}")
            print(f"  误差(mm): {[f'{e:.0f}' for e in errors]}")
            print(f"  平均误差: {np.mean(np.abs(errors)):.1f} mm")
    else:
        print("  校准失败")

# 3. 特征提取测试
print("\n--- 3. 特征提取 ---")

for file_idx in [1]:
    raw = ds.raw_data[file_idx]
    bz = ds.channels[file_idx]['Bz1'][:, 5]  # 中心通道

    # 先用默认位置
    pos_default = ds.position_mm[file_idx]

    # 再用校准位置
    cal_result = calibrate_position_from_defects(raw, channel=5)

    # 使用默认位置的特征提取
    print(f"\n文件 {file_idx} (使用默认位置):")
    finder = DefectFinder(pos_default, bz)
    features = finder.find_all(4)
    print(finder.summary())

    # 如果有校准位置，对比一下
    if cal_result:
        pos_cal, _ = cal_result
        # 校准后的 Bz 需去基线
        from scipy import signal
        b, a = signal.butter(4, 0.001, 'high')
        bz_ac = signal.filtfilt(b, a, bz)

        # 简单验证: 在校准位置找最高和最低Bz值
        print(f"\n文件 {file_idx} (使用校准位置) - 峰值验证:")
        for i, depth in enumerate(SLOT_DEPTHS):
            cx = i * SLOT_SPACING
            # 在 cx±30mm 范围内搜索峰值
            mask = (pos_cal > cx - 30) & (pos_cal < cx + 30)
            if mask.sum() > 0:
                seg = bz_ac[mask]
                pp = seg.max() - seg.min()
                print(f"  缺陷 {depth}mm (x≈{cx:.0f}mm): "
                      f"峰峰值={pp:.4f}V, "
                      f"正峰={seg.max():.4f}V, "
                      f"负峰={seg.min():.4f}V")

# 4. 校准结果可视化
print("\n--- 4. 生成标定对比图 ---")

fig, axes = plt.subplots(2, 1, figsize=(14, 8))

for row, file_idx in enumerate([1, 6]):
    ax = axes[row]
    raw = ds.raw_data[file_idx]
    bz_center = ds.channels[file_idx]['Bz1'][:, 5]
    cal_result = calibrate_position_from_defects(raw, channel=5)

    if cal_result:
        pos_cal, _ = cal_result

        # 去基线
        from scipy import signal
        b, a = signal.butter(4, 0.001, 'high')
        bz_ac = signal.filtfilt(b, a, bz_center)

        # 只画 50~1000mm 范围
        mask = (pos_cal > 50) & (pos_cal < 1000)
        ax.plot(pos_cal[mask], bz_ac[mask], 'b-', lw=1)

        # 标记期望缺陷位置
        for i, depth in enumerate(SLOT_DEPTHS):
            cx = i * SLOT_SPACING
            ax.axvline(x=cx, color='r', linestyle='--', alpha=0.4)
            ax.text(cx, ax.get_ylim()[1]*0.85, f'{depth}mm',
                    ha='center', fontsize=9, color='r',
                    bbox=dict(facecolor='white', alpha=0.7, pad=1))

        ax.set_title(f'File {file_idx} - Calibrated Position, Bz (AC)')
        ax.set_xlabel('Position (mm)')
        ax.set_ylabel('Bz (V)')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(50, 1000)
    else:
        ax.text(0.5, 0.5, 'Calibration failed', ha='center')

plt.tight_layout()
plt.savefig('output/figures/calibration_result.png', dpi=150)
print("  ✅ 标定结果图: output/figures/calibration_result.png")

print("\n✅ 特征提取验证完成")
