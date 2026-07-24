# MFL 3D 可视化工具 v2

**基于 Blender 的 MFL（磁漏检测）缺陷 3D 建模与可视化工具。**

从 MFL 传感器数据直接驱动 Blender 场景生成：钢板模型 + 缺陷标记 + 磁场曲面 + 多角度渲染。

## 项目结构

```
mfl_3d/
├── config.py              # 所有参数集中管理
├── data_loader.py         # 通用数据加载（支持多格式）
├── signal_processor.py    # 信号处理（基线校正、去噪、差分）
├── scene_builder.py       # Blender 3D 场景构建
├── materials.py           # 材质定义
├── render_presets.py      # 渲染预设
├── mfl_visualizer.py      # 主脚本（在 Blender 内运行）
└── run_blender.bat        # Windows 一键运行
MFL_dataset/               # Usarek 2019 数据集
```

## 数据来源

- **Usarek 2019:** S355 钢板远侧缺陷 MFL 信号（10通道 Bx/Bz/梯度，31列TXT）
- **未来:** 支持自研装置 Q235 钢板 51×51 网格扫描数据

## 快速开始

```bash
# Windows: 双击运行
run_blender.bat

# 或命令行:
blender --background --python mfl_3d/mfl_visualizer.py
```
