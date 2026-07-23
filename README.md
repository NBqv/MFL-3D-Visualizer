# MFL-3D-Visualizer

**低成本MFL缺陷检测 2D/3D 可视化和建模工具**

从 MFL（磁漏检测）原始传感器数据重建 2D 磁场分布热力图，并生成 3D 曲面模型用于 Blender 可视化对比。

## 项目结构

```
├── src/
│   ├── config.py              # 全局配置参数
│   ├── data_loader.py         # 读取原始 TXT/CSV 数据
│   ├── reconstructor.py       # 重建 2D 磁场分布
│   ├── mesh_generator.py      # 生成 3D 网格曲面
│   └── blender_integration.py # Blender 对比可视化
├── data/
│   └── far_side/              # MOST Wiedzy 公开数据集 (需下载)
├── models/                    # 钢板参考模型
│   └── steel_plate_3d.blend   # Blender 钢板 3D 模型
├── output/                    # 输出文件
│   ├── figures/               # 热力图/渲染图
│   └── models/                # STL/OBJ 曲面模型
├── scripts/                   # 一键运行脚本
├── requirements.txt
└── README.md
```

## 数据来源

本项目的 MFL 数据集来自 Gdańsk University of Technology 的公开数据集：

- **DOI:** 10.34808/739d-9a94
- **数据:** S355 钢板远侧（背面）缺陷的 MFL 信号
- **传感器:** 霍尔阵列 A1324，10通道 Bx/Bz/梯度
- **缺陷:** 4个矩形槽（2, 4, 6, 8 mm 深度）

## 开发分支

| 分支 | 状态 | 说明 |
|------|------|------|
| `base-project` | ✅ 完成 | 项目骨架 |
| `data-ingestion` | ✅ 完成 | 读取和解析原始数据 → 标准 (x, y, Bz) 格式 |
| `2d-reconstruction` | ⏳ | 重建2D磁场热力图 |
| `3d-surface` | ⏳ | 生成3D曲面模型 |
| `blender-compare` | 📅 | 与钢板模型对照 |
| `defect-features` | 📅 | 提取缺陷特征 |
| `ui-interface` | 📅 | 图形界面（Tkinter） |
| `user-data-adapter` | 📅 | 适配自采集数据 |

## 快速开始

```bash
pip install -r requirements.txt

# 下载数据集
python scripts/download_data.py

# 运行全流程
python run.py
```

## 许可证

MIT License
