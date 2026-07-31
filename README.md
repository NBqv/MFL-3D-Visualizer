# mfl-sim

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://python.org)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**开源 MFL 磁通量泄漏 FEM 仿真平台**

设计钢板材料 → 施加磁场 → 仿真漏磁现象 → 提取传感器信号 → 分析验证

## 安装

```bash
pip install mfl-sim
```

## 5 分钟快速开始

```python
from mfl_sim.config import SimulationConfig, PlateConfig, DefectConfig, MagnetizerConfig
from mfl_sim.runner import run_simulation  # Step-08 实现

# 1. 定义模型
config = SimulationConfig(
    plate=PlateConfig(length=200, width=100, thickness=10),
    defects=[
        DefectConfig(type="slot", x_center=80, depth=5, length_x=20, width_y=2),
        DefectConfig(type="slot", x_center=140, depth=3, length_x=15, width_y=2),
    ],
    magnetizer=MagnetizerConfig(type="uniform", direction="x", h_field=30_000),
)

# 2. 运行仿真
result = run_simulation(config)

# 3. 查看结果
print(f"Bz 场形状: {result.bz_grid.shape}")  # (400, 10) — 扫描点 × 通道
result.plot_heatmap("output/heatmap.png")
```

## 项目状态

🚧 开发中 — 当前阶段: Step-01 (项目脚手架)

## 路线图

| 步骤 | 内容 | 状态 |
|------|------|------|
| Step-01 | 项目脚手架 | 🚧 进行中 |
| Step-02 | 材料系统 | ⬜ 待开始 |
| Step-03 | 几何构建器 | ⬜ 待开始 |
| Step-04 | 网格生成器 | ⬜ 待开始 |
| Step-05 | 线性求解器 | ⬜ 待开始 |
| Step-06 | 非线性求解器 | ⬜ 待开始 |
| Step-07 | 场提取器 | ⬜ 待开始 |
| Step-08 | 仿真编排器 | ⬜ 待开始 |
| Step-09 | 验证体系 | ⬜ 待开始 |
| Step-10 | 可视化 | ⬜ 待开始 |
| Step-11 | CLI 接口 | ⬜ 待开始 |
| Step-12 | 示例库 | ⬜ 待开始 |
| Step-13 | Streamlit UI | ⬜ 待开始 |
| Step-14 | 文档打磨 | ⬜ 待开始 |
| Step-15 | PyPI 发布 | ⬜ 待开始 |

## 许可

MIT License — 详见 [LICENSE](LICENSE)
