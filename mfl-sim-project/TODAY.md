# 2026-07-31 开发日志

## 完成进度: Step 01-05 / 15 (33%)

---

## 项目概览

搭建开源 MFL 磁仿真平台 `mfl-sim`，目标：**设计材料 → 施加磁场 → FEM 仿真漏磁 → 提取信号 → 验证分析**。

## 今日完成

### Step-01: 项目脚手架
- `mfl_sim/` Python 包骨架
- `config.py`: 8 个 dataclass — PlateConfig, DefectConfig, MaterialConfig, MagnetizerConfig, SensorConfig, MeshConfig, SolverConfig, SimulationConfig
- `pyproject.toml`: 依赖 numpy, scipy, matplotlib, ngsolve
- Streamlit Web UI 启动 (`streamlit run app.py`)
- 15 个测试通过

### Step-02: 材料系统
- `material.py`: BHCurve 类 — 从 CSV 加载 BH 曲线, 提供 mu_r(B), nu(B), H(B), B(H) 插值
- MaterialDatabase: 自动发现并加载 data/ 目录下所有 `bh_*.csv`
- 3 种内置钢材:
  - **1018**: eng-tips FEA 材料库实测数据 (13 点, 0-2.43T)
  - **S355**: Brauer 2014 专著 1020 annealed 公式 (41 点)
  - **Q235**: Brauer 2014 专著 1010 annealed 公式 (41 点)
- B² 空间三次样条插值, B→H→B 往返误差 < 0.07%
- 24 个测试通过

### Step-03: 几何构建器
- `geometry.py`: OCC (OpenCASCADE) 参数化 CSG 建模
  - `build_plate_solid()`: 钢板 Box
  - `build_defect_cavity()`: 3 种缺陷 (slot/hole/pit)
  - `build_domain()`: 钢板 - 缺陷 + 空气域 = Compound
  - `export_step()`: STEP 导出
  - `export_stl()`: STL 导出
- **STL 3D 模型导出**: UI 参数 → OCC 几何 → 网格化 → STL 文件 → 拖入 Blender
- 修复坐标系统 bug (槽位置偏移 plate.length/2)
- 流线 STL 生成: 独立子进程避免 NGSolve 状态污染
- 文件名带时间戳, 历史文件列表
- 14 个测试通过

### Step-04: 网格生成器
- `mesh.py`: Netgen 四面体网格生成
  - `generate_fem_mesh()`: OCC Compound → 四面体
  - `mesh_stats()`: 单元数/节点数/域数
  - `plot_mesh_slice()`: 剖面可视化
- 实测: 54 万单元 (含空气域)
- 4 个测试通过

### Step-05: 线性求解器
- `solver.py`: MagnetostaticSolver 类
  - HCurl (Nédélec) 棱边单元, order 1/2
  - 弱形式: ∫ ν curl(A)·curl(v) dΩ = 0
  - Dirichlet BC: 远场面设 A_tan = A_ext_tan (均匀外场)
  - 材料系数: 坐标判断 steel/air
  - B = curl(A) 后处理
- 自检: 353 单元, 648 dof, Bx(中心) = 0.0377 T = μ₀×H₀ ✓

---

## 项目结构

```
mfl-sim-project/
  mfl_sim/
    __init__.py        # v0.5.0
    config.py          # 8 dataclass, 所有可调参数
    material.py        # BHCurve + MaterialDatabase
    geometry.py        # OCC 3D 几何 + STL/STEP 导出
    mesh.py            # 四面体网格生成
    solver.py          # FEM 磁静力学求解器
    stl_writer.py      # 独立子进程 STL 生成
    data/
      bh_S355.csv      # S355 BH 曲线 (Brauer 2014)
      bh_Q235.csv      # Q235 BH 曲线 (Brauer 2014)
      bh_1018.csv      # 1018 BH 曲线 (eng-tips FEA)
  tests/
    test_config.py     # 15 tests
    test_material.py   # 24 tests
    test_geometry.py   # 14 tests
    test_mesh.py       # 4 tests
  app.py               # Streamlit Web UI
  output/              # STL 3D 模型输出
  pyproject.toml
  README.md
```

## 数据流

```
UI (Streamlit)
  ↓ 参数调整
SimulationConfig (8 dataclass)
  ↓
  ├─ geometry.py: OCC 3D 建模
  ├─ mesh.py: 四面体网格
  ├─ material.py: BH 曲线
  └─ solver.py: FEM 求解
      ↓
  B = curl(A) → 传感器提取 → 可视化
```

## 技术选型

| 组件 | 选型 | 理由 |
|------|------|------|
| FEM 引擎 | NGSolve 6.2 | Python 原生, HCurl 单元天然电磁场 |
| 几何建模 | NGSolve OCC | 参数化 CSG, 无需外部 CAD |
| 网格 | Netgen (NGSolve 内置) | 四面体自适应 |
| 可视化 | matplotlib + Streamlit | 静态图 + 交互式 UI |
| 3D 导出 | STL (Blender) / STEP (CAD) | 通用格式 |

## GitHub 分支

| 分支 | 状态 |
|------|------|
| `step-01-project-scaffold` | ✅ 已推送 |
| `step-02-material-system` | ✅ 已推送 |
| `step-03-geometry-builder` | ✅ 已推送 |
| `step-04-mesh-generator` | ✅ 已推送 |
| `step-05-linear-solver` | ✅ 已推送 |

## 遇到并解决的问题

1. **Unicode 角标显示为方块**: matplotlib 默认字体不支持 → 改用 `$\mu_r$` LaTeX
2. **STL 坐标偏移**: 钢板 center_at_origin 但槽用绝对坐标 → x_occ = x_center - L/2
3. **STL 间歇性失败**: NGSolve 在 Streamlit 进程内状态污染 → 独立子进程
4. **子进程找不到模块**: PYTHONPATH 未传递 → 在 subprocess.run 中设置 env

## 待完成 (明天)

- [ ] **Step-06**: 非线性求解器 (BH 曲线 + Newton 迭代)
- [ ] **Step-07**: 场提取器 (传感器位置 B 场提取)
- [ ] **Step-08**: 仿真编排器 (全流程自动化)
- [ ] **Step-09**: 验证体系 (解析解对比 + 网格收敛性)
- [ ] **Step-10**: 可视化 (Bz 热力图 + 剖面 + 3D)
- [ ] **Step-11**: CLI 命令行接口
- [ ] **Step-12**: 示例库
- [ ] **Step-13**: Streamlit UI 完善 (求解结果展示)
- [ ] **Step-14**: 文档打磨
- [ ] **Step-15**: PyPI 发布

## 启动方式

```bash
cd D:\磁探伤\mfl-sim-project
streamlit run app.py
# 浏览器打开 http://localhost:8501
```
