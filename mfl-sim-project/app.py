"""mfl-sim Web UI — 基于 Streamlit 的交互式磁仿真配置界面

运行方式:
    cd mfl-sim-project
    pip install streamlit
    streamlit run app.py
"""

import sys
from pathlib import Path

# 确保能导入 mfl_sim 包
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from mfl_sim.config import (
    SimulationConfig,
    PlateConfig,
    DefectConfig,
    MaterialConfig,
    MagnetizerConfig,
    SensorConfig,
    MeshConfig,
    SolverConfig,
)

st.set_page_config(
    page_title="mfl-sim · 磁仿真平台",
    page_icon="🧲",
    layout="wide",
)

# ============================================================
# 标题
# ============================================================
st.title("🧲 mfl-sim · 磁通量泄漏仿真平台")
st.caption("在左侧面板调整参数，右侧实时预览 — 无需写代码")

# ============================================================
# 侧边栏：所有参数
# ============================================================
with st.sidebar:
    st.header("🔧 参数配置")

    # ---- 钢板 ----
    st.subheader("📏 钢板几何")
    plate_length = st.slider("长度 (mm)", 50, 1200, 200, 10, key="pl")
    plate_width = st.slider("宽度 (mm)", 20, 500, 100, 10, key="pw")
    plate_thickness = st.slider("厚度 (mm)", 4, 50, 10, 1, key="pt")

    # ---- 缺陷 ----
    st.subheader("🕳️ 缺陷列表")
    n_defects = st.number_input("缺陷数量", 0, 10, 2, key="nd")

    defects_raw = []
    for i in range(n_defects):
        with st.expander(f"缺陷 #{i+1}", expanded=(i < 3)):
            dtype = st.selectbox("类型", ["slot", "hole", "pit"], key=f"dt_{i}")
            xc = st.slider("X 中心 (mm)", 10.0, plate_length - 10.0, 80.0 + i * 60.0, 5.0, key=f"dx_{i}")
            yc = st.slider("Y 中心 (mm)", -plate_width / 2 + 5.0, plate_width / 2 - 5.0, 0.0, 1.0, key=f"dy_{i}")
            depth = st.slider("深度 (mm)", 0.5, float(plate_thickness) - 0.5, 5.0, 0.5, key=f"dd_{i}")
            if dtype == "slot":
                lx = st.slider("槽长 X (mm)", 2.0, 80.0, 20.0, 1.0, key=f"dlx_{i}")
                wy = st.slider("槽宽 Y (mm)", 0.5, 20.0, 2.0, 0.5, key=f"dwy_{i}")
                dia = 10.0
            else:
                lx = 10.0
                wy = 10.0
                dia = st.slider("直径 (mm)", 1.0, 40.0, 10.0, 1.0, key=f"ddia_{i}")
            defects_raw.append(
                {"type": dtype, "x_center": xc, "y_center": yc,
                 "depth": depth, "length_x": lx, "width_y": wy, "diameter": dia}
            )

    # ---- 材料 ----
    st.subheader("🧪 材料")
    mat_name = st.selectbox("钢材类型", ["S355", "Q235", "1018", "SS400", "custom"], key="mat")
    mat_linear_mu = st.slider("线性 μr (近似)", 10, 5000, 500, 10, key="mu",
                              help="仅在不使用 BH 曲线时有效。真实钢材 μr 随 B 变化，这是近似值。")

    # ---- 磁场 ----
    st.subheader("⚡ 外加磁场")
    mag_type = st.selectbox("磁化方式", ["uniform", "yoke", "permanent_magnet"], key="magt")
    mag_dir = st.selectbox("磁场方向", ["x", "y"], key="magd")
    mag_h = st.slider("磁场强度 H (kA/m)", 1, 100, 30, 1, key="magh",
                      help="30 kA/m ≈ 0.038 T in air。钢板内部磁场会高得多。")
    if mag_type == "yoke":
        mag_pole = st.slider("磁极间距 (mm)", 20, 200, 80, 5)

    # ---- 传感器 ----
    st.subheader("📡 虚拟传感器")
    sen_channels = st.slider("通道数", 1, 32, 10, 1, key="sch")
    sen_spacing = st.slider("通道间距 (mm)", 0.5, 10.0, 2.5, 0.5, key="ssp")
    sen_lift_off = st.slider("提离高度 (mm)", 0.1, 10.0, 1.0, 0.1, key="slo",
                             help="传感器离钢板顶面的距离")
    sen_step = st.slider("扫描步长 (mm)", 0.1, 5.0, 0.5, 0.1, key="sst",
                         help="越小分辨率越高，但提取越慢")
    sen_comp = st.multiselect("测量分量", ["Bx", "By", "Bz"], ["Bz"], key="scmp")
    if not sen_comp:
        sen_comp = ["Bz"]

    # ---- 网格 ----
    with st.expander("🔬 网格参数 (高级)"):
        mesh_steel = st.slider("钢板 maxh (mm)", 0.5, 10.0, 2.0, 0.5, key="mst")
        mesh_defect = st.slider("缺陷 maxh (mm)", 0.1, 5.0, 0.5, 0.1, key="mde")
        mesh_air = st.slider("空气 maxh (mm)", 2.0, 50.0, 10.0, 1.0, key="mai")
        mesh_order = st.selectbox("单元阶次", [1, 2], index=1, key="mor")

    # ---- 求解器 ----
    with st.expander("⚙️ 求解器 (高级)"):
        sol_max_iter = st.slider("最大迭代", 10, 200, 50, 10, key="sit")
        sol_tol = st.select_slider("收敛容限", [1e-8, 1e-7, 1e-6, 1e-5, 1e-4], value=1e-6, key="stol")
        sol_damp = st.slider("阻尼系数", 0.1, 1.0, 0.7, 0.05, key="sdamp")

# ============================================================
# 右侧主区域：预览 + 校验
# ============================================================

col1, col2 = st.columns([3, 2])

with col1:
    st.subheader("📐 几何预览")

    def draw_geometry_preview(config):
        """用 matplotlib 画钢板 + 缺陷的俯视图和侧视图"""
        fig, (ax_top, ax_side) = plt.subplots(1, 2, figsize=(10, 4),
                                               gridspec_kw={'width_ratios': [1, 0.6]})
        p = config.plate

        # ---- 俯视图 ----
        ax_top.set_title("俯视图 (Top View)")
        # 钢板轮廓
        rect = patches.Rectangle((0, -p.width / 2), p.length, p.width,
                                  fill=True, facecolor='#d4d4d4', edgecolor='black', linewidth=2, alpha=0.6)
        ax_top.add_patch(rect)

        # 缺陷
        colors = plt.cm.tab10.colors
        for i, d in enumerate(config.defects):
            color = colors[i % len(colors)]
            if d.type == "slot":
                rect_d = patches.Rectangle(
                    (d.x_center - d.length_x / 2, d.y_center - d.width_y / 2),
                    d.length_x, d.width_y,
                    fill=True, facecolor=color, edgecolor='darkred', linewidth=1.5, alpha=0.8
                )
            elif d.type == "hole":
                rect_d = patches.Circle((d.x_center, d.y_center), d.diameter / 2,
                                         fill=True, facecolor=color, edgecolor='darkred', linewidth=1.5, alpha=0.8)
            else:  # pit
                rect_d = patches.Circle((d.x_center, d.y_center), d.diameter / 2,
                                         fill=True, facecolor=color, edgecolor='darkred', linewidth=1.5, alpha=0.8,
                                         linestyle='--')
            ax_top.add_patch(rect_d)
            ax_top.annotate(f"#{i+1}\n{d.depth}mm", (d.x_center, d.y_center),
                            ha='center', va='center', fontsize=8, fontweight='bold', color='white')

        # 传感器扫描面 (虚线)
        if config.sensor.scan_start is not None and config.sensor.scan_end is not None:
            y_half = (config.sensor.n_channels - 1) * config.sensor.channel_spacing / 2
            rect_sen = patches.Rectangle(
                (config.sensor.scan_start, -y_half),
                config.sensor.scan_end - config.sensor.scan_start, 2 * y_half,
                fill=False, edgecolor='blue', linewidth=1, linestyle='--', alpha=0.5
            )
            ax_top.add_patch(rect_sen)
            # 画传感器点
            for ch in range(config.sensor.n_channels):
                y_ch = -y_half + ch * config.sensor.channel_spacing
                ax_top.plot([config.sensor.scan_start, config.sensor.scan_end],
                            [y_ch, y_ch], 'b-', linewidth=0.3, alpha=0.3)
        ax_top.set_xlim(-10, p.length + 10)
        ax_top.set_ylim(-p.width / 2 - 20, p.width / 2 + 20)
        ax_top.set_xlabel("X (mm) — 扫描方向")
        ax_top.set_ylabel("Y (mm)")
        ax_top.set_aspect('equal')
        ax_top.grid(True, alpha=0.3)

        # ---- 侧视图 ----
        ax_side.set_title("侧视图 (Side View, Y=0)")
        # 钢板
        rect_side = patches.Rectangle((0, -p.thickness), p.length, p.thickness,
                                       fill=True, facecolor='#d4d4d4', edgecolor='black', linewidth=2, alpha=0.6)
        ax_side.add_patch(rect_side)

        # 缺陷 (侧视图只画 X 剖面)
        for i, d in enumerate(config.defects):
            color = colors[i % len(colors)]
            if abs(d.y_center) < d.width_y / 2 + 5 or d.type in ("hole", "pit"):
                if d.type == "slot":
                    rect_d_side = patches.Rectangle(
                        (d.x_center - d.length_x / 2, -p.thickness),
                        d.length_x, d.depth,
                        fill=True, facecolor=color, edgecolor='darkred', linewidth=1.5, alpha=0.8
                    )
                else:
                    half = d.diameter / 2
                    rect_d_side = patches.Rectangle(
                        (d.x_center - half, -p.thickness),
                        d.diameter, d.depth,
                        fill=True, facecolor=color, edgecolor='darkred', linewidth=1.5, alpha=0.8
                    )
                ax_side.add_patch(rect_d_side)

        # 传感器面
        ax_side.axhline(y=config.sensor.lift_off, color='blue', linestyle='--', linewidth=1, alpha=0.7)
        ax_side.text(p.length / 2, config.sensor.lift_off + 0.5,
                     f'传感器面 (z={config.sensor.lift_off}mm)',
                     ha='center', fontsize=8, color='blue', alpha=0.7)

        # 磁化方向箭头
        mid_x, mid_y = p.length / 2, p.thickness / 2 + 15
        if config.magnetizer.direction == "x":
            ax_side.annotate("", xy=(mid_x + 40, mid_y), xytext=(mid_x - 40, mid_y),
                             arrowprops=dict(arrowstyle='->', color='red', lw=2))
            ax_side.text(mid_x, mid_y + 3, f"H={config.magnetizer.h_field/1000:.0f} kA/m",
                         ha='center', fontsize=9, color='red')
        else:
            ax_top.annotate("", xy=(mid_x, mid_y + 40), xytext=(mid_x, mid_y - 40),
                            arrowprops=dict(arrowstyle='->', color='red', lw=2))
            ax_top.text(mid_x + 15, mid_y, f"H={config.magnetizer.h_field/1000:.0f} kA/m",
                        ha='center', fontsize=9, color='red')

        ax_side.set_xlim(-10, p.length + 10)
        ax_side.set_ylim(-p.thickness - 10, p.thickness + 25)
        ax_side.set_xlabel("X (mm)")
        ax_side.set_ylabel("Z (mm)")
        ax_side.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig


# ---- 构建配置并校验 ----
try:
    config = SimulationConfig(
        plate=PlateConfig(length=plate_length, width=plate_width, thickness=plate_thickness),
        defects=[
            DefectConfig(
                type=d["type"], x_center=d["x_center"], y_center=d["y_center"],
                depth=d["depth"], length_x=d["length_x"],
                width_y=d["width_y"], diameter=d["diameter"],
            )
            for d in defects_raw
        ],
        material=MaterialConfig(name=mat_name, linear_mu_r=mat_linear_mu),
        magnetizer=MagnetizerConfig(type=mag_type, direction=mag_dir, h_field=mag_h * 1000,
                                     pole_spacing=mag_pole if mag_type == "yoke" else 80.0),
        sensor=SensorConfig(
            n_channels=sen_channels, channel_spacing=sen_spacing,
            lift_off=sen_lift_off, scan_step=sen_step,
            measure_components=tuple(sen_comp),
        ),
        mesh=MeshConfig(maxh_steel=mesh_steel, maxh_defect=mesh_defect,
                         maxh_air=mesh_air, order=mesh_order),
        solver=SolverConfig(max_iterations=sol_max_iter, tolerance=sol_tol, damping=sol_damp),
    )

    # 校验通过 → 绿框
    st.success("✅ 参数校验通过 — 配置合法")

    # 画几何预览
    fig = draw_geometry_preview(config)
    st.pyplot(fig)
    plt.close(fig)

except ValueError as e:
    # 校验失败 → 红框
    st.error(f"❌ 参数校验失败: {e}")

with col2:
    st.subheader("📋 配置摘要")

    if 'config' in locals():
        st.markdown(f"""
| 参数 | 值 |
|------|-----|
| 钢板 | {config.plate.length}×{config.plate.width}×{config.plate.thickness} mm |
| 缺陷数 | {len(config.defects)} |
| 材料 | {config.material.name} (μr≈{config.material.linear_mu_r}) |
| 磁化 | {config.magnetizer.type}, H={config.magnetizer.h_field/1000:.0f} kA/m, {config.magnetizer.direction}方向 |
| 传感器 | {config.sensor.n_channels}通道, 间距{config.sensor.channel_spacing}mm, 提离{config.sensor.lift_off}mm |
| 扫描 | {config.sensor.scan_start:.0f}–{config.sensor.scan_end:.0f}mm, 步长{config.sensor.scan_step}mm |
| 扫描点数 | {int((config.sensor.scan_end - config.sensor.scan_start) / config.sensor.scan_step)} |
| 网格 | 钢={config.mesh.maxh_steel}mm, 缺陷={config.mesh.maxh_defect}mm, 空气={config.mesh.maxh_air}mm, order={config.mesh.order} |
| 求解 | max_iter={config.solver.max_iterations}, tol={config.solver.tolerance}, damp={config.solver.damping} |
        """)

    # 导出按钮
    st.subheader("💾 导出配置")
    st.download_button(
        label="📥 下载 JSON 配置",
        data=config.__repr__(),
        file_name="mfl_config.json",
        mime="application/json",
        disabled=True,  # Step-08 后启用
    )

    st.caption("导出功能将在 Step-08 启用")

# ============================================================
# 底部状态
# ============================================================
st.divider()
st.caption("mfl-sim v0.1.0 · 当前阶段: Step-01 (配置系统) · 仿真功能开发中")
