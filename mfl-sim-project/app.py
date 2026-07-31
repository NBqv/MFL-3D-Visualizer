"""mfl-sim Web UI — 基于 Streamlit 的交互式磁仿真配置界面

运行方式:
    cd mfl-sim-project
    pip install streamlit
    streamlit run app.py
"""

import sys
import os
from pathlib import Path
from datetime import datetime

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
from mfl_sim.material import MaterialDatabase, MU0
import subprocess, json, tempfile

# 中文字体设置
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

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
    db = MaterialDatabase()
    mat_options = db.list_all() + ["custom (线性近似)"]
    mat_name = st.selectbox("钢材类型", mat_options, key="mat")
    if mat_name == "custom (线性近似)":
        mat_name_actual = "custom"
        mat_linear_mu = st.slider("线性 μr (近似)", 10, 5000, 500, 10, key="mu",
                                  help="不使用 BH 曲线，用常数 μr 近似")
    else:
        mat_name_actual = mat_name
        mat_linear_mu = 500  # 不用，但需要传值
        try:
            curve = db.get(mat_name)
            st.caption(f"$\\mu_r$(init)={curve.initial_mu_r:.0f}  $\\mu_r$(max)={curve.max_mu_r:.0f}  $B_{{sat}}$≈{curve.saturation_B:.2f}T")
        except KeyError:
            pass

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
        material=MaterialConfig(name=mat_name_actual, linear_mu_r=mat_linear_mu),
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

# ---- 材料曲线 ----
st.divider()
st.subheader("🧪 材料 BH 曲线")

db = MaterialDatabase()

tab1, tab2, tab3 = st.tabs(["BH 曲线", "μr(B) 曲线", "材料对比"])

with tab1:
    # 当前选中材料的 BH 曲线
    try:
        curve = db.get(mat_name)
    except KeyError:
        curve = None

    fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(10, 4))

    # 所有材料的 BH 曲线 (灰色背景)
    for name in db.list_all():
        c = db.get(name)
        alpha = 1.0 if name == mat_name else 0.2
        lw = 2.5 if name == mat_name else 0.8
        ax1a.plot(c.h_data, c.b_data, '-', label=name, alpha=alpha, linewidth=lw)

    ax1a.set_xlabel("H [A/m]")
    ax1a.set_ylabel("B [T]")
    ax1a.set_title("B-H 磁化曲线")
    ax1a.legend(fontsize=8)
    ax1a.grid(True, alpha=0.3)
    ax1a.set_xlim(0, None)
    ax1a.set_ylim(0, None)

    # 局部放大: 低场区 (膝点之前)
    if curve is not None:
        h_low = curve.h_data[curve.h_data <= 3000]
        b_low = curve.b_data[:len(h_low)]
        ax1b.plot(h_low, b_low, 'o-', color='#2196F3', markersize=5)
        ax1b.set_xlabel("H [A/m]")
        ax1b.set_ylabel("B [T]")
        ax1b.set_title("低场区放大 (膝点之前)")
        ax1b.grid(True, alpha=0.3)
        ax1b.set_xlim(0, None)
        ax1b.set_ylim(0, None)

    plt.tight_layout()
    st.pyplot(fig1)
    plt.close(fig1)

with tab2:
    # μᵣ(B) 曲线
    if curve is not None:
        b_smooth = np.linspace(0.01, curve._b_max * 0.95, 200)
        mu_smooth = curve.mu_r(b_smooth)

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        ax2.plot(b_smooth, mu_smooth, '-', color='#E91E63', linewidth=2)
        ax2.axhline(y=1, color='gray', linestyle=':', alpha=0.5, label='$\mu_r$=1 (真空)')

        # 标注初始 μr
        ax2.annotate(f'初始 $\mu_r$≈{curve.initial_mu_r:.0f}',
                     xy=(0.05, curve.initial_mu_r * 0.9),
                     fontsize=10, color='#E91E63', fontweight='bold')

        ax2.set_xlabel("B [T]")
        ax2.set_ylabel("$\mu_r$ (相对磁导率)")
        ax2.set_title(f"{mat_name} — $\mu_r$(B) 曲线 (磁导率随磁通密度衰减)")
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(0, None)
        ax2.set_ylim(0, None)
        ax2.legend(fontsize=9)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)
    else:
        st.info("选择内置材料 (S355/Q235/1018) 可查看 $\mu_r$(B) 曲线")

with tab3:
    # 材料对比表
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(10, 4))

    colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0']
    for i, name in enumerate(db.list_all()):
        c = db.get(name)
        color = colors[i % len(colors)]
        ax3a.plot(c.h_data, c.b_data, 'o-', label=name, color=color, markersize=4, linewidth=2)

        b_range = np.linspace(0.05, c._b_max * 0.95, 200)
        mu_vals = c.mu_r(b_range)
        ax3b.plot(b_range, mu_vals, '-', label=name, color=color, linewidth=2)

    ax3a.set_xlabel("H [A/m]")
    ax3a.set_ylabel("B [T]")
    ax3a.set_title("BH 曲线对比")
    ax3a.legend()
    ax3a.grid(True, alpha=0.3)

    ax3b.set_xlabel("B [T]")
    ax3b.set_ylabel("$\mu_r$")
    ax3b.set_title("$\mu_r$(B) 对比 (磁导率衰减)")
    ax3b.legend()
    ax3b.grid(True, alpha=0.3)
    ax3b.axhline(y=1, color='gray', linestyle=':', alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)

    # 材料特性表
    st.markdown("### 材料特性对比")
    rows = []
    for name in db.list_all():
        c = db.get(name)
        rows.append({
            "材料": name,
            "初始 μr": f"{c.initial_mu_r:.0f}",
            "最大 μr": f"{c.max_mu_r:.0f}",
            "饱和 B (T)": f"{c.saturation_B:.2f}",
            "数据点数": len(c.h_data),
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)

st.divider()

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
st.subheader("📦 导出 3D 模型")

PROJECT_DIR = Path(__file__).parent
OUTPUT_DIR = PROJECT_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

if "stl_path" not in st.session_state:
    st.session_state.stl_path = None

if st.button("生成 STL 3D 模型", type="primary"):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stl_name = (
        f"plate_{config.plate.length:.0f}x"
        f"{config.plate.width:.0f}x"
        f"{config.plate.thickness:.0f}"
        f"_{len(config.defects)}defects"
        f"_{ts}.stl"
    )
    stl_path = OUTPUT_DIR / stl_name

    with st.spinner("正在构建几何 + 网格化 (子进程)..."):
        try:
            # 用 JSON 传参, 子进程生成 STL — 避免 NGSolve 状态污染
            cfg_json = {
                "plate": {
                    "length": config.plate.length,
                    "width": config.plate.width,
                    "thickness": config.plate.thickness,
                },
                "defects": [
                    {
                        "type": d.type,
                        "x_center": d.x_center,
                        "y_center": d.y_center,
                        "depth": d.depth,
                        "length_x": d.length_x,
                        "width_y": d.width_y,
                        "diameter": d.diameter,
                    }
                    for d in config.defects
                ],
            }
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False, encoding="utf-8"
            ) as f:
                json.dump(cfg_json, f)
                json_path = f.name

            env = os.environ.copy()
            env["PYTHONPATH"] = str(PROJECT_DIR)
            result = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_DIR / "mfl_sim" / "stl_writer.py"),
                    json_path,
                    str(stl_path),
                    str(config.mesh.maxh_steel),
                ],
                capture_output=True, text=True, timeout=300,
                cwd=str(PROJECT_DIR), env=env,
            )
            os.unlink(json_path)

            if result.returncode != 0:
                st.error(f"子进程失败:\n```\n{result.stderr}\n{result.stdout}\n```")
            elif stl_path.exists():
                st.session_state.stl_path = str(stl_path)
                # 解析子进程输出: OK:单元数:文件大小
                stdout = result.stdout.strip()
                parts = stdout.split(":")
                mesh_info = ""
                if len(parts) == 3 and parts[0] == "OK":
                    ne = int(parts[1])
                    mesh_info = f" | {ne:,} 网格单元"
                st.success(
                    f"✅ 生成成功！{stl_path.stat().st_size / 1024:.0f} KB{mesh_info}"
                )
            else:
                st.error(f"子进程成功但文件不存在: {stl_path}")
        except Exception as e:
            st.error(f"生成失败: {e}")
            import traceback
            st.code(traceback.format_exc())

if st.session_state.stl_path:
    p = Path(st.session_state.stl_path)
    if p.exists():
        size_kb = p.stat().st_size / 1024
        st.success(f"✅ {p.name}  ({size_kb:.0f} KB)")
        st.code(str(p), language=None)
        with open(p, "rb") as f:
            st.download_button(
                label="📥 浏览器下载 (备用)",
                data=f.read(), file_name=p.name,
                mime="application/octet-stream",
            )
    else:
        st.warning(f"文件不存在: {st.session_state.stl_path}，请重新生成")

st.caption(f"文件保存到: `{OUTPUT_DIR}`")

# 显示历史文件列表
stl_files = sorted(
    OUTPUT_DIR.glob("plate_*.stl"),
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)
if stl_files:
    with st.expander(f"📂 历史文件 ({len(stl_files)} 个)"):
        for f in stl_files:
            sz = f.stat().st_size / 1024
            ts = datetime.fromtimestamp(f.stat().st_mtime).strftime("%m/%d %H:%M:%S")
            st.markdown(f"- `{f.name}` — {sz:.0f} KB — {ts}")

# ============================================================
# 底部状态
# ============================================================
st.divider()
st.caption("mfl-sim v0.3.0 · Step-03 (几何构建器) · 3D 模型可导出")
