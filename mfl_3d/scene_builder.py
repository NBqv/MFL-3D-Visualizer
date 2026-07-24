"""
MFL 3D 可视化工具 — Blender 场景构建模块

根据反演结果程序化生成完整 3D 场景：
  - 钢板（参数化尺寸）
  - 缺陷几何体（底部凹槽/色块）
  - MFL 磁场曲面（Bz → 高度，红蓝色彩映射）
  - 缺陷标记、灯光、相机

仅在 Blender Python 环境中运行（import bpy）。
"""

import os
import numpy as np

try:
    import bpy
    from mathutils import Vector
    IN_BLENDER = True
except ImportError:
    IN_BLENDER = False

from mfl_3d.config import (
    PLATE_LENGTH, PLATE_WIDTH, PLATE_THICKNESS,
    BZ_Z_SCALE, PLATE_ALPHA, RENDER_RES, RENDER_SAMPLES,
    RENDER_ENGINE, DEFAULT_VIEWS, OUTPUT_DIR,
)
from mfl_3d.materials import (
    create_steel_material, create_mfl_surface_material,
    create_defect_marker_material, create_ground_material,
    apply_material, clear_all_materials,
)


# ============================================================
# 场景清理
# ============================================================

def clear_scene():
    """删除场景中所有对象、材质、网格"""
    if not IN_BLENDER:
        return
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        bpy.data.meshes.remove(mesh)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)
    # 清理孤立数据
    for coll in list(bpy.data.collections):
        if coll.name != 'Collection':
            bpy.data.collections.remove(coll)


# ============================================================
# 钢板
# ============================================================

def build_steel_plate(length=None, width=None, thickness=None, name="Steel_Plate"):
    """
    程序化生成钢板。

    钢板居中于原点：
      X: -L/2 ~ +L/2
      Y: -W/2 ~ +W/2
      Z: -T/2 ~ +T/2（顶面在 +T/2）

    返回: Blender Object
    """
    if not IN_BLENDER:
        return None

    L = length or PLATE_LENGTH
    W = width or PLATE_WIDTH
    T = thickness or PLATE_THICKNESS

    # 用立方体 + 缩放创建
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(0, 0, 0),
    )
    plate = bpy.context.active_object
    plate.name = name
    plate.scale = (L / 1000.0, W / 1000.0, T / 1000.0)
    # Blender 默认单位是米，所以 /1000
    # 实际上 Blender 单位可以设，这里用 mm 思维，Blender 1 unit = 1 mm
    # 所以直接设 scale = (L, W, T) 但 Cube 默认边长 2m=2000mm...
    # 重来，用更可靠的方式

    bpy.ops.object.delete()  # 删除刚才的

    # 用顶点直接建
    bpy.ops.mesh.primitive_cube_add(
        size=2.0,
        location=(0, 0, 0),
        scale=(L / 2.0, W / 2.0, T / 2.0),
    )
    plate = bpy.context.active_object
    plate.name = name

    # 应用材质
    mat = create_steel_material("Steel_Mat", alpha=PLATE_ALPHA)
    apply_material(plate, mat)
    plate.show_transparent = True

    print(f"  [OK] 钢板: {L:.0f}×{W:.0f}×{T:.0f} mm")
    return plate


# ============================================================
# 缺陷几何体
# ============================================================

def build_defect_geometry(defect, plate_thickness=None, name_prefix="Defect"):
    """
    在钢板底面创建一个表示缺陷的几何体。

    缺陷用一个小盒子表示，放在钢板底面的对应位置，
    用不同的颜色/材质表示"被移除的材料"。

    参数:
        defect: Defect 数据对象
        plate_thickness: 板厚 (mm)
        name_prefix: 对象名前缀

    返回: Blender Object
    """
    if not IN_BLENDER:
        return None

    T = plate_thickness or PLATE_THICKNESS

    # 缺陷盒子尺寸
    dx = defect.width_x    # mm
    dy = defect.width_y    # mm
    dz = defect.depth_est  # mm (从底面算起的深度)

    if dz < 0.1:
        dz = 0.5  # 至少有点厚度能看到

    # 位置：钢板底面以下 (z = -T/2 是底面)
    z_center = -T / 2.0 + dz / 2.0

    bpy.ops.mesh.primitive_cube_add(
        size=2.0,
        location=(defect.x_center, defect.y_center, z_center),
        scale=(dx / 2.0, dy / 2.0, dz / 2.0),
    )
    obj = bpy.context.active_object
    obj.name = f"{name_prefix}_{defect.id}_{defect.shape}"

    # 根据形状换颜色
    if defect.shape == "slot":
        color = (1.0, 0.3, 0.0, 1.0)   # 橙色 = 窄槽
    elif defect.shape == "hole":
        color = (1.0, 0.1, 0.1, 1.0)   # 红色 = 圆孔
    else:
        color = (1.0, 0.6, 0.0, 1.0)   # 黄色 = 方形坑

    mat = bpy.data.materials.new(obj.name + "_mat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    out = nodes.new('ShaderNodeOutputMaterial')
    out.location = (400, 0)
    emit = nodes.new('ShaderNodeEmission')
    emit.location = (100, 0)
    emit.inputs['Color'].default_value = color
    emit.inputs['Strength'].default_value = 1.5
    mat.node_tree.links.new(emit.outputs['Emission'], out.inputs['Surface'])
    apply_material(obj, mat)

    return obj


def build_defect_markers(defects, plate_thickness=None):
    """
    在钢板底面为每个缺陷添加小球标记。
    """
    if not IN_BLENDER:
        return []

    T = plate_thickness or PLATE_THICKNESS
    mat = create_defect_marker_material("Defect_Marker_Mat")
    markers = []

    for d in defects:
        # 标记球要大——在 1150mm 板上 15mm 半径才能看到
        r = max(15.0, d.width_y * 0.8)
        bpy.ops.mesh.primitive_uv_sphere_add(
            radius=r,
            location=(d.x_center, d.y_center, -T / 2.0 - 2),
        )
        sphere = bpy.context.active_object
        sphere.name = f"Marker_{d.id}"
        apply_material(sphere, mat)
        markers.append(sphere)

    return markers


# ============================================================
# MFL 磁场曲面
# ============================================================

def build_mfl_surface(x, y, bz_grid, z_offset=1.0, z_scale=None):
    """
    将 Bz(x,y) 网格转换为 3D 曲面。

    曲面浮在钢板顶面上方 z_offset (mm) 处（= lift-off），
    Bz 值按 z_scale 放大为高度偏移。

    参数:
        x: (nx,) — X 坐标 (mm)
        y: (ny,) — Y 坐标 (mm)
        bz_grid: (nx, ny) — Bz 值 (V)
        z_offset: 基准高度 (mm)，默认 1 = lift-off
        z_scale: 放大系数 (mm/V)，默认 BZ_Z_SCALE

    返回: Blender Object
    """
    if not IN_BLENDER:
        return None

    scale = z_scale if z_scale is not None else BZ_Z_SCALE
    nx, ny = len(x), len(y)
    T = PLATE_THICKNESS

    # 构建顶点和面
    verts = []
    faces = []

    # Z 基准 = 钢板顶面上方一点点（MFL 曲面浮在钢板上面）
    z_base = T / 2.0 + z_offset

    for j in range(ny):
        for i in range(nx):
            # X, Y 居中
            vx = x[i]
            vy = y[j]
            vz = z_base + bz_grid[i, j] * scale
            verts.append((vx, vy, vz))

    # 面（四边形 → 两个三角形）
    for i in range(nx - 1):
        for j in range(ny - 1):
            v00 = j * nx + i
            v10 = j * nx + (i + 1)
            v01 = (j + 1) * nx + i
            v11 = (j + 1) * nx + (i + 1)
            faces.append((v00, v10, v11, v01))

    # 创建网格
    mesh = bpy.data.meshes.new("MFL_Surface_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()

    obj = bpy.data.objects.new("MFL_Surface", mesh)
    bpy.context.collection.objects.link(obj)

    # Smooth shading
    for poly in mesh.polygons:
        poly.use_smooth = True

    # 材质
    mat = create_mfl_surface_material("MFL_Surface_Mat")
    apply_material(obj, mat)

    print(f"  [OK] MFL 曲面: {nx}×{ny} 网格, z_range=[{bz_grid.min():.4f}, {bz_grid.max():.4f}] V")
    return obj


def build_mfl_surface_from_loader(loader_or_proc, z_offset=1.0, z_scale=None, downsample=2):
    """
    从 data_loader 或 processor 构建 MFL 曲面。

    参数:
        loader_or_proc: MFLDataLoader 或 MFLProcessor 实例
        z_offset: lift-off (mm)
        z_scale: Bz 放大系数 (默认 BZ_Z_SCALE = 2000)
        downsample: 每 N 个点取一个（150k → 75k 顶点）

    返回: Blender Object
    """
    if not IN_BLENDER:
        return None

    from mfl_3d.data_loader import MFLDataLoader
    from mfl_3d.signal_processor import MFLProcessor

    if isinstance(loader_or_proc, MFLProcessor):
        x = loader_or_proc.x
        y = loader_or_proc.y
        bz = loader_or_proc.bz_corrected
    elif isinstance(loader_or_proc, MFLDataLoader):
        x, y, bz = loader_or_proc.get_grid_data()
    else:
        raise TypeError("需要 MFLDataLoader 或 MFLProcessor 实例")

    # 下采样 — 用全部10通道（边缘也有信息）
    ds = downsample
    x_ds = x[::ds]
    bz_ds = bz[::ds, :]  # 全部10通道
    y_ds = y[:]

    return build_mfl_surface(x_ds, y_ds, bz_ds, z_offset, z_scale)


# ============================================================
# 灯光
# ============================================================

def setup_lighting():
    """三点照明 + 环境光"""
    if not IN_BLENDER:
        return

    # 删除已有灯光
    for obj in list(bpy.data.objects):
        if obj.type == 'LIGHT':
            bpy.data.objects.remove(obj, do_unlink=True)

    # 主光（右上）
    bpy.ops.object.light_add(type='SUN', location=(400, -300, 600))
    main = bpy.context.active_object
    main.name = "Key_Light"
    main.data.energy = 5.0
    main.data.angle = 0.05  # 硬阴影

    # 补光（左前）
    bpy.ops.object.light_add(type='SUN', location=(-300, 200, 400))
    fill = bpy.context.active_object
    fill.name = "Fill_Light"
    fill.data.energy = 2.5
    fill.data.angle = 0.1

    # 底部补光（照亮底面缺陷）
    bpy.ops.object.light_add(type='SUN', location=(0, 0, -500))
    bottom = bpy.context.active_object
    bottom.name = "Bottom_Light"
    bottom.data.energy = 2.0
    bottom.data.angle = 0.1

    # 环境光
    bpy.context.scene.world.use_nodes = True
    bg = bpy.context.scene.world.node_tree.nodes['Background']
    bg.inputs['Strength'].default_value = 0.3
    bg.inputs['Color'].default_value = (0.9, 0.95, 1.0, 1.0)

    print("  [OK] 灯光: 主光 + 补光 + 底光 + 环境光")


# ============================================================
# 相机 & 渲染
# ============================================================

def setup_camera(location, name="Camera", target=(0, 0, 0)):
    """在指定位置放置相机并朝向目标"""
    if not IN_BLENDER:
        return None

    # 删除已有相机
    for obj in list(bpy.data.objects):
        if obj.type == 'CAMERA':
            bpy.data.objects.remove(obj, do_unlink=True)

    bpy.ops.object.camera_add(location=location)
    cam = bpy.context.active_object
    cam.name = name

    # 朝向目标
    dir_vec = Vector(target) - cam.location
    cam.rotation_euler = dir_vec.to_track_quat('-Z', 'Y').to_euler()

    bpy.context.scene.camera = cam
    return cam


def render_to_file(filepath, resolution=None, samples=None, engine=None):
    """渲染当前场景到文件（自动适配 EEVEE / CYCLES）"""
    if not IN_BLENDER:
        return

    res = resolution or RENDER_RES
    eng = engine or RENDER_ENGINE
    sam = samples or RENDER_SAMPLES

    bpy.context.scene.render.resolution_x = res[0]
    bpy.context.scene.render.resolution_y = res[1]
    bpy.context.scene.render.filepath = str(filepath)
    bpy.context.scene.render.engine = eng

    if eng == 'CYCLES':
        bpy.context.scene.cycles.samples = sam
    elif eng == 'BLENDER_EEVEE':
        bpy.context.scene.eevee.taa_render_samples = sam
        # EEVEE 需要开启一些设置才能在无界面模式下正常渲染
        bpy.context.scene.eevee.use_ssr = True
        bpy.context.scene.eevee.use_gtao = True

    os.makedirs(os.path.dirname(str(filepath)), exist_ok=True)
    bpy.ops.render.render(write_still=True)
    print(f"  [OK] 渲染完成: {filepath}")


def render_all_views(output_dir=None, views=None, resolution=None, samples=None):
    """从多个预设视角渲染"""
    if not IN_BLENDER:
        return

    out = output_dir or str(OUTPUT_DIR)
    view_list = views or DEFAULT_VIEWS

    for name, loc in view_list:
        print(f"  渲染: {name}...")
        setup_camera(loc, name=f"Cam_{name}")
        render_to_file(
            os.path.join(out, f"mfl_{name}.png"),
            resolution=resolution, samples=samples,
        )


# ============================================================
# 主入口：一键构建完整场景
# ============================================================

def build_complete_scene(inversion_result, loader_or_proc=None,
                         plate_size=None, z_offset=1.0, z_scale=None,
                         add_ground=True):
    """
    根据反演结果构建完整场景。

    参数:
        inversion_result: InversionResult 实例（来自 DefectInverter.invert()）
        loader_or_proc: MFLDataLoader 或 MFLProcessor（用于 MFL 曲面）
        plate_size: (L, W, T) 或 None 用默认值
        z_offset: lift-off (mm)
        z_scale: Bz 高度放大倍数
        add_ground: 是否加地面参考面

    返回:
        dict: {'plate': obj, 'defects': [...], 'mfl_surface': obj, 'markers': [...]}
    """
    if not IN_BLENDER:
        print("⚠ 不在 Blender 环境中，跳过场景构建")
        return None

    print("=" * 50)
    print("构建 Blender 3D 场景")
    print("=" * 50)

    # 1. 清空
    clear_scene()
    clear_all_materials()

    # 2. 钢板
    if plate_size:
        L, W, T = plate_size
    else:
        L, W, T = PLATE_LENGTH, PLATE_WIDTH, PLATE_THICKNESS
    plate = build_steel_plate(L, W, T)

    # 3. 缺陷几何体 + 标记
    defects = inversion_result.defects
    defect_objs = []
    for d in defects:
        obj = build_defect_geometry(d, T)
        if obj:
            defect_objs.append(obj)

    markers = build_defect_markers(defects, T)

    # 4. MFL 曲面
    mfl_obj = None
    if loader_or_proc is not None:
        mfl_obj = build_mfl_surface_from_loader(
            loader_or_proc, z_offset, z_scale,
        )

    # 5. 地面
    if add_ground:
        bpy.ops.mesh.primitive_plane_add(size=L * 1.5, location=(0, 0, -T / 2.0 - 5))
        ground = bpy.context.active_object
        ground.name = "Ground"
        mat = create_ground_material("Ground_Mat")
        apply_material(ground, mat)

    # 6. 灯光
    setup_lighting()

    # 7. 初始相机（默认 45° 视角）
    setup_camera(DEFAULT_VIEWS[0][1], "Cam_Default")

    print(f"  [OK] 场景构建完成: 钢板 + {len(defect_objs)}缺陷 + MFL曲面")
    return {
        'plate': plate,
        'defects': defect_objs,
        'mfl_surface': mfl_obj,
        'markers': markers,
    }
