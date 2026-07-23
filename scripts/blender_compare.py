"""
MFL-3D-Visualizer Blender 对比可视化 (blender-compare)

功能:
  1. 导入钢板模型 + MFL 曲面
  2. 钢板半透明，MFL曲面彩色
  3. 标记已知缺陷位置
  4. 多角度渲染对比图

用法:
  blender --background --python scripts/blender_compare.py
"""
import bpy
import os
import math
import numpy as np

PROJECT_DIR = "D:/磁探伤"
PLATE_BLEND = os.path.join(PROJECT_DIR, "models", "steel_plate_3d.blend")
MFL_STL = os.path.join(PROJECT_DIR, "output/models/mfl_surface_cropped.stl")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output/figures")


def clean_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        bpy.data.meshes.remove(mesh)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)


def load_plate():
    """加载钢板模型"""
    filepath = os.path.join(PLATE_BLEND, "Object", "Steel_Plate")
    directory = os.path.join(PLATE_BLEND, "Object")
    bpy.ops.wm.append(
        filepath=filepath,
        directory=directory,
        filename="Steel_Plate"
    )
    plate = bpy.data.objects.get("Steel_Plate")
    if plate:
        plate.select_set(True)
        bpy.context.view_layer.objects.active = plate
    return plate


def load_mfl_surface():
    """加载 MFL 曲面并添加颜色"""
    if not os.path.exists(MFL_STL):
        print(f"  警告: MFL STL 不存在: {MFL_STL}")
        return None

    bpy.ops.wm.stl_import(filepath=MFL_STL)
    surface = bpy.context.active_object
    if surface:
        surface.name = "MFL_Surface"
        surface.select_set(True)
        bpy.context.view_layer.objects.active = surface
    return surface


def make_plate_transparent(plate, alpha=0.25):
    """让钢板半透明"""
    if not plate:
        return

    mat = bpy.data.materials.new("Plate_Transparent")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    # Clear default nodes
    for node in list(nodes):
        nodes.remove(node)

    # Output
    output = nodes.new('ShaderNodeOutputMaterial')
    output.location = (400, 0)

    # Transparent BSDF
    transparent = nodes.new('ShaderNodeBsdfTransparent')
    transparent.location = (0, 100)

    # Glass BSDF
    glass = nodes.new('ShaderNodeBsdfGlass')
    glass.location = (0, -100)
    glass.inputs['IOR'].default_value = 1.5
    glass.inputs['Color'].default_value = (0.25, 0.3, 0.35, 1.0)

    # Mix
    mix = nodes.new('ShaderNodeMixShader')
    mix.location = (200, 0)

    # Light Path (for Fresnel-like effect)
    light_path = nodes.new('ShaderNodeLightPath')
    light_path.location = (-200, 0)

    links.new(light_path.outputs['Is Camera Ray'], mix.inputs[0])
    links.new(transparent.outputs[0], mix.inputs[1])
    links.new(glass.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], output.inputs[0])

    if plate.data.materials:
        plate.data.materials[0] = mat
    else:
        plate.data.materials.append(mat)


def color_mfl_surface(surface):
    """给 MFL 曲面加颜色（根据高度 = Bz 值）"""
    if not surface:
        return

    # Create material with color ramp driven by Z position
    mat = bpy.data.materials.new("MFL_Color")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    # Clear default
    for node in list(nodes):
        nodes.remove(node)

    # Output
    output = nodes.new('ShaderNodeOutputMaterial')
    output.location = (600, 0)

    # Geometry (get position)
    geo = nodes.new('ShaderNodeNewGeometry')
    geo.location = (-400, 0)

    # Separate XYZ
    sep_xyz = nodes.new('ShaderNodeSeparateXYZ')
    sep_xyz.location = (-200, 0)

    # Color Ramp
    ramp = nodes.new('ShaderNodeValToRGB')
    ramp.location = (0, 0)
    ramp.color_ramp.color_mode = 'RGB'
    ramp.color_ramp.interpolation = 'B_SPLINE'

    # Red-Blue color stops (RdBu_r style)
    stops = ramp.color_ramp.elements
    if len(stops) > 2:
        stops.remove(stops[1])
    stops[0].color = (0.2, 0.2, 0.8, 1.0)   # Blue (low Bz = negative)
    stops[0].position = 0.0
    stops[1].color = (0.8, 0.2, 0.2, 1.0)   # Red (high Bz = positive)
    stops[1].position = 1.0

    # Add middle stop for white at center
    middle = ramp.color_ramp.elements.new(0.5)
    middle.color = (0.9, 0.9, 0.9, 1.0)

    # Glossy shader
    glossy = nodes.new('ShaderNodeBsdfGlossy')
    glossy.location = (300, -150)
    glossy.inputs['Roughness'].default_value = 0.3

    # Diffuse
    diffuse = nodes.new('ShaderNodeBsdfDiffuse')
    diffuse.location = (300, 100)

    # Mix
    mix = nodes.new('ShaderNodeMixShader')
    mix.location = (450, 0)

    # Fresnel
    fresnel = nodes.new('ShaderNodeFresnel')
    fresnel.location = (150, -200)
    fresnel.inputs['IOR'].default_value = 1.45

    # Connect
    links.new(geo.outputs['Position'], sep_xyz.inputs['Vector'])
    links.new(sep_xyz.outputs['Z'], ramp.inputs['Fac'])
    links.new(ramp.outputs['Color'], diffuse.inputs['Color'])
    links.new(ramp.outputs['Color'], glossy.inputs['Color'])
    links.new(fresnel.outputs[0], mix.inputs[0])
    links.new(diffuse.outputs[0], mix.inputs[1])
    links.new(glossy.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], output.inputs['Surface'])

    if surface.data.materials:
        surface.data.materials[0] = mat
    else:
        surface.data.materials.append(mat)

    # Switch to smooth shading
    bpy.ops.object.shade_smooth()


def add_defect_markers():
    """在钢板底面槽位置添加标记线"""
    # 4 个槽的中心 x 坐标 (在 -575~575 坐标系)
    slot_centers = [-345, -115, 115, 345]
    slot_depths = [2, 4, 6, 8]

    # 用点光源标记
    for cx, depth in zip(slot_centers, slot_depths):
        # 小球体标记
        bpy.ops.mesh.primitive_uv_sphere_add(
            radius=4,
            location=(cx, 0, 6.5 + depth * 0.05)
        )
        marker = bpy.context.active_object
        marker.name = f"Defect_Marker_{depth}mm"

        # 发光材质（清空所有节点重新建）
        mat = bpy.data.materials.new(f"Marker_{depth}mm")
        mat.use_nodes = True
        for n in mat.node_tree.nodes:
            mat.node_tree.nodes.remove(n)

        emit = mat.node_tree.nodes.new('ShaderNodeEmission')
        emit.inputs['Color'].default_value = (0.0, 1.0, 0.0, 1.0)
        emit.inputs['Strength'].default_value = 3.0

        output = mat.node_tree.nodes.new('ShaderNodeOutputMaterial')
        mat.node_tree.links.new(emit.outputs[0], output.inputs['Surface'])

        marker.data.materials.append(mat)


def setup_lighting():
    """设置多光源照明"""
    # 删除已有灯光
    for obj in list(bpy.data.objects):
        if obj.type == 'LIGHT':
            bpy.data.objects.remove(obj, do_unlink=True)

    # 主光
    bpy.ops.object.light_add(type='SUN', location=(400, -200, 800))
    main = bpy.context.active_object
    main.data.energy = 5.0
    main.name = "Main_Light"

    # 补光
    bpy.ops.object.light_add(type='SUN', location=(-300, 200, 500))
    fill = bpy.context.active_object
    fill.data.energy = 2.0
    fill.name = "Fill_Light"

    # 底光（照亮底部槽）
    bpy.ops.object.light_add(type='SUN', location=(0, 0, -600))
    bottom = bpy.context.active_object
    bottom.data.energy = 1.5
    bottom.name = "Bottom_Light"


def render_view(name, camera_loc, resolution=(1920, 1080)):
    """渲染指定视角（相机自动朝向原点）"""
    # 删除旧相机
    for obj in list(bpy.data.objects):
        if obj.type == 'CAMERA':
            bpy.data.objects.remove(obj, do_unlink=True)

    bpy.ops.object.camera_add(location=camera_loc)
    cam = bpy.context.active_object
    cam.name = "Camera"

    # 指向原点
    from mathutils import Vector
    direction = Vector((0, 0, 0)) - cam.location
    cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()

    bpy.context.scene.camera = cam
    bpy.context.scene.render.resolution_x = resolution[0]
    bpy.context.scene.render.resolution_y = resolution[1]

    path = os.path.join(OUTPUT_DIR, f"blender_compare_{name}.png")
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print(f"  ✅ {path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 50)
    print("Blender 对比渲染")
    print("=" * 50)

    clean_scene()

    # 1. 导入模型
    plate = load_plate()
    if plate:
        print(f"  钢板: {plate.name} ({len(plate.data.vertices)} 顶点)")

    surface = load_mfl_surface()
    if surface:
        print(f"  MFL 曲面: {surface.name} ({len(surface.data.vertices)} 顶点)")

    # 2. 应用材质
    make_plate_transparent(plate, alpha=0.2)
    print("  钢板: 半透明玻璃材质")

    if surface:
        color_mfl_surface(surface)
        print("  MFL 曲面: 红蓝色映射 (蓝=负, 红=正)")

    # 3. 缺陷标记
    add_defect_markers()
    print("  缺陷标记: 4 个绿色标记点")

    # 4. 灯光
    setup_lighting()
    print("  灯光: 主光+补光+底光")

    # 5. 渲染设置
    bpy.context.scene.render.engine = 'CYCLES'
    bpy.context.scene.cycles.samples = 1024

    # 6. 多角度渲染
    # 用 (name, location, description) 元组，相机自动朝向原点
    views = [
        ("overview", (700, -500, 500), "全景斜视"),
        ("top_down", (0, 0, 900), "俯视"),
        ("side", (900, 0, 0), "侧视"),
        ("closeup_defects", (400, -100, 200), "缺陷区域特写"),
        ("bottom_up", (0, -600, -100), "底部仰视"),
    ]

    for name, loc, desc in views:
        print(f"\n  渲染: {desc}...")
        render_view(name, loc)

    print(f"\n✅ 全部完成! 文件在: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
