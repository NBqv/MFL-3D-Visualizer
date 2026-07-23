"""
Blender 对比 V2 — 把 Bz 颜色直接投影到钢板表面
"""
import bpy, os, numpy as np
from mathutils import Vector

PROJECT = "D:/磁探伤"
OUTPUT = os.path.join(PROJECT, "output/figures")

def clean():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

def load_plate():
    path = os.path.join(PROJECT, "models/steel_plate_3d.blend")
    bpy.ops.wm.append(
        filepath=os.path.join(path, "Object", "Steel_Plate"),
        directory=os.path.join(path, "Object"),
        filename="Steel_Plate",
    )
    return bpy.data.objects.get("Steel_Plate")

def make_plate_transparent(plate):
    mat = bpy.data.materials.new("Transparent")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    nodes.new('ShaderNodeBsdfTransparent')
    nodes.new('ShaderNodeOutputMaterial')
    links.new(nodes[0].outputs[0], nodes[1].inputs[0])
    if plate.data.materials:
        plate.data.materials[0] = mat

def add_heatmap_on_plate():
    """在钢板顶面创建一个薄片，用Bz值着色"""
    # 从Python生成平面网格 + 颜色
    # 导入 Bz 数据
    import sys; sys.path.insert(0, PROJECT)
    from src.data_loader import MFLDataset
    from src.reconstructor import Reconstructor
    from scipy import signal

    ds = MFLDataset(os.path.join(PROJECT, "MFL_dataset"))
    ds.load([1])

    rec = Reconstructor(channel_spacing=2.5)
    rec.load_data(ds, 1, vel_comp=True, n_x=300)
    rec.reconstruct(nx=300, ny=30)

    x = rec.x_full[0, :] - rec.x_full[0, :].mean()  # -575~575
    y = rec.y_full[:, 0]  # ~±13
    bz = rec.z_full  # (30, 300)

    # 创建颜色映射的网格（放在钢板顶面 z=5 上方0.1mm）
    nx, ny = len(x), len(y)
    verts = []
    colors = []
    for j in range(ny):
        for i in range(nx):
            verts.append((x[i], y[j], 5.1))
            # Bz 值归一化到 0~1 作为颜色
            bz_norm = (bz[j, i] - bz.min()) / (bz.max() - bz.min()) if bz.max() > bz.min() else 0
            colors.append(bz_norm)

    faces = []
    for i in range(nx-1):
        for j in range(ny-1):
            v1 = j * nx + i
            v2 = j * nx + i + 1
            v3 = (j+1) * nx + i + 1
            v4 = (j+1) * nx + i
            faces.extend([(v1, v2, v3), (v1, v3, v4)])

    # 创建网格
    mesh = bpy.data.meshes.new("Heatmap")
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new("Heatmap", mesh)
    bpy.context.collection.objects.link(obj)

    # 顶点颜色
    if not mesh.vertex_colors:
        mesh.vertex_colors.new()
    vcol = mesh.vertex_colors[0]

    # 红蓝色映射
    for poly in mesh.polygons:
        for vi, loop_i in zip(poly.vertices, poly.loop_indices):
            c = colors[vi]
            # RdBu_r: c=0蓝, c=0.5白, c=1红
            if c < 0.5:
                r = c * 2
                b = 1 - c * 2
                g = r * 0.5 + b * 0.5
            else:
                r = 1
                b = 0
                g = 1 - (c - 0.5) * 2
            vcol.data[loop_i].color = (r, g, b, 1)

    # 材质（使用顶点颜色）
    mat = bpy.data.materials.new("Heatmap_Color")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    attr = nodes.new('ShaderNodeAttribute')
    attr.attribute_name = "Col"

    emit = nodes.new('ShaderNodeEmission')
    emit.inputs['Strength'].default_value = 1.0

    out = nodes.new('ShaderNodeOutputMaterial')

    links.new(attr.outputs['Color'], emit.inputs['Color'])
    links.new(emit.outputs['Emission'], out.inputs['Surface'])

    obj.data.materials.append(mat)

    print(f"  热力图层: {len(verts)} 顶点, {len(faces)} 三角面")
    print(f"  Bz: {bz.min():.4f} ~ {bz.max():.4f}")
    return obj

def add_slot_boxes():
    """在4个槽位置添加醒目边框"""
    slots = [(-345, 2), (-115, 4), (115, 6), (345, 8)]
    markers = []
    for cx, depth in slots:
        bpy.ops.mesh.primitive_cube_add(size=1)
        m = bpy.context.active_object
        m.name = f"Slot_{depth}mm"
        m.scale = (50, 2, depth + 0.5)
        m.location = (cx, 0, depth/2 - 5 + depth/2)
        bpy.ops.object.transform_apply(scale=True, location=True)
        markers.append(m)
    return markers

def add_defect_markers():
    slots = [(-345, 2), (-115, 4), (115, 6), (345, 8)]
    for cx, depth in slots:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=3, location=(cx, 0, 8))
        m = bpy.context.active_object
        m.name = f"Marker_{depth}mm"
        mat = bpy.data.materials.new(f"M_{depth}")
        mat.use_nodes = True
        mat.node_tree.nodes.clear()
        emit = mat.node_tree.nodes.new('ShaderNodeEmission')
        emit.inputs['Color'].default_value = (0, 1, 0, 1)
        emit.inputs['Strength'].default_value = 5
        out = mat.node_tree.nodes.new('ShaderNodeOutputMaterial')
        mat.node_tree.links.new(emit.outputs[0], out.inputs['Surface'])
        m.data.materials.append(mat)

def setup_lights():
    for obj in list(bpy.data.objects):
        if obj.type == 'LIGHT':
            bpy.data.objects.remove(obj)
    for pos, e in [((400, -200, 800), 6), ((-300, 200, 500), 3)]:
        bpy.ops.object.light_add(type='SUN', location=pos)
        bpy.context.active_object.data.energy = e

def render_view(name, loc):
    for obj in list(bpy.data.objects):
        if obj.type == 'CAMERA':
            bpy.data.objects.remove(obj)
    bpy.ops.object.camera_add(location=loc)
    cam = bpy.context.active_object
    d = Vector((0, 0, 0)) - cam.location
    cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    bpy.context.scene.camera = cam
    path = os.path.join(OUTPUT, f"blender_v2_{name}.png")
    bpy.context.scene.render.filepath = path
    bpy.context.scene.render.resolution_x = 1920
    bpy.context.scene.render.resolution_y = 1080
    bpy.ops.render.render(write_still=True)
    print(f"  ✅ {path}")

# ===== MAIN =====
os.makedirs(OUTPUT, exist_ok=True)
clean()

print("加载钢板...")
plate = load_plate()
make_plate_transparent(plate)

print("生成热力图层...")
heat = add_heatmap_on_plate()

print("添加缺陷标记...")
add_defect_markers()
# 用红色边框框出槽的位置
boxes = add_slot_boxes()
for m in boxes:
    mat = bpy.data.materials.new("Slot_Red")
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    emit = mat.node_tree.nodes.new('ShaderNodeEmission')
    emit.inputs['Color'].default_value = (1, 0, 0, 0.5)
    emit.inputs['Strength'].default_value = 0.5
    out = mat.node_tree.nodes.new('ShaderNodeOutputMaterial')
    mat.node_tree.links.new(emit.outputs[0], out.inputs['Surface'])
    m.data.materials.append(mat)

setup_lights()

bpy.context.scene.render.engine = 'CYCLES'
bpy.context.scene.cycles.samples = 256

views = [
    ("top_defects", (0, 0, 500), "俯视缺陷区"),
    ("perspective", (400, -300, 300), "透视"),
    ("closeup", (200, -100, 100), "特写"),
]

for name, loc, desc in views:
    print(f"\n渲染: {desc}...")
    render_view(name, loc)

print(f"\n✅ 完成")
