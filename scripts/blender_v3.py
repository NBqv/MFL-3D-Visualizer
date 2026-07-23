"""
Blender 对比 V3 — 清洁版
"""
import bpy, os, numpy as np
from mathutils import Vector

PROJECT = "D:/磁探伤"
OUTPUT = os.path.join(PROJECT, "output/figures")

def clean():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

def load_plate():
    bpy.ops.wm.append(
        filepath=os.path.join(PROJECT, "models/steel_plate_3d.blend", "Object", "Steel_Plate"),
        directory=os.path.join(PROJECT, "models/steel_plate_3d.blend", "Object"),
        filename="Steel_Plate",
    )
    return bpy.data.objects.get("Steel_Plate")

def make_glass(plate):
    mat = bpy.data.materials.new("Glass")
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    out = nodes.new('ShaderNodeOutputMaterial')
    trans = nodes.new('ShaderNodeBsdfTransparent')
    glass = nodes.new('ShaderNodeBsdfGlass')
    glass.inputs['Color'].default_value = (0.3, 0.35, 0.4, 1)
    mix = nodes.new('ShaderNodeMixShader')
    lp = nodes.new('ShaderNodeLightPath')
    links.new(lp.outputs['Is Camera Ray'], mix.inputs[0])
    links.new(trans.outputs[0], mix.inputs[1])
    links.new(glass.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], out.inputs['Surface'])
    plate.data.materials[0] = mat

def make_heatmap():
    """从 NPZ 创建热力图层"""
    data = np.load(os.path.join(PROJECT, "output/models/heatmap_data.npz"))
    x = data['x']; y = data['y']; z = data['z']
    z_min, z_max = float(z.min()), float(z.max())
    nx, ny = len(x), len(y)

    # 顶点
    verts = []
    vcols = []
    for j in range(ny):
        for i in range(nx):
            verts.append((float(x[i]), float(y[j]), 5.2))
            # Bz → 颜色 (红蓝)
            v = (float(z[j, i]) - z_min) / (z_max - z_min) if z_max > z_min else 0.5
            if v < 0.5:
                r, g, b = v*2, v, 1-v*2
            else:
                r, g, b = 1, 1-(v-0.5)*2, 0
            vcols.append((r, g, b))

    # 面
    faces = []
    for i in range(nx-1):
        for j in range(ny-1):
            v1, v2, v3 = j*nx+i, j*nx+i+1, (j+1)*nx+i+1
            v4 = (j+1)*nx+i
            faces.extend([(v1, v2, v3), (v1, v3, v4)])

    mesh = bpy.data.meshes.new("Heatmap")
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new("Heatmap", mesh)
    bpy.context.collection.objects.link(obj)

    # 顶点颜色
    mesh.vertex_colors.new()
    vcol = mesh.vertex_colors[0]
    for poly in mesh.polygons:
        for vi, li in zip(poly.vertices, poly.loop_indices):
            vcol.data[li].color = (*vcols[vi], 1)

    # 发光材质读顶点颜色
    mat = bpy.data.materials.new("HM")
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    attr = nodes.new('ShaderNodeAttribute')
    attr.attribute_name = "Col"
    emit = nodes.new('ShaderNodeEmission')
    emit.inputs['Strength'].default_value = 1.2
    out = nodes.new('ShaderNodeOutputMaterial')
    links.new(attr.outputs['Color'], emit.inputs['Color'])
    links.new(emit.outputs['Emission'], out.inputs['Surface'])
    obj.data.materials.append(mat)

    print(f"  热力图: {nx}×{ny} = {len(verts)} 顶点")
    print(f"  Bz: {z_min:.4f} ~ {z_max:.4f}")
    return obj

def markers():
    slots = [(-345, 2), (-115, 4), (115, 6), (345, 8)]
    for cx, depth in slots:
        # 柱体
        bpy.ops.mesh.primitive_cylinder_add(radius=2, depth=1.5, location=(cx, 0, 7))
        m = bpy.context.active_object; m.name = f"M{depth}"
        mat = bpy.data.materials.new(f"m{depth}")
        mat.use_nodes = True; mat.node_tree.nodes.clear()
        e = mat.node_tree.nodes.new('ShaderNodeEmission')
        e.inputs['Color'].default_value = (0, 1, 0, 1)
        e.inputs['Strength'].default_value = 8
        o = mat.node_tree.nodes.new('ShaderNodeOutputMaterial')
        mat.node_tree.links.new(e.outputs[0], o.inputs['Surface'])
        m.data.materials.append(mat)

        # 标签 (用文本)
        bpy.ops.object.text_add(location=(cx, -20, 7))
        t = bpy.context.active_object; t.name = f"T{depth}"
        t.data.body = f"{depth}mm"
        t.data.size = 5
        t.data.align_x = 'CENTER'

def render(name, loc):
    for o in list(bpy.data.objects):
        if o.type == 'CAMERA': bpy.data.objects.remove(o)
    bpy.ops.object.camera_add(location=loc)
    cam = bpy.context.active_object
    cam.rotation_euler = (Vector((0,0,0)) - cam.location).to_track_quat('-Z','Y').to_euler()
    bpy.context.scene.camera = cam
    bpy.context.scene.render.filepath = os.path.join(OUTPUT, f"compare_{name}.png")
    bpy.ops.render.render(write_still=True)
    print(f"  ✅ compare_{name}.png")

# === MAIN ===
os.makedirs(OUTPUT, exist_ok=True)
clean()
bpy.context.scene.render.engine = 'CYCLES'
bpy.context.scene.cycles.samples = 256

p = load_plate(); make_glass(p)
h = make_heatmap()
markers()

for o in list(bpy.data.objects):
    if o.type == 'LIGHT': bpy.data.objects.remove(o)
for pos, e in [((400,-200,600), 5), ((-300,200,400), 2)]:
    bpy.ops.object.light_add(type='SUN', location=pos)
    bpy.context.active_object.data.energy = e

render("v3_zoom", (50, -250, 200))    # 只看中间段
render("v3_top", (0, 0, 500))          # 俯视
render("v3_perspective", (300, -200, 250))  # 透视

print("\n✅ V3 完成")
