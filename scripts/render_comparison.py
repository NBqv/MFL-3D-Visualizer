"""
Blender 对比渲染：钢板模型 + MFL 曲面叠加

用法:
    blender --background --python scripts/render_comparison.py

效果:
    在 Blender 中打开钢板模型，导入 MFL 曲面，
    从多角度渲染对比图。
"""
import bpy
import os

PROJECT_DIR = "D:/磁探伤"
PLATE_BLEND = os.path.join(PROJECT_DIR, "models", "steel_plate_3d.blend")
MFL_STL = os.path.join(PROJECT_DIR, "output/models/mfl_surface_cropped.stl")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output/figures")


def clean_scene():
    """清空场景"""
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)


def import_plate():
    """导入钢板模型"""
    bpy.ops.wm.append(
        filepath=os.path.join(PLATE_BLEND, "Object", "Steel_Plate"),
        directory=os.path.join(PLATE_BLEND, "Object"),
        filename="Steel_Plate"
    )
    return bpy.data.objects.get("Steel_Plate")


def import_mfl_surface():
    """导入 MFL 曲面 STL"""
    if not os.path.exists(MFL_STL):
        print(f"  警告: MFL STL 不存在: {MFL_STL}")
        return None

    bpy.ops.wm.stl_import(filepath=MFL_STL)
    obj = bpy.context.active_object
    if obj:
        obj.name = "MFL_Surface"
    return obj


def setup_scene():
    """设置灯光和相机"""
    # 删除默认灯光
    for obj in list(bpy.data.objects):
        if obj.type in ('LIGHT', 'CAMERA'):
            if obj.name not in ('Camera', 'Sun'):
                bpy.data.objects.remove(obj)

    # 确保有相机
    cam = bpy.data.objects.get("Camera")
    if not cam:
        bpy.ops.object.camera_add(location=(750, -450, 600))
        cam = bpy.context.active_object
        cam.name = "Camera"
    cam.rotation_euler = (1.05, 0, 0.65)
    bpy.context.scene.camera = cam

    # 灯光
    sun = bpy.data.objects.get("Sun")
    if not sun:
        bpy.ops.object.light_add(type='SUN', location=(400, -200, 600))
        sun = bpy.context.active_object
        sun.name = "Sun"
    sun.data.energy = 5.0

    # 补光
    bpy.ops.object.light_add(type='SUN', location=(-300, 200, 200))
    fill = bpy.context.active_object
    fill.data.energy = 1.5
    fill.name = "Fill_Light"


def render_view(name, camera_loc, camera_rot):
    """在指定角度渲染"""
    cam = bpy.data.objects.get("Camera")
    if not cam:
        return

    cam.location = camera_loc
    cam.rotation_euler = camera_rot
    bpy.context.scene.camera = cam

    path = os.path.join(OUTPUT_DIR, f"comparison_{name}.png")
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print(f"  ✅ 渲染: {path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 50)
    print("Blender 对比渲染")
    print("=" * 50)

    # 加载或创建场景
    if bpy.data.objects:
        clean_scene()

    # 导入钢板
    plate = import_plate()
    if plate:
        print(f"  钢板: {plate.name} ({len(plate.data.vertices)} 顶点)")

    # 导入 MFL 曲面
    surface = import_mfl_surface()
    if surface:
        print(f"  MFL 曲面: {surface.name} ({len(surface.data.vertices)} 顶点)")

    # 场景设置
    setup_scene()
    bpy.context.scene.render.engine = 'CYCLES'
    bpy.context.scene.render.resolution_x = 1920
    bpy.context.scene.render.resolution_y = 1080

    # 多角度渲染
    views = [
        ("top_oblique", (600, -500, 500), (1.0, 0, 0.6)),
        ("side", (700, 0, 5), (1.57, 0, 1.57)),
        ("perspective", (500, -300, 300), (0.8, 0, 0.8)),
    ]
    for name, loc, rot in views:
        render_view(name, loc, rot)

    print("\n✅ 全部渲染完成！")


if __name__ == "__main__":
    main()
