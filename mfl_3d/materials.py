"""
MFL 3D 可视化工具 — Blender 材质模块

定义场景中所有材质：钢板、MFL 曲面、缺陷标记、地面参考面。

仅在 Blender Python 环境中运行（import bpy）。
"""

try:
    import bpy
    IN_BLENDER = True
except ImportError:
    IN_BLENDER = False


# ============================================================
# 钢板材质 — 半透明灰色，可看到背面缺陷
# ============================================================

def create_steel_material(name="Steel_Plate", alpha=0.25):
    """半透明钢板材质，带轻微金属光泽"""
    if not IN_BLENDER:
        return None

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    # 输出
    out = nodes.new('ShaderNodeOutputMaterial')
    out.location = (600, 0)

    # 原理化 BSDF — 钢的质感
    bsdf = nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.location = (200, 0)
    bsdf.inputs['Base Color'].default_value = (0.35, 0.38, 0.42, 1.0)
    bsdf.inputs['Metallic'].default_value = 0.8
    bsdf.inputs['Roughness'].default_value = 0.3
    bsdf.inputs['Alpha'].default_value = alpha

    # 透明 BSDF
    trans = nodes.new('ShaderNodeBsdfTransparent')
    trans.location = (200, -200)

    # 混合 — 用菲涅尔控制透明度和反射
    mix = nodes.new('ShaderNodeMixShader')
    mix.location = (400, 0)

    # 菲涅尔
    fresnel = nodes.new('ShaderNodeFresnel')
    fresnel.location = (0, -100)
    fresnel.inputs['IOR'].default_value = 1.45

    links.new(fresnel.outputs['Fac'], mix.inputs['Fac'])
    links.new(trans.outputs['BSDF'], mix.inputs[1])
    links.new(bsdf.outputs['BSDF'], mix.inputs[2])
    links.new(mix.outputs['Shader'], out.inputs['Surface'])

    return mat


# ============================================================
# MFL 曲面材质 — 红蓝色彩映射（对应 Bz 正负）
# ============================================================

def create_mfl_surface_material(name="MFL_Surface"):
    """根据 Z 高度（Bz 值）映射到红蓝渐变色"""
    if not IN_BLENDER:
        return None

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new('ShaderNodeOutputMaterial')
    out.location = (800, 0)

    # 获取顶点世界坐标的 Z 分量
    geo = nodes.new('ShaderNodeNewGeometry')
    geo.location = (-400, 0)

    sep = nodes.new('ShaderNodeSeparateXYZ')
    sep.location = (-200, 0)
    links.new(geo.outputs['Position'], sep.inputs['Vector'])

    # 色彩渐变：蓝 → 白 → 红
    ramp = nodes.new('ShaderNodeValToRGB')
    ramp.location = (0, 200)
    ramp.color_ramp.interpolation = 'LINEAR'

    # 清除默认色标，设三个
    stops = ramp.color_ramp.elements
    # 0.0 = 蓝（Bz 负峰 = 漏磁入）
    stops[0].position = 0.0
    stops[0].color = (0.1, 0.2, 0.8, 1.0)
    # 0.5 = 白（Bz ≈ 0 = 无缺陷）
    mid = stops.new(0.5)
    mid.color = (0.95, 0.95, 0.95, 1.0)
    # 1.0 = 红（Bz 正峰 = 漏磁出）
    stops[1].position = 1.0
    stops[1].color = (0.8, 0.1, 0.1, 1.0)

    links.new(sep.outputs['Z'], ramp.inputs['Fac'])

    # 漫反射着色
    diffuse = nodes.new('ShaderNodeBsdfDiffuse')
    diffuse.location = (400, 200)
    diffuse.inputs['Roughness'].default_value = 0.4
    links.new(ramp.outputs['Color'], diffuse.inputs['Color'])

    # 光泽分量（菲涅尔）
    glossy = nodes.new('ShaderNodeBsdfGlossy')
    glossy.location = (400, -100)
    glossy.inputs['Roughness'].default_value = 0.15
    links.new(ramp.outputs['Color'], glossy.inputs['Color'])

    # 混合
    fresnel2 = nodes.new('ShaderNodeFresnel')
    fresnel2.location = (200, -100)
    fresnel2.inputs['IOR'].default_value = 1.45

    mix = nodes.new('ShaderNodeMixShader')
    mix.location = (600, 0)
    links.new(fresnel2.outputs['Fac'], mix.inputs['Fac'])
    links.new(diffuse.outputs['BSDF'], mix.inputs[1])
    links.new(glossy.outputs['BSDF'], mix.inputs[2])
    links.new(mix.outputs['Shader'], out.inputs['Surface'])

    return mat


# ============================================================
# 缺陷标记材质 — 发光绿色
# ============================================================

def create_defect_marker_material(name="Defect_Marker"):
    """发光绿色材质，用于标记缺陷位置"""
    if not IN_BLENDER:
        return None

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new('ShaderNodeOutputMaterial')
    out.location = (400, 0)

    emit = nodes.new('ShaderNodeEmission')
    emit.location = (100, 0)
    emit.inputs['Color'].default_value = (0.0, 1.0, 0.2, 1.0)
    emit.inputs['Strength'].default_value = 2.5

    links.new(emit.outputs['Emission'], out.inputs['Surface'])
    return mat


def create_defect_text_material(name="Defect_Text"):
    """白色自发光材质，用于缺陷标注文字（可选）"""
    if not IN_BLENDER:
        return None

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new('ShaderNodeOutputMaterial')
    out.location = (400, 0)
    emit = nodes.new('ShaderNodeEmission')
    emit.location = (100, 0)
    emit.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    emit.inputs['Strength'].default_value = 1.5

    links.new(emit.outputs['Emission'], out.inputs['Surface'])
    return mat


# ============================================================
# 地面参考面材质
# ============================================================

def create_ground_material(name="Ground"):
    """深灰色漫反射地面"""
    if not IN_BLENDER:
        return None

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new('ShaderNodeOutputMaterial')
    out.location = (400, 0)

    diffuse = nodes.new('ShaderNodeBsdfDiffuse')
    diffuse.location = (100, 0)
    diffuse.inputs['Color'].default_value = (0.15, 0.15, 0.17, 1.0)
    diffuse.inputs['Roughness'].default_value = 0.9

    links.new(diffuse.outputs['BSDF'], out.inputs['Surface'])
    return mat


# ============================================================
# 工具函数
# ============================================================

def apply_material(obj, material):
    """安全地将材质应用到对象"""
    if not IN_BLENDER or obj is None or material is None:
        return
    if obj.data.materials:
        obj.data.materials[0] = material
    else:
        obj.data.materials.append(material)


def clear_all_materials():
    """删除场景中所有材质"""
    if not IN_BLENDER:
        return
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)
