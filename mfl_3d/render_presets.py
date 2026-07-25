"""
MFL 3D 可视化工具 — 渲染预设

相机视角定义和质量预设，供 scene_builder 使用。
"""

# ============================================================
# Usarek 钢板 (1150×500mm) 渲染视角
# ============================================================

VIEWS_USAREK = [
    ("01_wide",        (800, -700, 500)),
    ("02_top",         (575, 0, 300)),
    ("03_angle",       (500, -300, 200)),
    ("04_side",        (575, 400, 50)),
    ("05_bottom",      (575, -300, -100)),
    ("06_close",       (700, -100, 80)),
]

# ============================================================
# Q235 钢板 (160×80mm) 视角
# ============================================================

VIEWS_Q235 = [
    ("01_top",         (80, 0, 80)),
    ("02_angle",       (60, -40, 40)),
    ("03_side",        (80, 50, 10)),
    ("04_bottom",      (80, -30, -20)),
]

# ============================================================
# 验证专用视角 — 保证每个缺陷都能被看到
# ============================================================

VERIFY_VIEWS_USAREK = [
    # 全局俯视：确保所有缺陷在视野内
    ("verify_01_topdown_all",  (575, 0, 350),
     "俯视全景 — 4个缺陷标记必须全部可见"),

    # 4 个缺陷特写
    ("verify_02_slot1_230mm",  (230, -80, 60),
     "Slot 1 特写 (x=230mm, 深=2mm)"),
    ("verify_03_slot2_460mm",  (460, -80, 60),
     "Slot 2 特写 (x=460mm, 深=4mm)"),
    ("verify_04_slot3_690mm",  (690, -80, 60),
     "Slot 3 特写 (x=690mm, 深=6mm)"),
    ("verify_05_slot4_920mm",  (920, -80, 60),
     "Slot 4 特写 (x=920mm, 深=8mm)"),

    # 侧面看 MFL 曲面高度
    ("verify_06_side_profile", (575, 300, 15),
     "侧面 — MFL曲面高度起伏"),

    # 底部仰视缺陷标记
    ("verify_07_bottom_markers", (575, -300, -100),
     "底部仰视 — 缺陷标记球透过钢板可见"),
]

# ============================================================
# 渲染质量预设
# ============================================================

QUALITY_DRAFT = {
    'resolution': (960, 540),
    'samples': 64,
    'engine': 'BLENDER_EEVEE',
    'label': 'draft',
}

QUALITY_PREVIEW = {
    'resolution': (1280, 720),
    'samples': 128,
    'engine': 'BLENDER_EEVEE',
    'label': 'preview',
}

QUALITY_FINAL = {
    'resolution': (1920, 1080),
    'samples': 256,
    'engine': 'CYCLES',
    'label': 'final',
}

QUALITY_ULTRA = {
    'resolution': (3840, 2160),
    'samples': 512,
    'engine': 'CYCLES',
    'label': 'ultra',
}


def get_views_for_plate(plate_length_mm):
    """根据钢板长度自动选择视角预设。"""
    if plate_length_mm <= 200:
        return VIEWS_Q235
    return VIEWS_USAREK


def get_verify_views():
    """返回验证专用视角预设。"""
    return VERIFY_VIEWS_USAREK


def get_quality_preset(name='preview'):
    """根据名称返回质量预设字典。"""
    presets = {
        'draft': QUALITY_DRAFT,
        'preview': QUALITY_PREVIEW,
        'final': QUALITY_FINAL,
        'ultra': QUALITY_ULTRA,
    }
    return presets.get(name, QUALITY_PREVIEW)
