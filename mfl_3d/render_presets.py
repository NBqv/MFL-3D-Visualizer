"""
MFL 3D 可视化工具 — 渲染预设

预定义的多视角渲染方案 + 验证视角。
"""

# ============================================================
# Usarek S355 钢板 (1150×500×10mm)
# ============================================================

VIEWS_USAREK = [
    ("01_overview",    (800, -600, 500),   "45° 全景俯瞰"),
    ("02_top",         (0, 0, 700),         "正上方俯视"),
    ("03_front",       (1000, 0, 0),        "正面平视"),
    ("04_side",        (0, 800, 0),         "侧面平视"),
    ("05_bottom",      (0, -500, -200),     "底部仰视（看缺陷）"),
    ("06_closeup",     (600, -150, 150),    "缺陷区域特写"),
]

# ============================================================
# Q235 钢板 (160×80×8mm) — 未来自研装置
# ============================================================

VIEWS_Q235 = [
    ("01_overview",    (120, -80, 70),      "45° 全景"),
    ("02_top",         (0, 0, 60),           "正上方俯视"),
    ("03_front",       (150, 0, 0),          "正面平视"),
    ("04_side",        (0, 120, 0),          "侧面平视"),
    ("05_bottom",      (0, -80, -30),        "底部仰视"),
]

# ============================================================
# 验证专用视角 — 保证每个缺陷都能被看到
# ============================================================

VERIFY_VIEWS_USAREK = [
    ("verify_01_topdown_all",  (575, 0, 350),
     "俯视全景 — 4个缺陷标记必须全部可见"),

    ("verify_02_slot1_230mm",  (230, -80, 60),
     "Slot 1 特写 (x=230mm, 深=2mm)"),
    ("verify_03_slot2_460mm",  (460, -80, 60),
     "Slot 2 特写 (x=460mm, 深=4mm)"),
    ("verify_04_slot3_690mm",  (690, -80, 60),
     "Slot 3 特写 (x=690mm, 深=6mm)"),
    ("verify_05_slot4_920mm",  (920, -80, 60),
     "Slot 4 特写 (x=920mm, 深=8mm)"),

    ("verify_06_side_profile", (575, 300, 15),
     "侧面 — MFL曲面高度起伏"),

    ("verify_07_bottom_markers", (575, -300, -100),
     "底部仰视 — 缺陷标记球透过钢板可见"),
]

# ============================================================
# 渲染质量预设
# ============================================================

QUALITY_DRAFT = {
    "resolution": (960, 540),
    "samples": 64,
    "engine": "CYCLES",
}

QUALITY_PREVIEW = {
    "resolution": (1280, 720),
    "samples": 256,
    "engine": "CYCLES",
}

QUALITY_FINAL = {
    "resolution": (1920, 1080),
    "samples": 1024,
    "engine": "CYCLES",
}

QUALITY_ULTRA = {
    "resolution": (3840, 2160),
    "samples": 2048,
    "engine": "CYCLES",
}


def get_views_for_plate(plate_length_mm):
    """根据钢板尺寸自动选择合适的视角组"""
    if plate_length_mm > 500:
        return VIEWS_USAREK
    else:
        return VIEWS_Q235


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
