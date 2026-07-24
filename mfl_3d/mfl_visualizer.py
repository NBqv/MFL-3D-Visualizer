"""
MFL 3D 可视化工具 — 主脚本

在 Blender 内运行，串接全流程：
  数据加载 → 信号处理 → 缺陷反演 → 3D 场景构建 → 多视角渲染

用法:
  blender --background --python mfl_3d/mfl_visualizer.py
  blender --background --python mfl_3d/mfl_visualizer.py -- --file 1 --quality final

参数（-- 之后）:
  --file N      数据文件编号 1-6，默认 1
  --quality     渲染质量: draft / preview / final / ultra，默认 preview
  --output DIR  输出目录
  --no-render   只建场景不渲染
"""

import sys
import os
import argparse
import json

# 确保项目根在 sys.path 中
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

# ============================================================
# 命令行参数解析（Blender 的 -- 分隔符之后）
# ============================================================

def parse_args():
    """从 sys.argv 中提取 -- 之后的参数"""
    argv = sys.argv
    if '--' in argv:
        argv = argv[argv.index('--') + 1:]
    else:
        argv = []

    parser = argparse.ArgumentParser(description='MFL 3D Visualizer')
    parser.add_argument('--file', type=int, default=1,
                        help='数据文件编号 (1-6)')
    parser.add_argument('--quality', type=str, default='preview',
                        choices=['draft', 'preview', 'final', 'ultra'],
                        help='渲染质量')
    parser.add_argument('--output', type=str, default=None,
                        help='输出目录')
    parser.add_argument('--no-render', action='store_true',
                        help='只构建场景，不渲染')
    parser.add_argument('--n-sigma', type=float, default=2.0,
                        help='缺陷检测阈值 (×σ)')
    parser.add_argument('--min-bpp-ratio', type=float, default=0.15,
                        help='最小Bpp比例过滤')
    return parser.parse_args(argv)


# ============================================================
# 数据处理（在 Blender 外部也能运行的部分）
# ============================================================

def run_data_pipeline(file_idx=1, n_sigma=2.0, min_bpp_ratio=0.15):
    """
    执行数据处理全流程：加载 → 处理 → 反演。

    返回:
        inversion_result, processor
    """
    from mfl_3d.data_loader import MFLDataLoader
    from mfl_3d.signal_processor import MFLProcessor
    from mfl_3d.defect_inverter import DefectInverter

    print("=" * 60)
    print("MFL 3D Visualizer — 数据处理")
    print("=" * 60)

    # 1. 加载
    loader = MFLDataLoader()
    loader.load_file(file_idx)
    loader.summary()

    # 2. 信号处理
    proc = MFLProcessor(loader)
    proc.process(method='sg')

    # 3. 缺陷反演
    inverter = DefectInverter(n_sigma=n_sigma, min_bpp_ratio=min_bpp_ratio)
    result = inverter.invert(proc)
    print(inverter.report())

    return result, proc


# ============================================================
# Blender 场景 + 渲染
# ============================================================

def run_blender_pipeline(result, proc, args):
    """在 Blender 内构建场景并渲染"""
    import bpy

    from mfl_3d.scene_builder import (
        build_complete_scene, setup_camera, render_to_file,
    )
    from mfl_3d.render_presets import (
        VIEWS_USAREK, QUALITY_DRAFT, QUALITY_PREVIEW,
        QUALITY_FINAL, QUALITY_ULTRA,
    )

    # 输出目录
    output_dir = args.output or os.path.join(PROJECT_DIR, 'mfl_3d', 'output')
    os.makedirs(output_dir, exist_ok=True)

    # 导出缺陷参数 JSON
    json_path = os.path.join(output_dir, 'defects.json')
    result.to_json(json_path)

    # 质量设置
    quality_map = {
        'draft': QUALITY_DRAFT,
        'preview': QUALITY_PREVIEW,
        'final': QUALITY_FINAL,
        'ultra': QUALITY_ULTRA,
    }
    q = quality_map.get(args.quality, QUALITY_PREVIEW)

    # 构建场景
    scene = build_complete_scene(result, proc, z_offset=1.0)

    # 渲染
    if not args.no_render:
        print("\n" + "=" * 60)
        print(f"渲染: {args.quality} ({q['resolution'][0]}×{q['resolution'][1]}, {q['samples']} samples)")
        print("=" * 60)

        for name, loc, _desc in VIEWS_USAREK:
            print(f"  [{name}] {loc}")
            cam_name = f"Cam_{name}"
            setup_camera(loc, name=cam_name)
            filepath = os.path.join(output_dir, f"mfl_{name}.png")
            render_to_file(filepath, resolution=q['resolution'],
                           samples=q['samples'], engine=q['engine'])

    # 保存 .blend 文件
    blend_path = os.path.join(output_dir, 'mfl_scene.blend')
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    print(f"\n  [OK] 场景已保存: {blend_path}")

    return output_dir


# ============================================================
# 主入口
# ============================================================

def main():
    args = parse_args()

    print(f"\n配置: 文件{args.file}, 质量={args.quality}, "
          f"n_sigma={args.n_sigma}, min_bpp_ratio={args.min_bpp_ratio}")

    # 阶段1: 数据处理
    result, proc = run_data_pipeline(
        file_idx=args.file,
        n_sigma=args.n_sigma,
        min_bpp_ratio=args.min_bpp_ratio,
    )

    # 阶段2: Blender 场景
    try:
        import bpy
        output_dir = run_blender_pipeline(result, proc, args)
        print(f"\n{'=' * 60}")
        print(f"完成! 输出目录: {output_dir}")
        print(f"{'=' * 60}")
    except ImportError:
        print("\n⚠ 未检测到 Blender 环境。")
        print("  数据处理已完成，缺陷参数已就绪。")
        print("  要在 Blender 中构建 3D 场景，请运行:")
        print(f"    blender --background --python {__file__}")

    return result, proc


if __name__ == "__main__":
    main()
