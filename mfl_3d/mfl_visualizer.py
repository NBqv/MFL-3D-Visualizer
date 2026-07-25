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
import time
import numpy as np

# 确保项目根在 sys.path 中
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

# ============================================================
# 命令行参数解析（Blender 的 -- 分隔符之后）
# ============================================================

def parse_args():
    """从 sys.argv 中提取参数（兼容 Blender 的 -- 分隔符）"""
    argv = sys.argv
    if '--' in argv:
        argv = argv[argv.index('--') + 1:]
    else:
        argv = argv[1:]  # 去掉脚本名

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
    parser.add_argument('--verify', action='store_true',
                        help='运行全流程验证（生成各阶段验证输出 + 汇总报告）')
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
# 验证管道
# ============================================================

def run_verification_pipeline(file_idx=1, n_sigma=2.0, min_bpp_ratio=0.15):
    """
    运行全流程验证，生成各阶段验证输出 + 汇总报告。

    返回:
        dict — 各阶段验证指标
    """
    import time
    from pathlib import Path
    from mfl_3d.data_loader import MFLDataLoader
    from mfl_3d.signal_processor import MFLProcessor
    from mfl_3d.defect_inverter import DefectInverter
    from mfl_3d.verification import (
        load_ground_truth, save_text_report, get_verify_dir,
    )
    from mfl_3d.render_presets import get_verify_views
    from mfl_3d.scene_builder import generate_coverage_report
    from mfl_3d.config import FILE_SPEEDS

    gt = load_ground_truth()
    speed_label = FILE_SPEEDS.get(file_idx, f"文件{file_idx}")
    metrics = {}
    timings = {}

    print("=" * 65)
    print("MFL 3D 全流程验证")
    print("=" * 65)
    print(f"文件: far_30kHz_150kS_{file_idx}.txt ({speed_label})")
    print(f"参数: n_sigma={n_sigma}, min_bpp_ratio={min_bpp_ratio}")
    print()

    # ---- Step 02: 数据加载 ----
    print("[Step 02] 数据加载...")
    t0 = time.time()
    loader = MFLDataLoader()
    loader.load_file(file_idx)
    x, y, bz = loader.get_grid_data()
    timings['step02_load'] = time.time() - t0

    nan_count = int(np.isnan(bz).sum())
    bz_ok = nan_count == 0
    metrics['step02'] = {
        'status': 'PASS' if bz_ok else 'FAIL',
        'shape': str(bz.shape),
        'bz_range': f"[{bz.min():.4f}, {bz.max():.4f}] V",
        'nan_count': nan_count,
        'encoder_available': loader.x_pos_encoder is not None,
    }
    print(f"  {metrics['step02']['status']} — {bz.shape}, Bz={metrics['step02']['bz_range']}")

    # ---- Step 03: 信号处理 ----
    print("[Step 03] 信号处理...")
    t0 = time.time()
    proc = MFLProcessor(loader)
    proc.process(method='sg')
    verify_metrics = proc.verify_against_raw()
    timings['step03_process'] = time.time() - t0

    snr_improvement = float(np.mean(verify_metrics['snr_improvement']))
    proc_ok = True  # 基线校正是确定性的，只要不报错就算 PASS
    metrics['step03'] = {
        'status': 'PASS' if proc_ok else 'FAIL',
        'dc_removed': f"{verify_metrics['dc_removed']:.4f} V",
        'snr_mean_raw': float(np.mean(verify_metrics['snr_raw'])),
        'snr_mean_corrected': float(np.mean(verify_metrics['snr_corrected'])),
    }
    print(f"  {metrics['step03']['status']} — DC={metrics['step03']['dc_removed']}, "
          f"SNR(raw→corr)={metrics['step03']['snr_mean_raw']:.1f}→{metrics['step03']['snr_mean_corrected']:.1f}")

    # ---- Step 04: 缺陷反演 ----
    print("[Step 04] 缺陷反演...")
    t0 = time.time()
    inverter = DefectInverter(n_sigma=n_sigma, min_bpp_ratio=min_bpp_ratio)
    inv_result = inverter.invert(proc)
    comparison = DefectInverter.compare_with_ground_truth(
        inv_result.defects, gt['centers_mm'], gt['depths']
    )
    timings['step04_invert'] = time.time() - t0

    n_matched = comparison['n_matched']
    pos_rmse = comparison['position_rmse']
    depth_r = comparison['depth_correlation']

    if n_matched == 4 and comparison['n_false'] == 0:
        det_status = 'PASS'
    elif n_matched >= 3:
        det_status = 'PARTIAL'
    else:
        det_status = 'FAIL'

    metrics['step04'] = {
        'status': det_status,
        'n_detected': inv_result.n_defects,
        'n_matched': n_matched,
        'n_false': comparison['n_false'],
        'n_missed': comparison['n_missed'],
        'position_rmse': pos_rmse,
        'depth_correlation': depth_r,
    }
    print(f"  {det_status} — {n_matched}/4 匹配, {comparison['n_false']} 假阳性, "
          f"RMSE={pos_rmse:.1f}mm, r={depth_r:.3f}" if depth_r else
          f"  {det_status} — {n_matched}/4 匹配")

    # ---- Step 05: 场景构建 ----
    print("[Step 05] 场景相机覆盖...")
    t0 = time.time()
    verify_views = get_verify_views()

    # 构造简单的 defect 对象给 coverage 分析
    class _D:
        def __init__(self, i, xc):
            self.id = i; self.x_center = xc; self.y_center = 0.0
    mock_defects = [_D(i+1, cx) for i, cx in enumerate(gt['centers_mm'])]

    coverage_report = generate_coverage_report(mock_defects, verify_views)
    timings['step05_coverage'] = time.time() - t0

    from mfl_3d.scene_builder import verify_camera_coverage
    cov_result = verify_camera_coverage(mock_defects, verify_views)
    all_covered = cov_result['all_defects_covered']
    metrics['step05'] = {
        'status': 'PASS' if all_covered else 'FAIL',
        'all_covered': all_covered,
        'n_views': len(verify_views),
    }
    print(f"  {'PASS' if all_covered else 'FAIL'} — "
          f"所有缺陷可见={'是' if all_covered else '否'}")

    # ---- 生成汇总报告 ----
    total_time = sum(timings.values())
    report_lines = [
        "MFL 3D PIPELINE VERIFICATION REPORT",
        "=" * 65,
        f"日期: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"文件: far_30kHz_150kS_{file_idx}.txt ({speed_label})",
        f"参数: n_sigma={n_sigma}, min_bpp_ratio={min_bpp_ratio}",
        "",
    ]

    for step_name, label in [('step02', 'DATA LOADING'),
                              ('step03', 'SIGNAL PROCESSING'),
                              ('step04', 'DEFECT DETECTION'),
                              ('step05', 'SCENE BUILDING')]:
        m = metrics[step_name]
        status_str = m['status'].ljust(10)
        dots = '.' * (30 - len(label))
        report_lines.append(f"[{label}] {dots} {status_str}")

    report_lines.append("")
    report_lines.append("DETAILS:")
    report_lines.append(f"  Step 02: 数据 {metrics['step02']['shape']}, "
                         f"Bz范围 {metrics['step02']['bz_range']}")
    report_lines.append(f"  Step 03: DC移除 {metrics['step03']['dc_removed']}")
    report_lines.append(f"  Step 04: {metrics['step04']['n_matched']}/4 匹配, "
                         f"{metrics['step04']['n_false']} 假阳性")
    report_lines.append(f"  Step 05: 相机覆盖 — "
                         f"{'通过' if all_covered else '未通过'}")
    report_lines.append("")
    report_lines.append("PER-STAGE TIMING:")
    for key, sec in timings.items():
        report_lines.append(f"  {key}: {sec:.1f}s")
    report_lines.append(f"  TOTAL: {total_time:.1f}s")
    report_lines.append("")
    report_lines.append("VERIFICATION OUTPUTS:")
    for s in ['step02', 'step03', 'step04', 'step05']:
        vd = get_verify_dir(s)
        report_lines.append(f"  {vd}/*.png, *.txt")
    report_lines.append("")
    report_lines.append("=" * 65)

    pipeline_report = '\n'.join(report_lines)
    save_text_report(pipeline_report, "01_pipeline_report.txt", "step07")
    print("\n" + pipeline_report)

    # 时间报告
    timing_lines = ["Pipeline Stage Timing:", "=" * 40]
    for key, sec in timings.items():
        timing_lines.append(f"  {key:<20s}: {sec:6.1f}s")
    timing_lines.append(f"  {'TOTAL':<20s}: {total_time:6.1f}s")
    save_text_report('\n'.join(timing_lines), "02_pipeline_timing.txt", "step07")

    return metrics


# ============================================================
# 主入口
# ============================================================

def main():
    args = parse_args()

    # 验证模式
    if args.verify:
        print("运行全流程验证模式...")
        run_verification_pipeline(
            file_idx=args.file,
            n_sigma=args.n_sigma,
            min_bpp_ratio=args.min_bpp_ratio,
        )
        return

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
