"""独立子进程 STL 生成器 — 避免 NGSolve 在 Streamlit 中的状态污染。

用法:
    python stl_writer.py <output.stl> <length> <width> <thickness>
        [slot:x_center,y_center,depth,length_x,width_y [...]]
"""

import sys
import json
from pathlib import Path

# 确保能找到 mfl_sim 包 (子进程需要)
sys.path.insert(0, str(Path(__file__).parent.parent))

from netgen.occ import Box, Pnt, OCCGeometry
from mfl_sim.config import PlateConfig, DefectConfig
from mfl_sim.geometry import build_plate_solid, build_defect_cavity


def generate_stl(
    output_path: str,
    plate_cfg: PlateConfig,
    defects: list,
    maxh: float = 2.0,
):
    """生成 STL 文件 (独立进程, 干净 NGSolve 状态)。"""
    plate = build_plate_solid(plate_cfg)
    for d in defects:
        cavity = build_defect_cavity(d, plate_cfg)
        plate = plate - cavity

    for attempt in range(3):
        mh = maxh * (1.5 ** attempt)
        geo = OCCGeometry(plate)
        mesh = geo.GenerateMesh(maxh=mh)
        if mesh.ne > 0:
            break
    else:
        raise RuntimeError("网格生成失败: 所有尝试均为0单元")

    # 用相对路径导出 (避免中文路径编码问题)
    out = Path(output_path)
    cwd = Path.cwd()
    rel_path = out.relative_to(cwd) if out.is_relative_to(cwd) else out

    mesh.Export(str(rel_path), "STL Format")

    # 验证
    if not out.exists() or out.stat().st_size == 0:
        # 检查是否写到了当前目录
        alt = cwd / out.name
        if alt.exists() and alt.stat().st_size > 0:
            import shutil
            shutil.move(str(alt), str(out))
        else:
            # 列出当前目录和output目录
            cwd_files = list(cwd.glob("*.stl"))
            out_files = list(out.parent.glob("*.stl")) if out.parent.exists() else []
            raise RuntimeError(
                f"STL 文件写入失败:\n"
                f"  目标: {out} (存在={out.exists()})\n"
                f"  cwd: {cwd}\n"
                f"  cwd STL: {cwd_files}\n"
                f"  output STL: {out_files}"
            )

    print(f"OK:{mesh.ne}:{out.stat().st_size}")


def main():
    """CLI 入口 — 从命令行参数或 JSON stdin 构建几何。"""
    if len(sys.argv) >= 2 and sys.argv[1].endswith(".json"):
        # JSON 方式: python stl_writer.py config.json output.stl maxh
        with open(sys.argv[1]) as f:
            data = json.load(f)
        plate = PlateConfig(**data["plate"])
        defects = [DefectConfig(**d) for d in data.get("defects", [])]
        output = sys.argv[2] if len(sys.argv) > 2 else "output.stl"
        maxh = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    else:
        raise SystemExit("Usage: python stl_writer.py <config.json> <output.stl> [maxh]")

    generate_stl(output, plate, defects, maxh)


if __name__ == "__main__":
    main()
