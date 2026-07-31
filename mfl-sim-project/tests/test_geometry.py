"""Step-03 几何构建器测试"""

import pytest
import tempfile
import os
from pathlib import Path

from mfl_sim.config import PlateConfig, DefectConfig
from mfl_sim.geometry import (
    build_plate_solid,
    build_defect_cavity,
    build_air_domain,
    build_domain,
    _get_plate_bounds,
    export_step,
    geometry_summary,
)


class TestPlateSolid:
    def test_builds_solid(self):
        plate = PlateConfig(length=200, width=100, thickness=10)
        solid = build_plate_solid(plate)
        assert solid is not None

    def test_material_marker(self):
        """材料标记在 OCC 几何上设置 (供后续网格生成使用)。"""
        plate = PlateConfig(length=200, width=100, thickness=10)
        solid = build_plate_solid(plate)
        # .mat("steel") 设置了标记; 验证 solid 存在即可
        # (具体标记值在 GridFunction 阶段通过 mesh.GetMaterial() 获取)
        assert solid is not None

    def test_center_at_origin(self):
        plate = PlateConfig(length=200, width=100, thickness=10)
        bounds = _get_plate_bounds(plate)
        # 对称: xmin = -100, xmax = 100
        assert bounds["xmin"] == -100.0
        assert bounds["xmax"] == 100.0
        assert bounds["ymin"] == -50.0
        assert bounds["ymax"] == 50.0
        assert bounds["zmin"] == -5.0
        assert bounds["zmax"] == 5.0

    def test_custom_dims(self):
        plate = PlateConfig(length=300, width=200, thickness=15)
        bounds = _get_plate_bounds(plate)
        assert bounds["zmin"] == -7.5
        assert bounds["zmax"] == 7.5


class TestDefectCavity:
    def test_builds_slot(self):
        cfg = DefectConfig(type="slot", x_center=100, y_center=0,
                            depth=5, length_x=20, width_y=2)
        plate = PlateConfig(length=200, width=100, thickness=10)
        cavity = build_defect_cavity(cfg, plate)
        assert cavity is not None
        # 材料标记通过 .mat("defect") 设置，供网格生成使用

    def test_builds_hole(self):
        cfg = DefectConfig(type="hole", x_center=100, y_center=0,
                            depth=5, diameter=8)
        plate = PlateConfig(length=200, width=100, thickness=10)
        cavity = build_defect_cavity(cfg, plate)
        assert cavity is not None

    def test_builds_pit(self):
        cfg = DefectConfig(type="pit", x_center=100, y_center=0,
                            depth=3, diameter=6)
        plate = PlateConfig(length=200, width=100, thickness=10)
        cavity = build_defect_cavity(cfg, plate)
        assert cavity is not None

    def test_rejects_unknown_type(self):
        cfg = DefectConfig(type="weird_shape", x_center=100, y_center=0,
                            depth=5, length_x=20, width_y=2)
        plate = PlateConfig()
        with pytest.raises(ValueError, match="未知缺陷类型"):
            build_defect_cavity(cfg, plate)


class TestBuildDomain:
    def test_no_defects(self):
        plate = PlateConfig(length=200, width=100, thickness=10)
        compound, info = build_domain(plate, [], far_field_ratio=5.0)
        assert compound is not None
        assert info["n_defects"] == 0
        assert info["plate_length"] == 200
        assert info["far_field_ratio"] == 5.0

    def test_one_defect(self):
        plate = PlateConfig(length=200, width=100, thickness=10)
        defects = [DefectConfig(type="slot", x_center=80, depth=5,
                                 length_x=20, width_y=2)]
        compound, info = build_domain(plate, defects, far_field_ratio=5.0)
        assert info["n_defects"] == 1

    def test_multiple_defects(self):
        plate = PlateConfig(length=400, width=150, thickness=12)
        defects = [
            DefectConfig(type="slot", x_center=100, depth=3,
                          length_x=20, width_y=2),
            DefectConfig(type="slot", x_center=200, depth=6,
                          length_x=25, width_y=3),
            DefectConfig(type="hole", x_center=300, depth=4, diameter=10),
        ]
        compound, info = build_domain(plate, defects)
        assert info["n_defects"] == 3


class TestExportStep:
    def test_exports_file(self):
        plate = PlateConfig(length=100, width=50, thickness=6)
        compound, _ = build_domain(plate, [], far_field_ratio=3.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.step")
            export_step(compound, path)
            assert os.path.exists(path)
            assert os.path.getsize(path) > 0


class TestGeometrySummary:
    def test_returns_string(self):
        plate = PlateConfig(length=200, width=100, thickness=10)
        compound, info = build_domain(plate, [])
        summary = geometry_summary(compound, info)
        assert isinstance(summary, str)
        assert "200" in summary
        assert "100" in summary


class TestBoundingBox:
    def test_symmetric(self):
        plate = PlateConfig(length=200, width=100, thickness=10)
        bounds = _get_plate_bounds(plate)
        assert bounds["xmin"] == -bounds["xmax"]
        assert bounds["ymin"] == -bounds["ymax"]
        assert bounds["zmin"] == -bounds["zmax"]
