"""Step-01 配置系统测试"""

import pytest
from mfl_sim.config import (
    SimulationConfig,
    PlateConfig,
    DefectConfig,
    MaterialConfig,
    MagnetizerConfig,
    SensorConfig,
    MeshConfig,
    SolverConfig,
)


class TestPlateConfig:
    def test_default(self):
        p = PlateConfig()
        assert p.length == 200.0
        assert p.width == 100.0
        assert p.thickness == 10.0

    def test_custom(self):
        p = PlateConfig(length=500, width=300, thickness=20)
        assert p.length == 500
        assert p.width == 300
        assert p.thickness == 20


class TestDefectConfig:
    def test_default_slot(self):
        d = DefectConfig()
        assert d.type == "slot"
        assert d.x_center == 100.0
        assert d.depth == 5.0

    def test_hole(self):
        d = DefectConfig(type="hole", diameter=15.0)
        assert d.type == "hole"
        assert d.diameter == 15.0


class TestSensorConfig:
    def test_default(self):
        s = SensorConfig()
        assert s.n_channels == 10
        assert s.lift_off == 1.0

    def test_rejects_zero_channels(self):
        with pytest.raises(ValueError, match="n_channels"):
            SensorConfig(n_channels=0)

    def test_rejects_negative_lift_off(self):
        with pytest.raises(ValueError, match="lift_off"):
            SensorConfig(lift_off=-0.1)

    def test_rejects_bad_component(self):
        with pytest.raises(ValueError, match="不支持的场分量"):
            SensorConfig(measure_components=("Bx", "BadComponent"))


class TestMeshConfig:
    def test_default(self):
        m = MeshConfig()
        assert m.order == 2

    def test_rejects_bad_order(self):
        with pytest.raises(ValueError, match="order"):
            MeshConfig(order=0)


class TestSolverConfig:
    def test_default(self):
        s = SolverConfig()
        assert s.max_iterations == 50
        assert s.damping == 0.7

    def test_rejects_bad_damping(self):
        with pytest.raises(ValueError, match="damping"):
            SolverConfig(damping=0)


class TestSimulationConfig:
    def test_default_creates(self):
        c = SimulationConfig()
        assert c.plate.length == 200.0
        assert c.defects == []
        assert c.sensor.scan_start == 0.0
        assert c.sensor.scan_end == 200.0  # auto-set from plate

    def test_rejects_through_hole(self):
        with pytest.raises(ValueError, match="打穿"):
            SimulationConfig(
                plate=PlateConfig(thickness=10),
                defects=[DefectConfig(depth=12)],
            )

    def test_multi_defect(self):
        c = SimulationConfig(
            plate=PlateConfig(length=400),
            defects=[
                DefectConfig(x_center=100, depth=2),
                DefectConfig(x_center=200, depth=4),
                DefectConfig(x_center=300, depth=6),
            ],
        )
        assert len(c.defects) == 3
        assert c.sensor.scan_end == 400.0
