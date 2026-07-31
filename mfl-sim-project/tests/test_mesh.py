"""Step-04 网格生成器测试"""

import pytest
import tempfile
import os
from netgen.occ import Box, Pnt, Compound

from mfl_sim.config import MeshConfig
from mfl_sim.mesh import generate_fem_mesh, mesh_stats


@pytest.fixture
def simple_compound():
    """简单 Box 几何用于测试"""
    box = Box(Pnt(0, 0, 0), Pnt(100, 50, 10))
    box.mat("steel")
    air = Box(Pnt(-50, -50, -50), Pnt(150, 100, 60))
    air = air - box
    air.mat("air")
    return Compound([box, air])


class TestMeshGeneration:
    def test_generates_mesh(self, simple_compound):
        cfg = MeshConfig(maxh_steel=10.0, maxh_air=30.0)
        mesh = generate_fem_mesh(simple_compound, cfg)
        assert mesh is not None

    def test_nonzero_elements(self, simple_compound):
        cfg = MeshConfig(maxh_steel=10.0, maxh_air=30.0)
        mesh = generate_fem_mesh(simple_compound, cfg)
        stats = mesh_stats(mesh)
        assert stats["n_elements"] > 0, "网格应有正数单元"
        assert stats["n_vertices"] > 0, "网格应有正数节点"

    def test_finer_mesh_more_elements(self, simple_compound):
        cfg_coarse = MeshConfig(maxh_steel=20.0, maxh_air=50.0)
        mesh_coarse = generate_fem_mesh(simple_compound, cfg_coarse)
        ne_coarse = mesh_stats(mesh_coarse)["n_elements"]

        cfg_fine = MeshConfig(maxh_steel=5.0, maxh_air=15.0)
        mesh_fine = generate_fem_mesh(simple_compound, cfg_fine)
        ne_fine = mesh_stats(mesh_fine)["n_elements"]

        assert ne_fine > ne_coarse, (
            f"细网格({ne_fine})应比粗网格({ne_coarse})更多单元"
        )


class TestMeshStats:
    def test_returns_dict(self, simple_compound):
        cfg = MeshConfig()
        mesh = generate_fem_mesh(simple_compound, cfg)
        stats = mesh_stats(mesh)
        assert isinstance(stats, dict)
        assert "n_elements" in stats
        assert "n_vertices" in stats
        assert all(v >= 0 for v in stats.values())
