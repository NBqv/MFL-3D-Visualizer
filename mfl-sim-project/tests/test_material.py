"""Step-02 材料系统测试"""

import numpy as np
import pytest
from pathlib import Path
import tempfile
import os

from mfl_sim.material import BHCurve, MaterialDatabase, MU0, get_material


class TestBHCurve:
    """测试单条 BH 曲线"""

    @pytest.fixture
    def simple_bh(self):
        """构造一个简单的 BH 曲线用于测试"""
        h = np.array([0, 100, 500, 2000, 10000, 50000])
        b = np.array([0.0, 0.15, 0.8, 1.5, 2.0, 2.3])
        return BHCurve("test", h, b)

    def test_mu_r_positive(self, simple_bh):
        """μ_r 必须始终 ≥ 1"""
        b_vals = np.linspace(0.01, 2.2, 50)
        mu = simple_bh.mu_r(b_vals)
        assert np.all(mu >= 1.0), f"μ_r 有值小于 1: {mu[mu < 1]}"

    def test_mu_r_decreasing(self, simple_bh):
        """μ_r 应随 B 增大而减小 (饱和效应)"""
        b_low = np.array([0.5])
        b_high = np.array([1.5])
        assert simple_bh.mu_r(b_low) > simple_bh.mu_r(b_high), \
            "μ_r 应随 B 增大而减小"

    def test_nu_reciprocal(self, simple_bh):
        """ν = 1/(μ₀·μ_r) 应精确成立"""
        b = 1.0
        nu_direct = simple_bh.nu(np.array([b]))
        nu_from_mu = 1.0 / (MU0 * simple_bh.mu_r(np.array([b])))
        assert np.isclose(nu_direct, nu_from_mu, rtol=1e-10)

    def test_bh_consistency(self, simple_bh):
        """B→H→B 往返误差应 < 1%"""
        b_orig = np.linspace(0.1, 2.0, 30)
        h_mid = simple_bh.H(b_orig)
        b_back = simple_bh.B(h_mid)
        rel_err = np.max(np.abs(b_orig - b_back) / (b_orig + 1e-10))
        assert rel_err < 0.01, f"往返误差 {rel_err:.4%} > 1%"

    def test_rejects_non_monotonic_h(self):
        """H 不单调应报错"""
        with pytest.raises(ValueError):
            BHCurve("bad", np.array([0, 100, 50, 200]), np.array([0, 0.1, 0.2, 0.3]))

    def test_rejects_mismatched_lengths(self):
        """H 和 B 长度不同应报错"""
        with pytest.raises(ValueError):
            BHCurve("bad", np.array([0, 100, 200]), np.array([0, 0.1]))

    def test_rejects_too_short(self):
        """数据点太少应报错"""
        with pytest.raises(ValueError):
            BHCurve("bad", np.array([0, 100]), np.array([0, 0.1]))

    def test_initial_mu_r(self, simple_bh):
        """初始磁导率应合理 (钢材: 100-5000)"""
        init = simple_bh.initial_mu_r
        assert 100 < init < 5000, f"初始 μ_r={init} 不合理"

    def test_zero_b(self, simple_bh):
        """B=0 应返回有限值"""
        assert np.isfinite(simple_bh.mu_r(np.array([0.0])))
        assert np.isfinite(simple_bh.nu(np.array([0.0])))
        assert np.isclose(simple_bh.H(np.array([0.0])), 0.0)


class TestMaterialDatabase:
    """测试材料数据库"""

    def test_loads_builtin(self):
        """应自动加载 data/ 目录下的材料"""
        db = MaterialDatabase()
        names = db.list_all()
        assert "S355" in names, f"缺少 S355，可用: {names}"
        assert "Q235" in names
        assert "1018" in names
        assert len(names) >= 3

    def test_get_valid(self):
        """获取已存在的材料"""
        db = MaterialDatabase()
        s355 = db.get("S355")
        assert s355.name == "S355"
        assert isinstance(s355, BHCurve)

    def test_get_invalid(self):
        """获取不存在的材料应报错"""
        db = MaterialDatabase()
        with pytest.raises(KeyError, match="不存在的材料"):
            db.get("不存在的材料")

    def test_register_custom(self):
        """注册自定义材料"""
        db = MaterialDatabase()
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False, encoding="utf-8"
        ) as f:
            f.write("# custom steel\n0,0.0\n100,0.2\n500,1.0\n5000,2.0\n")
            tmp_path = f.name

        try:
            db.register("custom_steel", tmp_path)
            assert "custom_steel" in db.list_all()
            curve = db.get("custom_steel")
            assert curve.name == "custom_steel"
        finally:
            os.unlink(tmp_path)

    def test_contains(self):
        """__contains__ 应正确判断"""
        db = MaterialDatabase()
        assert "S355" in db
        assert "不存在的材料" not in db


class TestBuiltinMaterials:
    """测试内置材料的物理合理性"""

    @pytest.fixture
    def db(self):
        return MaterialDatabase()

    @pytest.mark.parametrize("name", ["S355", "Q235", "1018"])
    def test_mu_r_range(self, db, name):
        """μ_r 在合理范围: 100-5000"""
        curve = db.get(name)
        mu_init = curve.initial_mu_r
        mu_max = curve.max_mu_r
        assert 300 < mu_init < 3000, f"{name} μ_r_init={mu_init:.0f} 不合理"
        assert 800 < mu_max < 5000, f"{name} μ_r_max={mu_max:.0f} 不合理"

    @pytest.mark.parametrize("name", ["S355", "Q235", "1018"])
    def test_saturation_below_3t(self, db, name):
        """饱和 B < 3T (钢材物理极限)"""
        curve = db.get(name)
        assert curve.saturation_B < 2.8, \
            f"{name} B_sat={curve.saturation_B:.2f}T 不合理"

    @pytest.mark.parametrize("name", ["S355", "Q235", "1018"])
    def test_h_at_2t(self, db, name):
        """B=2T 时 H 应 < 500kA/m (正常钢材)"""
        curve = db.get(name)
        h = curve.H(np.array([2.0]))
        assert h < 500_000, f"{name} H(B=2T)={h[0]:.0f} A/m 过高"


class TestGetMaterial:
    """测试全局便捷函数"""

    def test_get_material(self):
        s355 = get_material("S355")
        assert s355.name == "S355"
