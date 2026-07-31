"""mfl_sim — 开源 MFL 磁通量泄漏仿真平台

用法:
    from mfl_sim import SimulationConfig, run_simulation

    config = SimulationConfig(...)
    result = run_simulation(config)
    print(result.bz_grid.shape)
"""

__version__ = "0.1.0"
__author__ = "MFL-Sim contributors"
__license__ = "MIT"
