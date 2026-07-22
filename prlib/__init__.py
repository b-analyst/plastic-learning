"""prlib — Plastic Reservoir ablation study.

A recurrent rate-ReLU reservoir feeding a trained readout, learned under four
interchangeable rules (frozen ESN / Hebbian / three-factor / BPTT) on the same
temporal-classification tasks. See the implementation plan for the scientific
framing; the public surface here is:

    from prlib import ExpCfg, Reservoir, ReadoutHead, build_rule, train_one
    from prlib.train import primary_grid, size_sweep_grid, h4_copy_grid
    from prlib.data import get_task, get_task_meta
    from prlib.eval import make_all_figures
"""

from .config import ExpCfg, ReservoirCfg, RuleCfg, TrainCfg
from .model import PolicyHead, ReadoutHead, Reservoir, build_rule
from .train import train_one

__all__ = [
    "ExpCfg",
    "ReservoirCfg",
    "RuleCfg",
    "TrainCfg",
    "Reservoir",
    "ReadoutHead",
    "PolicyHead",
    "build_rule",
    "train_one",
]

__version__ = "0.1.0"
