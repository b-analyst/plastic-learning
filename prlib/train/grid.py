"""Grid construction for the Phase-1 ablation (WP5, Section 7.1).

Pure helpers that expand the experimental grid into concrete ``ExpCfg`` objects.
Kept separate from the training loop so a notebook can preview / slice the grid
(``describe_grid``) before committing GPU time to it.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import Iterable

from ..config import ExpCfg, ReservoirCfg, RuleCfg, TrainCfg


RULES = ["frozen", "hebbian", "threefactor", "bptt"]
CORE_TASKS = ["smnist_row", "smnist_pixel", "psmnist"]


def make_cfg(
    rule: str,
    task: str,
    seed: int,
    n: int = 1024,
    *,
    epochs: int = 20,
    alpha: float = 0.3,
    rho: float = 1.0,
    lam: float = 1e-4,
    gamma: float = 0.9,
    eta: float = 1e-3,
    lr_decoder: float = 1e-3,
    readout_mode: str = "grad",
    device: str = "cuda",
    **overrides,
) -> ExpCfg:
    """Build one fully-populated ExpCfg for a grid cell."""
    reservoir = ReservoirCfg(n=n, alpha=alpha, rho=rho, seed=seed)
    rule_cfg = RuleCfg(
        name=rule,
        eta=eta,
        lam=lam,
        gamma=gamma,
        readout_mode=readout_mode if rule == "frozen" else "grad",
    )
    train = TrainCfg(
        task=task,
        epochs=epochs,
        lr_decoder=lr_decoder,
        device=device,
        seed=seed,
    )
    cfg = ExpCfg(reservoir=reservoir, rule=rule_cfg, train=train)
    # Apply flat overrides onto the nested train cfg (e.g. copy_delay, batch_size).
    for k, v in overrides.items():
        if hasattr(cfg.train, k):
            setattr(cfg.train, k, v)
        else:
            # stash arbitrary task params on train cfg (copy_* etc.)
            setattr(cfg.train, k, v)
    return cfg


def primary_grid(seeds=(0, 1, 2), n=1024, **kw) -> list[ExpCfg]:
    """4 rules x 3 core tasks x len(seeds) — the H1/H2/H3 grid (Section 7.1)."""
    cfgs = []
    for rule in RULES:
        for task in CORE_TASKS:
            for seed in seeds:
                cfgs.append(make_cfg(rule, task, seed, n=n, **kw))
    return cfgs


def size_sweep_grid(seeds=(0, 1, 2), sizes=(512, 1024, 2048), task="smnist_row", **kw):
    """4 rules x 1 task x len(sizes) x len(seeds) — capacity sweep (Section 7.1)."""
    cfgs = []
    for rule in RULES:
        for n in sizes:
            for seed in seeds:
                cfgs.append(make_cfg(rule, task, seed, n=n, **kw))
    return cfgs


def h4_copy_grid(
    seeds=(0, 1, 2),
    delays=(10, 50, 100, 200),
    lams=(0.0, 1e-5, 1e-4, 1e-3),
    rules=("hebbian", "threefactor"),
    n=256,
    epochs=10,
    **kw,
) -> list[ExpCfg]:
    """H4: copy-task memory/plasticity trade-off. C2 & C3 x delays x lambda x seeds.
    Small models, fast (Section 7.1)."""
    cfgs = []
    for rule in rules:
        for delay in delays:
            for lam in lams:
                for seed in seeds:
                    cfg = make_cfg(
                        rule,
                        "copy",
                        seed,
                        n=n,
                        epochs=epochs,
                        lam=lam,
                        **kw,
                    )
                    cfg.train.copy_delay = delay
                    cfgs.append(cfg)
    return cfgs


def describe_grid(cfgs: Iterable[ExpCfg]) -> list[dict]:
    """Compact, printable summary of a grid (for notebook preview)."""
    rows = []
    for c in cfgs:
        rows.append(
            {
                "rule": c.rule.name,
                "task": c.train.task,
                "n": c.reservoir.n,
                "seed": c.train.seed,
                "lam": c.rule.lam,
                "alpha": c.reservoir.alpha,
                "epochs": c.train.epochs,
                "copy_delay": getattr(c.train, "copy_delay", None),
            }
        )
    return rows
