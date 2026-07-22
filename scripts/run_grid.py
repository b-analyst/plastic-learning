#!/usr/bin/env python3
"""Launch the Phase-1 ablation grid (WP5, Section 7.1).

Examples
--------
    # primary grid: 4 rules x 3 tasks x 3 seeds at n=1024
    python scripts/run_grid.py --grid primary --seeds 0 1 2 --n 1024

    # size sweep on row-sMNIST
    python scripts/run_grid.py --grid size --sizes 512 1024 2048 --seeds 0 1 2

    # H4 copy-task memory/decay sweep
    python scripts/run_grid.py --grid h4 --seeds 0 1 2

    # single condition/task from a YAML
    python scripts/run_grid.py --config configs/C3_threefactor.yaml --task smnist_row

Results land in ``results/{task}/{rule}/seed{seed}_n{n}.json`` (+ a .pt
checkpoint). Point ``prlib.eval.make_all_figures`` at ``results/`` afterwards.
"""

from __future__ import annotations

import argparse

from prlib.config import ExpCfg
from prlib.train import (
    h4_copy_grid,
    primary_grid,
    size_sweep_grid,
    train_one,
)


def build_grid(args):
    if args.config:
        cfg = ExpCfg.from_yaml(args.config)
        if args.task:
            cfg.train.task = args.task
        for s in args.seeds:
            c = ExpCfg.from_dict(cfg.to_dict())
            c.train.seed = s
            c.reservoir.seed = s
            if args.epochs:
                c.train.epochs = args.epochs
            c.train.device = args.device
            yield c
        return

    kw = dict(device=args.device)
    if args.epochs:
        kw["epochs"] = args.epochs
    if args.grid == "primary":
        grid = primary_grid(seeds=tuple(args.seeds), n=args.n, **kw)
    elif args.grid == "size":
        grid = size_sweep_grid(seeds=tuple(args.seeds), sizes=tuple(args.sizes), **kw)
    elif args.grid == "h4":
        grid = h4_copy_grid(seeds=tuple(args.seeds), **kw)
    else:
        raise ValueError(f"unknown grid '{args.grid}'")
    yield from grid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grid", choices=["primary", "size", "h4"], default="primary")
    p.add_argument("--config", type=str, default=None, help="run a single YAML condition")
    p.add_argument("--task", type=str, default=None, help="override task for --config")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048])
    p.add_argument("--epochs", type=int, default=0, help="override epochs (0 = config default)")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--results-dir", type=str, default="results")
    args = p.parse_args()

    grid = list(build_grid(args))
    print(f"Running {len(grid)} grid cells -> {args.results_dir}/")
    for i, cfg in enumerate(grid):
        print(f"\n=== [{i + 1}/{len(grid)}] {cfg.rule.name} / {cfg.train.task} "
              f"/ n={cfg.reservoir.n} / seed={cfg.train.seed} ===")
        res = train_one(cfg, results_dir=args.results_dir, verbose=True)
        print(f"    -> test_acc={res.test_acc:.4f}  ({res.wall_time_s:.1f}s)")


if __name__ == "__main__":
    main()
