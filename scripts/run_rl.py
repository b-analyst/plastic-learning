#!/usr/bin/env python3
"""Phase-2 (conditional) — train the reservoir RL agent on velocity-masked
CartPole (WP6, Section 7.4). Requires `pip install gymnasium`.

    python scripts/run_rl.py --episodes 300 --plastic
    python scripts/run_rl.py --episodes 300 --no-plastic   # frozen-reservoir baseline

The PPO-LSTM baseline is run separately via CleanRL's ppo_lstm.py on the same
MaskVelocityWrapper env (see prlib/train/rl.py docstring).
"""

from __future__ import annotations

import argparse

from prlib.train.rl import RLCfg, train_reservoir_rl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--eta", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--mask-velocity", dest="mask_velocity", action="store_true", default=True)
    p.add_argument("--no-mask-velocity", dest="mask_velocity", action="store_false")
    p.add_argument("--plastic", dest="plastic", action="store_true", default=True)
    p.add_argument("--no-plastic", dest="plastic", action="store_false")
    args = p.parse_args()

    cfg = RLCfg(
        episodes=args.episodes,
        n=args.n,
        eta=args.eta,
        seed=args.seed,
        device=args.device,
        mask_velocity=args.mask_velocity,
        plastic=args.plastic,
    )
    returns, _ = train_reservoir_rl(cfg)
    print(f"final avg return (last 25): {sum(returns[-25:]) / min(25, len(returns)):.1f}")


if __name__ == "__main__":
    main()
