"""Phase-2 RL control (WP6, Section 7.4) — CONDITIONAL, runs only if Phase 1
shows C2/C3 are viable.

Implements the RL-native form of C3: an actor-critic with eligibility traces
(Sutton & Barto Ch. 13). The reservoir produces the recurrent state; a
``PolicyHead`` (actor + critic) is trained by policy gradient; and the scalar
**advantage** — here the online TD error ``δ_t = r_t + γ V(s_{t+1}) − V(s_t)`` —
is the third factor modulating the reservoir eligibility trace::

    e_t   = γ_e e_{t-1} + ψ_t ⊗ h_{t-1}
    ΔJ    = η · δ_t · (c ⊙ e_t),   J ← (1-λ) J        # c: fixed random credit vector

Partial observability (velocity masked on CartPole) is what forces the recurrent
memory to earn its place. ``gymnasium`` is imported lazily so the core Phase-1
package has no hard RL dependency.

The PPO-LSTM baseline (Section 7.4) is intentionally *not* vendored here — adapt
CleanRL's single-file ``ppo_lstm.py`` on the velocity-masked env for that number.
This module provides the custom reservoir agent that the baseline is compared to.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ..config import ReservoirCfg
from ..model.decoder import PolicyHead
from ..model.reservoir import Reservoir


def make_masked_cartpole(env_id: str = "CartPole-v1", mask_velocity: bool = True):
    """CartPole with velocity dims (indices 1, 3) zeroed — partial observability."""
    import gymnasium as gym

    class MaskVelocityWrapper(gym.ObservationWrapper):
        VEL_IDX = (1, 3)  # cart velocity, pole angular velocity

        def observation(self, obs):
            obs = np.asarray(obs, dtype=np.float32).copy()
            for i in self.VEL_IDX:
                obs[i] = 0.0
            return obs

    env = gym.make(env_id)
    return MaskVelocityWrapper(env) if mask_velocity else env


@dataclass
class RLCfg:
    env_id: str = "CartPole-v1"
    mask_velocity: bool = True
    episodes: int = 300
    gamma: float = 0.99          # RL discount
    gamma_e: float = 0.9         # eligibility-trace decay
    eta: float = 1e-4            # three-factor LR into J
    lam: float = 1e-4            # J decay
    lr_decoder: float = 3e-3     # actor+critic LR
    value_coef: float = 0.5
    entropy_coef: float = 1e-2
    n: int = 256
    alpha: float = 0.3
    rho: float = 1.0
    seed: int = 0
    device: str = "cpu"
    plastic: bool = True         # if False, frozen-reservoir RL baseline (C1-RL)


class ReservoirPolicyAgent:
    """Reservoir + actor-critic head with advantage-modulated three-factor on J."""

    def __init__(self, obs_dim: int, n_actions: int, cfg: RLCfg):
        dev = cfg.device
        rcfg = ReservoirCfg(n=cfg.n, d_in=obs_dim, alpha=cfg.alpha, rho=cfg.rho, seed=cfg.seed)
        self.R = Reservoir(rcfg).to(dev)
        for p in self.R.parameters():
            p.requires_grad_(False)          # J updated by the local rule, not autograd
        self.head = PolicyHead(cfg.n, n_actions).to(dev)
        self.cfg = cfg
        g = torch.Generator().manual_seed(cfg.seed + 4242)
        # fixed random per-neuron credit vector c (n,)
        self.c = (torch.randn(cfg.n, generator=g) / (cfg.n ** 0.5)).to(dev)
        self.opt = torch.optim.Adam(self.head.parameters(), lr=cfg.lr_decoder)

    def run_episode(self, env):
        cfg = self.cfg
        dev = cfg.device
        obs, _ = env.reset(seed=None)
        h = torch.zeros(1, cfg.n, device=dev)
        h_prev = torch.zeros(1, cfg.n, device=dev)
        e = torch.zeros(cfg.n, cfg.n, device=dev)     # eligibility (single env)
        logps, values, entropies, rewards = [], [], [], []
        prev_value = None
        prev_logp = None
        prev_ent = None
        ep_return = 0.0
        done = False
        with torch.no_grad():
            pass
        while not done:
            u = torch.tensor(np.asarray(obs, np.float32), device=dev).view(1, -1)
            h, pre = self.R.step(u, h)
            logits, value = self.head(h)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            logp = dist.log_prob(action)
            ent = dist.entropy()

            # eligibility update (local, no grad)
            with torch.no_grad():
                psi = (pre > 0).to(h.dtype).squeeze(0)          # (n,)
                e = cfg.gamma_e * e + torch.outer(psi, h_prev.squeeze(0))

            obs, reward, term, trunc, _ = env.step(int(action.item()))
            done = term or trunc
            ep_return += reward

            # online TD three-factor update using the PREVIOUS step's value
            if prev_value is not None:
                delta = (prev_reward + cfg.gamma * value.item() - prev_value.item())
                self._apply_three_factor(delta, prev_e)
                logps.append(prev_logp)
                values.append(prev_value)
                entropies.append(prev_ent)
                rewards.append(prev_reward)

            prev_value, prev_logp, prev_ent, prev_reward = value, logp, ent, reward
            prev_e = e.clone() if cfg.plastic else None
            h_prev = h

        # terminal step: bootstrap value 0
        if prev_value is not None:
            delta = (prev_reward + 0.0 - prev_value.item())
            self._apply_three_factor(delta, prev_e)
            logps.append(prev_logp); values.append(prev_value)
            entropies.append(prev_ent); rewards.append(prev_reward)

        self._update_head(logps, values, entropies, rewards)
        return ep_return

    def _apply_three_factor(self, delta: float, e):
        if not self.cfg.plastic or e is None:
            return
        with torch.no_grad():
            self.R.J.add_(self.cfg.eta * delta * (self.c[:, None] * e))
            self.R.J.mul_(1.0 - self.cfg.lam)

    def _update_head(self, logps, values, entropies, rewards):
        cfg = self.cfg
        returns, R = [], 0.0
        for r in reversed(rewards):
            R = r + cfg.gamma * R
            returns.insert(0, R)
        returns = torch.tensor(returns, device=cfg.device)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        values_t = torch.stack(values).squeeze(-1).squeeze(-1)
        logps_t = torch.stack(logps).squeeze(-1)
        ents_t = torch.stack(entropies).squeeze(-1)
        adv = returns - values_t.detach()
        policy_loss = -(logps_t * adv).mean()
        value_loss = F.mse_loss(values_t, returns)
        loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * ents_t.mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()


def train_reservoir_rl(cfg: RLCfg):
    """Train the custom reservoir agent; returns list of episodic returns."""
    from ..train.supervised import set_all_seeds

    set_all_seeds(cfg.seed)
    env = make_masked_cartpole(cfg.env_id, cfg.mask_velocity)
    obs_dim = int(np.prod(env.observation_space.shape))
    n_actions = env.action_space.n
    agent = ReservoirPolicyAgent(obs_dim, n_actions, cfg)
    returns = []
    for ep in range(cfg.episodes):
        ret = agent.run_episode(env)
        returns.append(ret)
        if (ep + 1) % 25 == 0:
            print(f"[rl] ep {ep + 1:4d}  return(avg25)={np.mean(returns[-25:]):.1f}", flush=True)
    env.close()
    return returns, agent
