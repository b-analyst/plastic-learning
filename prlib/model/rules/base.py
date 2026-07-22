"""LearningRule ABC, registry, and shared readout helpers (WP3).

All four conditions share Section 3.2 reservoir dynamics and the same decoder
optimizer/LR for ``W_out``.  They differ *only* in how (and whether) a signal
reaches the recurrent matrix ``J``.  Each rule implements ``train_step`` on one
batch; ``on_epoch_end`` is an optional hook (used by the closed-form ridge
readout).

Two task conventions are handled uniformly:

* **classification** (``batch.readout_steps is None``): one readout at the
  pooled state (last or mean), target ``y`` shape ``(B,)``.
* **sequence** (``batch.readout_steps`` set): one readout per listed timestep,
  target ``y`` shape ``(B, L)``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F
from torch import Tensor

from ...config import RuleCfg
from ..decoder import ReadoutHead
from ..reservoir import Reservoir


class LearningRule(ABC):
    def __init__(self, reservoir: Reservoir, decoder: ReadoutHead, cfg: RuleCfg):
        self.reservoir = reservoir
        self.decoder = decoder
        self.cfg = cfg
        self.n_classes = decoder.linear.out_features
        self._step = 0

    @abstractmethod
    def train_step(self, batch, decoder_opt) -> dict:
        """One optimization step on ONE batch. Returns a metrics dict with at
        least {'loss', 'acc'}; updates J and/or W_out per Section 4."""

    def on_epoch_end(self) -> None:
        """Optional end-of-epoch hook (ridge readout solves here)."""
        return None


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def is_sequence(batch) -> bool:
    return batch.readout_steps is not None


def accuracy(logits: Tensor, y: Tensor) -> float:
    return (logits.argmax(dim=-1) == y).float().mean().item()


def sparsity(h: Tensor) -> float:
    """Mean fraction of *active* (non-zero) units — the BDH sparse-positive
    diagnostic. Lower means sparser."""
    return (h > 0).float().mean().item()


def class_loss(decoder: ReadoutHead, state: Tensor, y: Tensor):
    logits = decoder(state)
    loss = F.cross_entropy(logits, y)
    return logits, loss, accuracy(logits, y)


def seq_loss(decoder: ReadoutHead, states: list[Tensor], y: Tensor):
    """states: list length L of (B, n); y: (B, L). Returns per-step-stacked
    logits (B, L, C), mean CE loss, per-symbol accuracy."""
    logits = torch.stack([decoder(s) for s in states], dim=1)   # (B, L, C)
    C = logits.shape[-1]
    loss = F.cross_entropy(logits.reshape(-1, C), y.reshape(-1))
    acc = (logits.argmax(dim=-1) == y).float().mean().item()
    return logits, loss, acc


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
_RULE_REGISTRY: dict[str, type] = {}


def register_rule(name: str):
    def deco(cls):
        _RULE_REGISTRY[name] = cls
        return cls
    return deco


def build_rule(name: str, reservoir, decoder, cfg: RuleCfg) -> LearningRule:
    if name not in _RULE_REGISTRY:
        raise KeyError(f"unknown rule '{name}'. registered: {sorted(_RULE_REGISTRY)}")
    return _RULE_REGISTRY[name](reservoir, decoder, cfg)
