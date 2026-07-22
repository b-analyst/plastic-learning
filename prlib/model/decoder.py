"""Readout / policy heads (WP4).

``ReadoutHead`` is the always-trained reservoir-computing readout: a single
linear map from reservoir state to class logits.  ``PolicyHead`` (Phase 2)
adds a value head for actor-critic RL.
"""

from __future__ import annotations

from torch import Tensor, nn


class ReadoutHead(nn.Module):
    def __init__(self, n: int, n_out: int):
        super().__init__()
        self.linear = nn.Linear(n, n_out)

    def forward(self, h_readout: Tensor) -> Tensor:
        """(B, n) -> (B, n_out) logits."""
        return self.linear(h_readout)

    # Convenience for the closed-form ridge readout (C1/ridge): set weights
    # directly from a solved (n_out, n) matrix and (n_out,) bias.
    @property
    def W_out(self) -> Tensor:
        return self.linear.weight

    @property
    def b_out(self) -> Tensor:
        return self.linear.bias


class PolicyHead(nn.Module):
    """Actor + critic on top of a shared reservoir state (Phase 2, WP6)."""

    def __init__(self, n: int, n_actions: int):
        super().__init__()
        self.actor = nn.Linear(n, n_actions)
        self.critic = nn.Linear(n, 1)

    def forward(self, h: Tensor):
        return self.actor(h), self.critic(h)
