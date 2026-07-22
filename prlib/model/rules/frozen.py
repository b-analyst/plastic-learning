"""C1 — Frozen reservoir (ESN baseline) (WP3, Section 4.1).

``J`` is random and fixed; no signal ever reaches it.  Only ``W_out`` is
trained.  Two readout sub-modes:

* ``grad``  — gradient descent on cross-entropy (parity with C2/C3/C4).
* ``ridge`` — closed-form ridge regression on collected reservoir states,
  ``W_out = (HᵀH + βI)⁻¹ Hᵀ Y``, accumulated incrementally and solved in
  ``on_epoch_end``.

This is the "does the substrate even need to learn?" baseline.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ...data.base import onehot
from .base import (
    LearningRule,
    accuracy,
    class_loss,
    is_sequence,
    register_rule,
    seq_loss,
    sparsity,
)


def _collect_readout_states(reservoir, batch, pool: str):
    """No-grad reservoir states at the readout position(s).

    classification -> single (B, n) state; sequence -> list[(B, n)] at
    batch.readout_steps.
    """
    with torch.no_grad():
        need_seq = is_sequence(batch)
        out = reservoir.rollout(batch.x, collect=need_seq)
        if need_seq:
            h_seq = out["h_seq"]                     # (B, T, n)
            states = [h_seq[:, t] for t in batch.readout_steps]
            last = states[-1]
            return states, last
        state = out["h_mean"] if pool == "mean" else out["h_last"]
        return state, state


@register_rule("frozen")
class FrozenRule(LearningRule):
    def __init__(self, reservoir, decoder, cfg):
        super().__init__(reservoir, decoder, cfg)
        # J (and the rest of the reservoir) never learns.
        for p in self.reservoir.parameters():
            p.requires_grad_(False)
        self.ridge = cfg.readout_mode == "ridge"
        self.pool = getattr(cfg, "pool", "last")
        self._reset_ridge()

    def _reset_ridge(self):
        n = self.reservoir.n
        # Augmented normal equations (extra row/col for the bias term).
        self._A = torch.zeros(n + 1, n + 1)
        self._Bm = torch.zeros(n + 1, self.n_classes)
        self._A_dev = False

    def train_step(self, batch, decoder_opt) -> dict:
        self._step += 1
        states, last = _collect_readout_states(self.reservoir, batch, self.pool)

        if self.ridge:
            return self._ridge_accumulate(states, last, batch)

        # grad mode: standard CE on the (detached) frozen states.
        if is_sequence(batch):
            logits, loss, acc = seq_loss(self.decoder, states, batch.y)
        else:
            logits, loss, acc = class_loss(self.decoder, states, batch.y)
        decoder_opt.zero_grad()
        loss.backward()
        decoder_opt.step()
        return {"loss": loss.item(), "acc": acc, "sparsity": sparsity(last)}

    # --------------------------------------------------------------- ridge path
    def _ridge_accumulate(self, states, last, batch):
        with torch.no_grad():
            if is_sequence(batch):
                S = torch.cat(states, dim=0)                      # (B*L, n)
                Y = onehot(batch.y.reshape(-1), self.n_classes)   # (B*L, C)
            else:
                S = last
                Y = onehot(batch.y, self.n_classes)               # (B, C)
            S = S.detach().cpu().float()
            Y = Y.detach().cpu().float()
            ones = torch.ones(S.shape[0], 1)
            Sa = torch.cat([S, ones], dim=1)                      # (M, n+1)
            self._A += Sa.t() @ Sa
            self._Bm += Sa.t() @ Y
            # logging accuracy with the current (not-yet-solved) decoder
            logits = self.decoder(last)
            if is_sequence(batch):
                acc = (logits.argmax(-1) == batch.y[:, -1]).float().mean().item()
            else:
                acc = accuracy(logits, batch.y)
        return {"loss": float("nan"), "acc": acc, "sparsity": sparsity(last)}

    def on_epoch_end(self) -> None:
        if not self.ridge:
            return
        n = self.reservoir.n
        beta = float(self.cfg.ridge_beta)
        reg = beta * torch.eye(n + 1)
        reg[n, n] = 0.0                     # do not regularize the bias term
        W_aug = torch.linalg.solve(self._A + reg, self._Bm)      # (n+1, C)
        dev = self.decoder.linear.weight.device
        with torch.no_grad():
            self.decoder.linear.weight.copy_(W_aug[:n].t().to(dev))
            self.decoder.linear.bias.copy_(W_aug[n].to(dev))
        self._reset_ridge()
