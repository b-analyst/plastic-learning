"""C2 — Hebbian-plastic reservoir (WP3, Section 4.2).

Online, per-timestep, **no task signal** reaches ``J``.  An Oja-normalized
Hebbian rule keeps the weights bounded::

    ΔJ_ij = η ( h_i h_j − h_i² J_ij ),   J ← (1-λ)(J + ΔJ)

(``h_j`` is the *presynaptic* state from the previous step.)  ``W_out`` is
trained by gradient on the task, so only the readout sees the labels — the
substrate self-organizes from local co-activity statistics alone.
"""

from __future__ import annotations

import torch

from .base import (
    LearningRule,
    class_loss,
    is_sequence,
    register_rule,
    seq_loss,
    sparsity,
)


@register_rule("hebbian")
class HebbianRule(LearningRule):
    def __init__(self, reservoir, decoder, cfg):
        super().__init__(reservoir, decoder, cfg)
        for p in self.reservoir.parameters():
            p.requires_grad_(False)
        self.pool = getattr(cfg, "pool", "last")
        self.homeostasis = getattr(cfg, "homeostasis", True)
        self.homeo_iters = int(getattr(cfg, "homeostasis_iters", 5))
        self._sr_v = None      # warm-start vector for spectral tracking

    def train_step(self, batch, decoder_opt) -> dict:
        self._step += 1
        R, cfg = self.reservoir, self.cfg
        x = batch.x
        B, T, _ = x.shape
        n = R.n
        eta, lam = float(cfg.eta), float(cfg.lam)
        rho = float(R.cfg.rho)
        readout_set = set(batch.readout_steps) if is_sequence(batch) else set()
        if self._sr_v is None:
            self._sr_v = R.new_power_vec()

        h = x.new_zeros(B, n)
        h_prev = x.new_zeros(B, n)
        h_sum = x.new_zeros(B, n)
        states: list = []
        with torch.no_grad():
            for t in range(T):
                h, _pre = R.step(x[:, t], h)
                # Oja + decay, batch-averaged outer products (Section 4.2).
                hebb = (h.t() @ h_prev) / B                 # (n,n) co-activity
                oja = (h.pow(2).mean(dim=0))[:, None] * R.J  # h_i^2 * J_ij
                R.J.add_(eta * (hebb - oja))
                R.J.mul_(1.0 - lam)
                # Per-step spectral-radius homeostasis keeps the substrate at the
                # edge of chaos and bounds the purely-potentiating Hebbian growth.
                if self.homeostasis:
                    self._sr_v = R.renorm_spectral_fast_(rho, self._sr_v, self.homeo_iters)
                h_sum = h_sum + h
                h_prev = h
                if t in readout_set:
                    states.append(h.clone())
            if cfg.renorm_every and (self._step % cfg.renorm_every == 0):
                R.renorm_spectral_(rho)
            last = h
            pooled = (h_sum / T) if self.pool == "mean" else h

        # Only W_out learns from the task.
        if is_sequence(batch):
            logits, loss, acc = seq_loss(self.decoder, states, batch.y)
        else:
            logits, loss, acc = class_loss(self.decoder, pooled, batch.y)
        decoder_opt.zero_grad()
        loss.backward()
        decoder_opt.step()
        return {"loss": loss.item(), "acc": acc, "sparsity": sparsity(last)}
