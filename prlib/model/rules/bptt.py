"""C4 — Backpropagation-through-time (WP3, Section 4.4). The upper bound.

Every parameter (``J``, ``W_in``, ``b``, ``W_out``) is trained by autograd on the
task CE.  This is the reference ceiling — not biologically motivated, included to
quantify the gap the local rules must close.

Truncated BPTT for classification: the first ``T - tbptt_k`` steps run under
``no_grad`` and the last ``tbptt_k`` steps carry the autograd graph, giving a
clean credit horizon of ``tbptt_k`` steps and bounding activation memory. When
``T <= tbptt_k`` this is full BPTT. Sequence (copy) tasks run full-graph (T is
small there).

The reservoir gets its own optimizer (``lr_reservoir``); ``W_out`` keeps using
the shared ``decoder_opt`` at ``lr_decoder``, so the readout LR matches C1/C2/C3
exactly — only the ``J`` pathway differs across conditions.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import (
    LearningRule,
    accuracy,
    is_sequence,
    register_rule,
    sparsity,
)


@register_rule("bptt")
class BPTTRule(LearningRule):
    def __init__(self, reservoir, decoder, cfg):
        super().__init__(reservoir, decoder, cfg)
        for p in self.reservoir.parameters():
            p.requires_grad_(True)
        self.pool = getattr(cfg, "pool", "last")
        self.res_opt = torch.optim.Adam(
            self.reservoir.parameters(), lr=float(cfg.lr_reservoir)
        )

    def _rollout_class(self, x):
        """Return the pooled readout state with a bounded autograd horizon."""
        R = self.reservoir
        B, T, _ = x.shape
        k = int(self.cfg.tbptt_k) if self.cfg.tbptt_k > 0 else T
        split = max(0, T - k)
        h = x.new_zeros(B, R.n)
        h_sum = x.new_zeros(B, R.n)
        # Warm-up steps without gradient (older than the credit horizon).
        with torch.no_grad():
            for t in range(split):
                h, _ = R.step(x[:, t], h)
                h_sum = h_sum + h
        h = h.detach()
        # Graph-carrying window.
        for t in range(split, T):
            h, _ = R.step(x[:, t], h)
            h_sum = h_sum + h
        pooled = (h_sum / T) if self.pool == "mean" else h
        return pooled, h

    def _rollout_seq(self, x, readout_steps):
        R = self.reservoir
        B, T, _ = x.shape
        readout_set = set(readout_steps)
        h = x.new_zeros(B, R.n)
        states = []
        for t in range(T):
            h, _ = R.step(x[:, t], h)
            if t in readout_set:
                states.append(h)
        return states, h

    def train_step(self, batch, decoder_opt) -> dict:
        self._step += 1
        x = batch.x
        if is_sequence(batch):
            states, last = self._rollout_seq(x, batch.readout_steps)
            logits = torch.stack([self.decoder(s) for s in states], dim=1)  # (B,L,C)
            C = logits.shape[-1]
            loss = F.cross_entropy(logits.reshape(-1, C), batch.y.reshape(-1))
            acc = (logits.argmax(-1) == batch.y).float().mean().item()
        else:
            pooled, last = self._rollout_class(x)
            logits = self.decoder(pooled)
            loss = F.cross_entropy(logits, batch.y)
            acc = accuracy(logits, batch.y)

        decoder_opt.zero_grad()
        self.res_opt.zero_grad()
        loss.backward()
        decoder_opt.step()
        self.res_opt.step()
        return {"loss": loss.item(), "acc": acc, "sparsity": sparsity(last.detach())}
