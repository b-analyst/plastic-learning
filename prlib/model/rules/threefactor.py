"""C3 — Three-factor / e-prop-style rule (WP3, Section 4.3). The centerpiece.

Two **local** factors (an eligibility trace) gated by one **global** learning
signal that is delivered through a **fixed random feedback** matrix ``B`` — no
weight transport, no BPTT, so this is genuinely not backprop::

    ψ_i,t  = 1[pre_i,t > 0]                       # ReLU pseudo-derivative
    e_ij,t = γ e_ij,{t-1} + ψ_i,t h_j,{t-1}       # eligibility (local)
    L_i,t  = (Bᵀ (softmax(logits_t) − y_t))_i     # learning signal (global, random fb)
    ΔJ_ij  = η L_i,t e_ij,t,   J ← (1-λ)(J + ΔJ)

``W_out`` is trained normally by gradient on CE; only the *path back into J* uses
random feedback.  The learning signal lands at the readout step(s): once at the
final step for classification, once per recall step for the copy task.
"""

from __future__ import annotations

import torch

from ...data.base import onehot
from .base import (
    LearningRule,
    class_loss,
    is_sequence,
    register_rule,
    seq_loss,
    sparsity,
)


@register_rule("threefactor")
class ThreeFactorRule(LearningRule):
    def __init__(self, reservoir, decoder, cfg):
        super().__init__(reservoir, decoder, cfg)
        for p in self.reservoir.parameters():
            p.requires_grad_(False)
        self.pool = getattr(cfg, "pool", "last")
        # Fixed random feedback matrix B: (n_classes, n) — a buffer, never trained.
        dev = self.reservoir.J.device
        g = torch.Generator().manual_seed(int(self.reservoir.cfg.seed) + 777)
        Bmat = torch.randn(self.n_classes, self.reservoir.n, generator=g)
        Bmat = Bmat / (self.reservoir.n ** 0.5)
        self.B = Bmat.to(dev)

    def train_step(self, batch, decoder_opt) -> dict:
        self._step += 1
        R, cfg = self.reservoir, self.cfg
        x = batch.x
        B, T, _ = x.shape
        n = R.n
        gamma = float(cfg.gamma)
        seq = is_sequence(batch)
        readout_steps = batch.readout_steps if seq else [T - 1]
        readout_set = set(readout_steps)

        h = x.new_zeros(B, n)
        h_prev = x.new_zeros(B, n)
        e = x.new_zeros(n, n)                       # eligibility (batch-averaged)
        states: list = []
        elig_snaps: list = []
        with torch.no_grad():
            for t in range(T):
                h, pre = R.step(x[:, t], h)
                psi = (pre > 0).to(x.dtype)         # (B, n) ReLU derivative
                e = gamma * e + (psi.t() @ h_prev) / B   # (n, n)
                h_prev = h
                if t in readout_set:
                    states.append(h.clone())
                    elig_snaps.append(e.clone())

        # ---- decoder trained by gradient (standard, detached states) --------
        if seq:
            logits, loss, acc = seq_loss(self.decoder, states, batch.y)   # (B,L,C)
        else:
            logits, loss, acc = class_loss(self.decoder, states[-1], batch.y)
        decoder_opt.zero_grad()
        loss.backward()
        decoder_opt.step()

        # ---- THIRD FACTOR: random-feedback update into J (no autograd) ------
        eta, lam = float(cfg.eta), float(cfg.lam)
        with torch.no_grad():
            if seq:
                probs = torch.softmax(logits.detach(), dim=-1)            # (B,L,C)
                for k in range(len(readout_steps)):
                    err = probs[:, k] - onehot(batch.y[:, k], self.n_classes)  # (B,C)
                    Lsig = (err @ self.B).mean(dim=0)                     # (n,)
                    R.J.add_(eta * (Lsig[:, None] * elig_snaps[k]))
                    R.J.mul_(1.0 - lam)
            else:
                probs = torch.softmax(logits.detach(), dim=-1)           # (B,C)
                err = probs - onehot(batch.y, self.n_classes)            # (B,C)
                Lsig = (err @ self.B).mean(dim=0)                        # (n,)
                R.J.add_(eta * (Lsig[:, None] * elig_snaps[-1]))
                R.J.mul_(1.0 - lam)
        return {"loss": loss.item(), "acc": acc, "sparsity": sparsity(states[-1])}
