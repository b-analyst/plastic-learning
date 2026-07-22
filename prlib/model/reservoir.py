"""Recurrent reservoir — Section 3.2 dynamics (WP2).

Leaky-integrator rate RNN with ReLU activations, identical across all four
learning-rule conditions::

    pre_t = J h_{t-1} + W_in u_t + b
    h_t   = (1 - alpha) h_{t-1} + alpha * ReLU(pre_t),   h_0 = 0

``J``, ``W_in`` and ``b`` are registered as ``nn.Parameter``; *whether* they
receive gradients is decided by the learning rule (WP3), not here.  The reservoir
is rule-agnostic.

Index convention: ``J[i, j]`` is the weight from presynaptic neuron ``j`` to
postsynaptic neuron ``i`` (so ``pre_i = sum_j J_ij h_j``).  This matches the
eligibility/Hebbian outer-product bookkeeping in the rules.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..config import ReservoirCfg


class Reservoir(nn.Module):
    def __init__(self, cfg: ReservoirCfg):
        super().__init__()
        self.cfg = cfg
        self.n = cfg.n
        self.d_in = cfg.d_in
        self.alpha = float(cfg.alpha)

        g = torch.Generator().manual_seed(int(cfg.seed))
        # Recurrent matrix: Gaussian rescaled to the requested spectral radius.
        J = torch.randn(cfg.n, cfg.n, generator=g) / (cfg.n ** 0.5)
        sr = self.spectral_radius(J)
        if sr > 0:
            J = J * (float(cfg.rho) / sr)
        # Input matrix: modest scaling so injected current is O(1).
        W_in = torch.randn(cfg.n, cfg.d_in, generator=g) / (cfg.d_in ** 0.5)
        b = torch.zeros(cfg.n)

        self.J = nn.Parameter(J)
        self.W_in = nn.Parameter(W_in)
        self.b = nn.Parameter(b)

    # ----------------------------------------------------------------- dynamics
    def step(self, u_t: Tensor, h_prev: Tensor) -> tuple[Tensor, Tensor]:
        """One timestep.

        u_t: (B, d_in), h_prev: (B, n) -> (h_t: (B, n), pre_t: (B, n)).
        """
        pre = h_prev @ self.J.t() + u_t @ self.W_in.t() + self.b
        h = (1.0 - self.alpha) * h_prev + self.alpha * torch.relu(pre)
        return h, pre

    def rollout(self, x: Tensor, collect: bool = False) -> dict:
        """Roll the reservoir over a full sequence.

        x: (B, T, d_in). Returns dict with 'h_last' (B,n), 'h_mean' (B,n),
        and (if collect) 'h_seq'/'pre_seq' of shape (B, T, n). h_0 = zeros.
        """
        B, T, _ = x.shape
        h = x.new_zeros(B, self.n)
        h_sum = x.new_zeros(B, self.n)
        h_seq = [] if collect else None
        pre_seq = [] if collect else None
        for t in range(T):
            h, pre = self.step(x[:, t], h)
            h_sum = h_sum + h
            if collect:
                h_seq.append(h)
                pre_seq.append(pre)
        out = {"h_last": h, "h_mean": h_sum / T, "h_seq": None, "pre_seq": None}
        if collect:
            out["h_seq"] = torch.stack(h_seq, dim=1)
            out["pre_seq"] = torch.stack(pre_seq, dim=1)
        return out

    # ------------------------------------------------------------ spectral util
    @staticmethod
    def spectral_radius(J: Tensor) -> float:
        """Max |eigenvalue| of J via a dense eig.

        Accurate, and safe on the well-conditioned matrices we build at init
        (used for the ``rho`` scaling).  For repeated calls on *pathological*
        matrices produced mid-training (Hebbian potentiation can drive weights to
        extreme values, on which LAPACK/MKL balancing can fail hard), prefer the
        robust :meth:`spectral_radius_power` estimator instead.
        """
        eig = torch.linalg.eigvals(J.detach().to(torch.float32).cpu())
        return float(eig.abs().max().item())

    @staticmethod
    def spectral_radius_power(J: Tensor, iters: int = 100, tol: float = 1e-5) -> float:
        """Dominant-|eigenvalue| estimate by power iteration — O(iters·n²), no
        eigendecomposition, and robust to extreme weight magnitudes."""
        Jc = J.detach()
        n = Jc.shape[0]
        v = torch.randn(n, 1, device=Jc.device, dtype=Jc.dtype)
        nv = v.norm()
        if nv == 0:
            return 0.0
        v = v / nv
        last = 0.0
        nrm = 0.0
        for _ in range(iters):
            w = Jc @ v
            nrm = float(w.norm().item())
            if nrm == 0 or not torch.isfinite(w).all():
                return nrm
            v = w / nrm
            if abs(nrm - last) < tol * max(nrm, 1e-8):
                break
            last = nrm
        return nrm

    @torch.no_grad()
    def renorm_spectral_(self, target: float) -> None:
        """Rescale J in-place so its (power-iteration) spectral radius == target.

        Uses the robust estimator because this is called during plastic training
        on matrices that may be far from their initial well-conditioned state.
        """
        sr = self.spectral_radius_power(self.J)
        if sr > 0 and torch.isfinite(torch.tensor(sr)):
            self.J.mul_(target / sr)

    def new_power_vec(self) -> Tensor:
        """A unit vector for warm-starting per-step spectral tracking."""
        v = torch.randn(self.n, 1, device=self.J.device, dtype=self.J.dtype)
        return v / (v.norm() + 1e-12)

    @torch.no_grad()
    def renorm_spectral_fast_(self, target: float, v: Tensor, iters: int = 5) -> Tensor:
        """Cheap per-step spectral homeostasis.

        Warm-started power iteration (``v`` carried across steps, so a couple of
        iterations track the slowly-moving dominant eigenpair) rescales J in-place
        toward spectral radius ``target``.  This is the stabilizer the plan calls
        for — the per-synapse Oja term alone does not bound a purely-potentiating
        Hebbian rule on non-negative ReLU activity.  Returns the updated ``v``.
        """
        for _ in range(iters):
            w = self.J @ v
            nv = float(w.norm().item())
            if nv == 0 or not torch.isfinite(w).all():
                return v
            v = w / nv
        sr = float((self.J @ v).norm().item())
        if sr > 0 and sr == sr and sr != float("inf"):
            self.J.mul_(target / sr)
        return v
