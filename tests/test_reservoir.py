"""WP2 acceptance: reservoir dynamics."""

import torch

from prlib.config import ReservoirCfg
from prlib.model import Reservoir


def test_output_shapes():
    cfg = ReservoirCfg(n=32, d_in=6, alpha=0.3, rho=1.0, seed=0)
    R = Reservoir(cfg)
    B, T = 8, 10
    x = torch.randn(B, T, 6)
    out = R.rollout(x, collect=True)
    assert out["h_last"].shape == (B, 32)
    assert out["h_mean"].shape == (B, 32)
    assert out["h_seq"].shape == (B, T, 32)
    assert out["pre_seq"].shape == (B, T, 32)
    h, pre = R.step(x[:, 0], torch.zeros(B, 32))
    assert h.shape == (B, 32) and pre.shape == (B, 32)


def test_relu_nonnegative():
    cfg = ReservoirCfg(n=32, d_in=6, alpha=1.0, rho=1.0, seed=1)
    R = Reservoir(cfg)
    x = torch.randn(8, 10, 6)
    out = R.rollout(x, collect=True)
    assert (out["h_seq"] >= 0).all()


def test_alpha1_zeroJ_identity():
    """With alpha=1 and J=0, h_t == ReLU(W_in u_t + b)."""
    cfg = ReservoirCfg(n=16, d_in=5, alpha=1.0, rho=1.0, seed=2)
    R = Reservoir(cfg)
    with torch.no_grad():
        R.J.zero_()
    u = torch.randn(4, 5)
    h, pre = R.step(u, torch.zeros(4, 16))
    expected = torch.relu(u @ R.W_in.t() + R.b)
    assert torch.allclose(h, expected, atol=1e-6)


def test_spectral_radius_init_within_5pct():
    for n in (64, 256):
        cfg = ReservoirCfg(n=n, d_in=8, alpha=0.3, rho=0.9, seed=0)
        R = Reservoir(cfg)
        sr = Reservoir.spectral_radius(R.J)
        assert abs(sr - 0.9) / 0.9 < 0.05, (n, sr)


def test_renorm_spectral_fast_stabilizes():
    cfg = ReservoirCfg(n=64, d_in=8, alpha=0.3, rho=1.0, seed=0)
    R = Reservoir(cfg)
    with torch.no_grad():
        R.J.mul_(5.0)  # blow up the spectral radius
    v = R.new_power_vec()
    for _ in range(10):
        v = R.renorm_spectral_fast_(1.0, v, iters=8)
    # The fast estimator is an approximate (single-vector) power iteration; it
    # need only *bound* the radius near the target, not hit it exactly.
    sr = Reservoir.spectral_radius(R.J)
    assert 0.8 < sr < 1.25, sr
