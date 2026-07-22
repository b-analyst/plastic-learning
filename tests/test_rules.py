"""WP3 acceptance: the four learning rules."""

import math

import torch

from prlib.data import get_task
from prlib.model import ReadoutHead, Reservoir, build_rule
from conftest import tiny_randcls_cfg


def _build(rule_name, cfg):
    reservoir = Reservoir(cfg.reservoir)
    decoder = ReadoutHead(cfg.reservoir.n, cfg.n_classes)
    rule = build_rule(rule_name, reservoir, decoder, cfg.rule)
    opt = torch.optim.Adam(decoder.parameters(), lr=cfg.train.lr_decoder)
    return reservoir, decoder, rule, opt


def _two_batches(cfg):
    it = iter(get_task("rand_cls", "train", cfg))
    return [next(it), next(it)]


def test_all_rules_run_and_finite():
    for name in ["frozen", "hebbian", "threefactor", "bptt"]:
        cfg = tiny_randcls_cfg(rule=name)
        reservoir, decoder, rule, opt = _build(name, cfg)
        for batch in _two_batches(cfg):
            m = rule.train_step(batch, opt)
            assert math.isfinite(m["acc"])
            assert "sparsity" in m
            if not math.isnan(m["loss"]):
                assert math.isfinite(m["loss"])


def test_local_rules_leave_J_grad_none():
    for name in ["frozen", "hebbian", "threefactor"]:
        cfg = tiny_randcls_cfg(rule=name)
        reservoir, decoder, rule, opt = _build(name, cfg)
        rule.train_step(_two_batches(cfg)[0], opt)
        assert reservoir.J.grad is None, f"{name} should not autograd J"
        assert reservoir.J.requires_grad is False


def test_bptt_populates_J_grad():
    cfg = tiny_randcls_cfg(rule="bptt")
    reservoir, decoder, rule, opt = _build("bptt", cfg)
    rule.train_step(_two_batches(cfg)[0], opt)
    assert reservoir.J.requires_grad is True
    assert reservoir.J.grad is not None


def test_threefactor_feedback_matrix_is_fixed():
    cfg = tiny_randcls_cfg(rule="threefactor")
    reservoir, decoder, rule, opt = _build("threefactor", cfg)
    assert rule.B.requires_grad is False
    assert rule.B.shape == (cfg.n_classes, cfg.reservoir.n)
    B_before = rule.B.clone()
    rule.train_step(_two_batches(cfg)[0], opt)
    assert torch.equal(rule.B, B_before)  # feedback never updates


def test_plastic_rules_change_J():
    for name in ["hebbian", "threefactor"]:
        cfg = tiny_randcls_cfg(rule=name)
        reservoir, decoder, rule, opt = _build(name, cfg)
        J0 = reservoir.J.clone()
        rule.train_step(_two_batches(cfg)[0], opt)
        assert not torch.equal(reservoir.J, J0), f"{name} should update J"


def test_frozen_leaves_J_unchanged():
    cfg = tiny_randcls_cfg(rule="frozen")
    reservoir, decoder, rule, opt = _build("frozen", cfg)
    J0 = reservoir.J.clone()
    rule.train_step(_two_batches(cfg)[0], opt)
    assert torch.equal(reservoir.J, J0)
