"""WP5 acceptance: end-to-end smoke. Each rule trains and beats chance on a
tiny, download-free task; the copy (sequence) path runs too."""

import tempfile

import pytest

from prlib.config import ExpCfg
from prlib.train import train_one
from conftest import tiny_copy_cfg, tiny_randcls_cfg


@pytest.mark.parametrize("rule", ["frozen", "hebbian", "threefactor", "bptt"])
def test_train_one_beats_chance_classification(rule):
    cfg = tiny_randcls_cfg(rule=rule, n=64, epochs=3)
    cfg.train.rand_batches = 12
    with tempfile.TemporaryDirectory() as d:
        res = train_one(cfg, results_dir=d, verbose=False)
    # 4-class task; chance = 0.25. Require clearly above chance.
    assert res.test_acc > 0.30, f"{rule} test_acc={res.test_acc}"


@pytest.mark.parametrize("rule", ["frozen", "hebbian", "threefactor", "bptt"])
def test_train_one_sequence_runs(rule):
    cfg = tiny_copy_cfg(rule=rule, n=48, epochs=2)
    with tempfile.TemporaryDirectory() as d:
        res = train_one(cfg, results_dir=d, verbose=False)
    assert res.test_acc == res.test_acc  # finite (not NaN)
    assert 0.0 <= res.test_acc <= 1.0


def test_config_yaml_roundtrip():
    cfg = ExpCfg.from_yaml("configs/C3_threefactor.yaml")
    assert cfg.rule.name == "threefactor"
    assert cfg.reservoir.n == 1024
    assert cfg.rule.gamma == 0.9
    # dict round-trip preserves values
    cfg2 = ExpCfg.from_dict(cfg.to_dict())
    assert cfg2.rule.name == cfg.rule.name
    assert cfg2.train.task == cfg.train.task
