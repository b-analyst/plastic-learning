"""Shared test fixtures/utilities. Forces CPU + tiny configs so the suite runs
fast and needs no GPU or network (except the explicitly-gated MNIST test)."""

import pytest

from prlib.train import make_cfg, resolve_task_dims


def tiny_randcls_cfg(rule="frozen", n=32, epochs=1, seed=0):
    cfg = make_cfg(rule, "rand_cls", seed=seed, n=n, epochs=epochs, device="cpu")
    cfg.train.batch_size = 16
    cfg.train.rand_batches = 4
    cfg.train.rand_T = 12
    cfg.train.rand_d_in = 6
    cfg.train.rand_classes = 4
    return resolve_task_dims(cfg)


def tiny_copy_cfg(rule="frozen", n=32, epochs=1, seed=0):
    cfg = make_cfg(rule, "copy", seed=seed, n=n, epochs=epochs, device="cpu")
    cfg.train.batch_size = 16
    cfg.train.copy_len = 3
    cfg.train.copy_delay = 5
    cfg.train.copy_vocab = 5
    cfg.train.copy_train_batches = 6
    cfg.train.copy_test_batches = 3
    return resolve_task_dims(cfg)


@pytest.fixture
def randcls_cfg():
    return tiny_randcls_cfg()


@pytest.fixture
def copy_cfg():
    return tiny_copy_cfg()
