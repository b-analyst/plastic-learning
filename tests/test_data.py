"""WP1 acceptance: data-pipeline contract."""

import torch

from prlib.data import get_task, get_task_meta
from prlib.data.smnist import _pixel_permutation
from conftest import tiny_copy_cfg, tiny_randcls_cfg


def test_randcls_shapes():
    cfg = tiny_randcls_cfg()
    meta = get_task_meta("rand_cls", cfg)
    batch = next(iter(get_task("rand_cls", "train", cfg)))
    assert batch.x.shape == (cfg.train.batch_size, meta.seq_len, meta.d_in)
    assert batch.x.dtype == torch.float32
    assert batch.y.shape == (cfg.train.batch_size,)
    assert batch.y.dtype == torch.int64
    assert batch.readout_steps is None  # classification


def test_copy_shapes_and_meta():
    cfg = tiny_copy_cfg()
    meta = get_task_meta("copy", cfg)
    L = cfg.train.copy_len
    delay = cfg.train.copy_delay
    vocab = cfg.train.copy_vocab
    assert meta.kind == "sequence"
    assert meta.d_in == vocab + 2
    assert meta.n_classes == vocab
    assert meta.seq_len == 2 * L + delay + 1
    assert len(meta.readout_steps) == L
    # every readout step is a valid index into T
    assert max(meta.readout_steps) < meta.seq_len

    batch = next(iter(get_task("copy", "train", cfg)))
    assert batch.x.shape == (cfg.train.batch_size, meta.seq_len, meta.d_in)
    assert batch.y.shape == (cfg.train.batch_size, L)
    assert batch.readout_steps == meta.readout_steps


def test_copy_deterministic_given_seed():
    cfg = tiny_copy_cfg(seed=7)
    b1 = next(iter(get_task("copy", "train", cfg)))
    b2 = next(iter(get_task("copy", "train", cfg)))
    assert torch.equal(b1.x, b2.x)
    assert torch.equal(b1.y, b2.y)


def test_copy_train_test_disjoint_streams():
    cfg = tiny_copy_cfg(seed=1)
    train_b = next(iter(get_task("copy", "train", cfg)))
    test_b = next(iter(get_task("copy", "test", cfg)))
    # different seed streams -> not identical content
    assert not torch.equal(train_b.y, test_b.y)


def test_pixel_permutation_is_fixed_and_valid():
    p1 = _pixel_permutation(3)
    p2 = _pixel_permutation(3)
    assert torch.equal(p1, p2)                       # same across calls (train/test)
    assert p1.numel() == 784
    assert torch.equal(torch.sort(p1).values, torch.arange(784))  # a real permutation
    assert not torch.equal(_pixel_permutation(3), _pixel_permutation(4))


def test_mnist_optional():
    """MNIST has 60000 train examples — gated on network availability."""
    import pytest

    from prlib.data.smnist import _load_mnist

    cfg = tiny_randcls_cfg()
    try:
        imgs, labels = _load_mnist("train", cfg)
    except Exception as e:  # offline / download blocked
        pytest.skip(f"MNIST download unavailable: {e}")
    assert imgs.shape[0] == 60000
    assert imgs.min() >= 0.0 and imgs.max() <= 1.0
