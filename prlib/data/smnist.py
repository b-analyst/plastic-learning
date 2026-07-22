"""Sequential-MNIST loaders + a synthetic classification task (WP1).

Three sMNIST variants share one image tensor and differ only in how each 28x28
image is unrolled into a ``(T, d_in)`` sequence:

    smnist_row    -> (28, 28)     rows in order
    smnist_pixel  -> (784, 1)     pixels in raster order
    psmnist       -> (784, 1)     pixels under a fixed permutation (seeded)

We use ``torchvision.datasets.MNIST`` for the raw images (reliable in Colab and
already a pinned dependency).  The whole dataset is small enough to hold in
memory as a single tensor, which makes sequence reshaping trivial and fast.

``rand_cls`` is a dependency-free synthetic temporal-classification task used by
the unit/smoke tests so CI never needs network access.
"""

from __future__ import annotations

import os

import torch
from torch.utils.data import DataLoader, Dataset

from .base import SequenceBatch, TaskMeta, register_task


# --------------------------------------------------------------------------- #
# MNIST image cache
# --------------------------------------------------------------------------- #
_MNIST_CACHE: dict[tuple[str, str], torch.Tensor] = {}


def _data_root(cfg) -> str:
    return str(getattr(cfg.train, "data_root", "./data"))


def _load_mnist(split: str, cfg):
    """Return (images (N,28,28) float32 in [0,1], labels (N,) int64)."""
    from torchvision import datasets  # local import so `import prlib` stays light

    root = _data_root(cfg)
    train = split == "train"
    key = (root, split)
    if key not in _MNIST_CACHE:
        ds = datasets.MNIST(root=root, train=train, download=True)
        imgs = ds.data.to(torch.float32) / 255.0        # (N, 28, 28)
        labels = ds.targets.to(torch.int64)             # (N,)
        _MNIST_CACHE[key] = (imgs, labels)
    return _MNIST_CACHE[key]


_PERM_CACHE: dict[int, torch.Tensor] = {}


def _pixel_permutation(seed: int) -> torch.Tensor:
    if seed not in _PERM_CACHE:
        g = torch.Generator().manual_seed(seed)
        _PERM_CACHE[seed] = torch.randperm(784, generator=g)
    return _PERM_CACHE[seed]


class _SeqMNIST(Dataset):
    """Reshapes cached MNIST images into per-task sequences lazily per item."""

    def __init__(self, imgs, labels, variant: str, perm=None):
        self.imgs, self.labels, self.variant, self.perm = imgs, labels, variant, perm

    def __len__(self):
        return self.imgs.shape[0]

    def __getitem__(self, i):
        img = self.imgs[i]                       # (28, 28)
        if self.variant == "row":
            x = img                              # (28, 28) -> T=28, d_in=28
        else:
            flat = img.reshape(784)              # raster order
            if self.perm is not None:
                flat = flat[self.perm]
            x = flat.unsqueeze(-1)               # (784, 1)
        return x, self.labels[i]


def _collate(task_name):
    def collate(items):
        xs = torch.stack([it[0] for it in items], dim=0)
        ys = torch.stack([it[1] for it in items], dim=0)
        return SequenceBatch(x=xs, y=ys, task=task_name)
    return collate


def _make_smnist_loader(variant: str, task_name: str, use_perm: bool):
    def meta_fn(cfg) -> TaskMeta:
        if variant == "row":
            return TaskMeta(d_in=28, n_classes=10, seq_len=28, kind="classification")
        return TaskMeta(d_in=1, n_classes=10, seq_len=784, kind="classification")

    def loader_fn(split: str, cfg):
        imgs, labels = _load_mnist(split, cfg)
        perm = _pixel_permutation(int(cfg.train.seed)) if use_perm else None
        ds = _SeqMNIST(imgs, labels, variant, perm)
        shuffle = split == "train"
        g = torch.Generator().manual_seed(int(cfg.train.seed))
        return DataLoader(
            ds,
            batch_size=int(cfg.train.batch_size),
            shuffle=shuffle,
            num_workers=int(getattr(cfg.train, "num_workers", 0)),
            collate_fn=_collate(task_name),
            generator=g,
            drop_last=False,
        )

    return meta_fn, loader_fn


for _name, _variant, _perm in [
    ("smnist_row", "row", False),
    ("smnist_pixel", "pixel", False),
    ("psmnist", "pixel", True),
]:
    _m, _l = _make_smnist_loader(_variant, _name, _perm)
    register_task(_name, _m, _l)


# --------------------------------------------------------------------------- #
# Synthetic, download-free classification task (tests / smoke).
# --------------------------------------------------------------------------- #
def randcls_meta(cfg) -> TaskMeta:
    d_in = int(getattr(cfg.train, "rand_d_in", 8))
    n_classes = int(getattr(cfg.train, "rand_classes", 4))
    T = int(getattr(cfg.train, "rand_T", 20))
    return TaskMeta(d_in=d_in, n_classes=n_classes, seq_len=T, kind="classification")


class _RandCls:
    """Linearly-separable-in-time synthetic task: each class has a fixed random
    per-timestep signal template; samples are template + noise.  Learnable well
    above chance by any of the four rules, no download required."""

    def __init__(self, split, cfg):
        self.cfg = cfg
        m = randcls_meta(cfg)
        self.d_in, self.n_classes, self.T = m.d_in, m.n_classes, m.seq_len
        self.B = int(cfg.train.batch_size)
        self.n_batches = int(getattr(cfg.train, "rand_batches", 20 if split == "train" else 5))
        self.base_seed = int(cfg.train.seed) + (0 if split == "train" else 7000)
        # Shared class templates (same across splits, seeded independently of data).
        tg = torch.Generator().manual_seed(1234 + int(cfg.train.seed))
        self.templates = torch.randn(self.n_classes, self.T, self.d_in, generator=tg)

    def __iter__(self):
        for b in range(self.n_batches):
            g = torch.Generator().manual_seed(self.base_seed + b)
            y = torch.randint(0, self.n_classes, (self.B,), generator=g)
            noise = 0.5 * torch.randn(self.B, self.T, self.d_in, generator=g)
            x = self.templates[y] + noise
            yield SequenceBatch(x=x.to(torch.float32), y=y, task="rand_cls")


register_task("rand_cls", randcls_meta, lambda split, cfg: _RandCls(split, cfg))
