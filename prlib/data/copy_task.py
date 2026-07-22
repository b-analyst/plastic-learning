"""Synthetic copy / delayed-recall task (WP1).

Memory-capacity probe for H4.  A batch is fully determined by the seed, so two
calls with the same seed reproduce identical tensors.

Sequence layout (length ``T = 2*L + delay``), input dim ``d_in = vocab + 2``:

    [ L content symbols ] [ delay blanks ] [ 1 go cue ] [ L recall blanks ]

Channels ``0 .. vocab-1`` one-hot the content symbols, channel ``vocab`` is the
"blank" marker, channel ``vocab+1`` is the "go" cue.  The target is the original
length-``L`` symbol string, to be emitted at the ``L`` recall steps (the steps
immediately following the go cue).
"""

from __future__ import annotations

import torch

from .base import SequenceBatch, TaskMeta, register_task


BLANK = 0  # symbol id reserved as "blank" for the target during non-recall steps


def _params(cfg):
    # Copy-task hyperparameters live on cfg.train via optional attributes with
    # sensible defaults so the base TrainCfg stays generic.
    L = int(getattr(cfg.train, "copy_len", 10))
    delay = int(getattr(cfg.train, "copy_delay", 50))
    vocab = int(getattr(cfg.train, "copy_vocab", 8))
    return L, delay, vocab


def copy_meta(cfg) -> TaskMeta:
    L, delay, vocab = _params(cfg)
    T = 2 * L + delay + 1          # content L + delay + go(1) + recall L
    recall_start = L + delay + 1          # after content + delay + go cue
    readout_steps = list(range(recall_start, recall_start + L))
    # n_classes = vocab (symbols to recall); d_in = vocab + 2 (symbols + blank + go)
    return TaskMeta(
        d_in=vocab + 2,
        n_classes=vocab,
        seq_len=T,
        kind="sequence",
        readout_steps=readout_steps,
    )


def _make_split_batches(split: str, cfg):
    """Yield deterministic batches for a copy-task split.

    Train and test use disjoint seed streams so the test set is unseen, but both
    are fully reproducible from ``cfg.train.seed``.
    """
    L, delay, vocab = _params(cfg)
    T = 2 * L + delay + 1
    B = int(cfg.train.batch_size)
    base_seed = int(cfg.train.seed) + (0 if split == "train" else 10_000)

    n_batches = int(getattr(cfg.train, "copy_train_batches", 200))
    if split != "train":
        n_batches = int(getattr(cfg.train, "copy_test_batches", 20))

    recall_start = L + delay + 1
    meta = copy_meta(cfg)

    for b in range(n_batches):
        g = torch.Generator().manual_seed(base_seed + b)
        symbols = torch.randint(0, vocab, (B, L), generator=g)  # (B, L) content

        x = torch.zeros(B, T, vocab + 2, dtype=torch.float32)
        # content block: one-hot the symbols over channels [0, vocab)
        idx = symbols.unsqueeze(-1)                              # (B, L, 1)
        x[:, :L, :vocab].scatter_(2, idx, 1.0)
        # blank marker on channel `vocab` everywhere a real symbol is absent
        x[:, L:, vocab] = 1.0
        # go cue on channel `vocab+1` at the single go step
        x[:, recall_start - 1, vocab] = 0.0
        x[:, recall_start - 1, vocab + 1] = 1.0

        y = symbols.clone()                                     # (B, L) targets
        yield SequenceBatch(x=x, y=y, task="copy", readout_steps=meta.readout_steps)


def copy_loader(split: str, cfg):
    # A generator function is itself re-iterable here because each call rebuilds
    # from seeds; wrap in a small iterable object so callers can loop repeatedly.
    return _ReiterableCopy(split, cfg)


class _ReiterableCopy:
    def __init__(self, split, cfg):
        self.split, self.cfg = split, cfg

    def __iter__(self):
        return _make_split_batches(self.split, self.cfg)


register_task("copy", copy_meta, copy_loader)
