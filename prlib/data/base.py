"""Data contracts shared across tasks (WP1).

Every task yields ``SequenceBatch`` objects with a uniform ``(B, T, d_in)`` input
tensor.  Two label conventions coexist under one contract:

* **classification** (sMNIST family): ``y`` is ``(B,)`` int64; the model reads out
  at a single step (``readout_kind == "last"`` / ``"mean"``).
* **sequence recall** (copy task): ``y`` is ``(B, L)`` int64 and ``readout_steps``
  names the ``L`` timesteps at which the corresponding symbols must be produced.

``TaskMeta`` carries the dimensions needed to size the reservoir / decoder and to
tell the learning rules *when* a supervised signal is available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import torch
from torch import Tensor


@dataclass
class TaskMeta:
    d_in: int
    n_classes: int
    seq_len: int
    kind: str            # "classification" | "sequence"
    # For "sequence" tasks: the timesteps (0-indexed into T) that emit a symbol.
    # For "classification": None (readout handled by readout_mode).
    readout_steps: Optional[list[int]] = None


@dataclass
class SequenceBatch:
    x: Tensor            # (B, T, d_in) float32
    y: Tensor            # (B,) int64 (classification) OR (B, L) int64 (copy)
    task: str
    # Present for sequence tasks so rules know where the learning signal lands.
    readout_steps: Optional[list[int]] = None

    def to(self, device) -> "SequenceBatch":
        return SequenceBatch(
            x=self.x.to(device, non_blocking=True),
            y=self.y.to(device, non_blocking=True),
            task=self.task,
            readout_steps=self.readout_steps,
        )

    @property
    def batch_size(self) -> int:
        return self.x.shape[0]


# Filled in by the task modules at import time: name -> builder(split, cfg) -> loader
_TASK_REGISTRY: dict[str, "TaskEntry"] = {}


@dataclass
class TaskEntry:
    meta_fn: "callable"          # (cfg) -> TaskMeta
    loader_fn: "callable"        # (split, cfg) -> Iterable[SequenceBatch]


def register_task(name: str, meta_fn, loader_fn) -> None:
    _TASK_REGISTRY[name] = TaskEntry(meta_fn=meta_fn, loader_fn=loader_fn)


def get_task_meta(name: str, cfg) -> TaskMeta:
    if name not in _TASK_REGISTRY:
        raise KeyError(f"unknown task '{name}'. registered: {sorted(_TASK_REGISTRY)}")
    return _TASK_REGISTRY[name].meta_fn(cfg)


def get_task(name: str, split: str, cfg) -> Iterable[SequenceBatch]:
    """Return an iterable of SequenceBatch for ``name``/``split``.

    ``split`` is "train" | "test".  ``cfg`` is an ExpCfg (tasks read
    ``cfg.train.batch_size``, ``cfg.reservoir.seed`` etc.).
    """
    if name not in _TASK_REGISTRY:
        raise KeyError(f"unknown task '{name}'. registered: {sorted(_TASK_REGISTRY)}")
    return _TASK_REGISTRY[name].loader_fn(split, cfg)


def onehot(y: Tensor, n_classes: int) -> Tensor:
    return torch.nn.functional.one_hot(y, num_classes=n_classes).to(torch.float32)
