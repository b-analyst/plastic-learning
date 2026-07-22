"""Config dataclasses + YAML loader (WP0).

The three nested config objects (`ReservoirCfg`, `RuleCfg`, `TrainCfg`) are the
single source of truth for a run.  `ExpCfg` bundles them and carries a couple of
task-derived fields (`d_in`, `n_classes`) that are resolved from the task name so
that the reservoir / decoder can be sized without the caller repeating himself.

Contract (plan Section 9, WP0):

    ExpCfg.from_yaml("configs/C3_threefactor.yaml") -> populated object
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any

import yaml


@dataclass
class ReservoirCfg:
    n: int = 1024              # reservoir neurons
    d_in: int = 28            # input dim (resolved from the task if left default)
    alpha: float = 0.3        # leak (smaller = longer memory)
    rho: float = 1.0          # spectral radius at init ("edge of chaos")
    seed: int = 0             # init seed for J / W_in


@dataclass
class RuleCfg:
    name: str = "frozen"      # "frozen" | "hebbian" | "threefactor" | "bptt"
    eta: float = 1e-3         # rule learning rate (unused for frozen)
    lam: float = 1e-4         # decay lambda applied to J
    gamma: float = 0.9        # eligibility-trace decay (threefactor)
    readout_mode: str = "grad"  # "ridge" | "grad" (frozen also supports ridge)
    tbptt_k: int = 50         # truncated-BPTT window (bptt only)
    renorm_every: int = 0     # hebbian: extra EXACT spectral renorm every k batches (0 = never)
    ridge_beta: float = 1e-2  # ridge regularization (frozen/ridge readout)
    lr_reservoir: float = 1e-3  # optimizer LR for reservoir params (bptt only)
    pool: str = "last"        # readout pooling for classification: "last" | "mean"
    # Hebbian per-step spectral-radius homeostasis (required for stability on
    # non-negative ReLU activity; see reservoir.renorm_spectral_fast_).
    homeostasis: bool = True
    homeostasis_iters: int = 5


@dataclass
class TrainCfg:
    task: str = "smnist_row"  # see prlib.data task registry
    batch_size: int = 128
    epochs: int = 20
    lr_decoder: float = 1e-3
    device: str = "cuda"
    seed: int = 0
    log_backend: str = "tensorboard"   # "tensorboard" | "wandb" | "none"
    max_train_batches: int = 0   # 0 = full epoch; >0 caps batches/epoch (fast smoke)
    max_eval_batches: int = 0    # 0 = full test set
    eval_every: int = 1          # run evaluation every N epochs
    num_workers: int = 2


@dataclass
class ExpCfg:
    reservoir: ReservoirCfg = field(default_factory=ReservoirCfg)
    rule: RuleCfg = field(default_factory=RuleCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    # Task-derived; populated by resolve_task_dims() at build time.
    d_in: int = 0
    n_classes: int = 0
    seq_len: int = 0

    @classmethod
    def from_yaml(cls, path: str) -> "ExpCfg":
        with open(path, "r") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ExpCfg":
        return _from_dict(cls, raw)

    def to_dict(self) -> dict[str, Any]:
        return _to_dict(self)


# --------------------------------------------------------------------------- #
# Generic (shallow-nested) dataclass <-> dict helpers.
# --------------------------------------------------------------------------- #
def _from_dict(dc_type, raw: dict[str, Any]):
    if raw is None:
        raw = {}
    # Resolve string annotations (we use `from __future__ import annotations`)
    # to real types so nested dataclasses are reconstructed, not left as dicts.
    hints = typing.get_type_hints(dc_type)
    kwargs: dict[str, Any] = {}
    for f in fields(dc_type):
        if f.name not in raw:
            continue
        val = raw[f.name]
        ftype = hints.get(f.name, f.type)
        if is_dataclass(ftype) and isinstance(val, dict):
            kwargs[f.name] = _from_dict(ftype, val)
        else:
            kwargs[f.name] = val
    return dc_type(**kwargs)


def _to_dict(obj) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in fields(obj):
        val = getattr(obj, f.name)
        out[f.name] = _to_dict(val) if is_dataclass(val) else val
    return out
