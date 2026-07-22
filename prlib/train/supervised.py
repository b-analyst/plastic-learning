"""Phase-1 supervised training loop + single-run driver (WP5).

``train_one(cfg)`` builds a reservoir + readout + learning rule, trains for
``cfg.train.epochs`` calling ``rule.train_step`` on each batch, evaluates on the
test split, and returns a ``RunResult`` (also checkpointed to disk).

All randomness (torch / numpy / python / CUDA) is seeded from
``cfg.train.seed`` so matched runs across conditions see identical init and data
order — the comparability guarantee from WP3.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from ..config import ExpCfg
from ..data import get_task, get_task_meta
from ..model.decoder import ReadoutHead
from ..model.reservoir import Reservoir
from ..model.rules import build_rule


# --------------------------------------------------------------------------- #
# Seeding & device
# --------------------------------------------------------------------------- #
def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> str:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return requested


def resolve_task_dims(cfg: ExpCfg) -> ExpCfg:
    """Populate cfg.reservoir.d_in / cfg.n_classes / cfg.seq_len from the task."""
    meta = get_task_meta(cfg.train.task, cfg)
    cfg.reservoir.d_in = meta.d_in
    cfg.n_classes = meta.n_classes
    cfg.seq_len = meta.seq_len
    cfg.d_in = meta.d_in
    return cfg


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #
@dataclass
class RunResult:
    task: str
    rule: str
    n: int
    seed: int
    config: dict
    history: list = field(default_factory=list)   # per-epoch dicts
    test_acc: float = 0.0
    test_metrics: dict = field(default_factory=dict)
    wall_time_s: float = 0.0
    device: str = "cpu"
    checkpoint_path: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Evaluation (rule-agnostic; plasticity off)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(reservoir, decoder, cfg: ExpCfg, meta, max_batches: int = 0) -> dict:
    reservoir.eval()
    decoder.eval()
    dev = next(decoder.parameters()).device
    seq = meta.kind == "sequence"
    correct = 0
    total = 0
    sparsities = []
    for bi, batch in enumerate(get_task(cfg.train.task, "test", cfg)):
        if max_batches and bi >= max_batches:
            break
        batch = batch.to(dev)
        if seq:
            out = reservoir.rollout(batch.x, collect=True)
            h_seq = out["h_seq"]
            logits = torch.stack(
                [decoder(h_seq[:, t]) for t in batch.readout_steps], dim=1
            )
            pred = logits.argmax(-1)
            correct += (pred == batch.y).sum().item()
            total += batch.y.numel()
            sparsities.append((h_seq[:, -1] > 0).float().mean().item())
        else:
            out = reservoir.rollout(batch.x, collect=False)
            state = out["h_mean"] if getattr(cfg.rule, "pool", "last") == "mean" else out["h_last"]
            logits = decoder(state)
            pred = logits.argmax(-1)
            correct += (pred == batch.y).sum().item()
            total += batch.y.shape[0]
            sparsities.append((state > 0).float().mean().item())
    reservoir.train()
    decoder.train()
    acc = correct / max(total, 1)
    return {"test_acc": acc, "test_sparsity": float(np.mean(sparsities)) if sparsities else 0.0}


# --------------------------------------------------------------------------- #
# Single run
# --------------------------------------------------------------------------- #
def train_one(cfg: ExpCfg, results_dir: str = "results", verbose: bool = True) -> RunResult:
    cfg = resolve_task_dims(cfg)
    set_all_seeds(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    meta = get_task_meta(cfg.train.task, cfg)

    reservoir = Reservoir(cfg.reservoir).to(device)
    decoder = ReadoutHead(cfg.reservoir.n, cfg.n_classes).to(device)
    rule = build_rule(cfg.rule.name, reservoir, decoder, cfg.rule)
    dec_opt = torch.optim.Adam(decoder.parameters(), lr=cfg.train.lr_decoder)

    history = []
    examples_seen = 0
    t0 = time.time()
    for epoch in range(cfg.train.epochs):
        reservoir.train()
        decoder.train()
        ep_loss, ep_acc, ep_sp, nb = 0.0, 0.0, 0.0, 0
        for bi, batch in enumerate(get_task(cfg.train.task, "train", cfg)):
            if cfg.train.max_train_batches and bi >= cfg.train.max_train_batches:
                break
            batch = batch.to(device)
            m = rule.train_step(batch, dec_opt)
            if not torch.isfinite(reservoir.J).all():
                raise RuntimeError(
                    f"reservoir.J went non-finite (rule={cfg.rule.name}, task={cfg.train.task}, "
                    f"n={cfg.reservoir.n}, seed={cfg.train.seed}, epoch={epoch}, batch={bi}). "
                    f"This is a real instability, not noise -- the resulting accuracy would silently "
                    f"collapse to the dataset's most-common-class prior via argmax tie-breaking on "
                    f"NaN logits. Check the learning rule's stabilization (spectral homeostasis / "
                    f"decay / eta) for this n and task."
                )
            examples_seen += batch.batch_size
            if not np.isnan(m.get("loss", float("nan"))):
                ep_loss += m["loss"]
            ep_acc += m["acc"]
            ep_sp += m.get("sparsity", 0.0)
            nb += 1
        rule.on_epoch_end()

        rec = {
            "epoch": epoch,
            "examples_seen": examples_seen,
            "train_loss": ep_loss / max(nb, 1),
            "train_acc": ep_acc / max(nb, 1),
            "train_sparsity": ep_sp / max(nb, 1),
        }
        if (epoch % max(cfg.train.eval_every, 1) == 0) or (epoch == cfg.train.epochs - 1):
            ev = evaluate(reservoir, decoder, cfg, meta, cfg.train.max_eval_batches)
            rec.update(ev)
        history.append(rec)
        if verbose:
            msg = f"[{cfg.rule.name}/{cfg.train.task}/n{cfg.reservoir.n}/s{cfg.train.seed}] " \
                  f"ep {epoch:02d} train_acc {rec['train_acc']:.3f}"
            if "test_acc" in rec:
                msg += f" test_acc {rec['test_acc']:.3f}"
            print(msg, flush=True)

    wall = time.time() - t0
    final_test = history[-1].get("test_acc", 0.0)
    ckpt_path = _checkpoint(reservoir, decoder, cfg, results_dir)
    result = RunResult(
        task=cfg.train.task,
        rule=cfg.rule.name,
        n=cfg.reservoir.n,
        seed=cfg.train.seed,
        config=cfg.to_dict(),
        history=history,
        test_acc=final_test,
        test_metrics=history[-1] if history else {},
        wall_time_s=wall,
        device=device,
        checkpoint_path=ckpt_path,
    )
    _write_result(result, results_dir)
    return result


def _run_tag(cfg: ExpCfg) -> str:
    return f"seed{cfg.train.seed}_n{cfg.reservoir.n}"


def _checkpoint(reservoir, decoder, cfg: ExpCfg, results_dir: str) -> str:
    d = os.path.join(results_dir, cfg.train.task, cfg.rule.name)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{_run_tag(cfg)}.pt")
    torch.save(
        {
            "J": reservoir.J.detach().cpu(),
            "W_in": reservoir.W_in.detach().cpu(),
            "b": reservoir.b.detach().cpu(),
            "W_out": decoder.linear.weight.detach().cpu(),
            "b_out": decoder.linear.bias.detach().cpu(),
            "config": cfg.to_dict(),
            "seed": cfg.train.seed,
        },
        path,
    )
    return path


def _write_result(result: RunResult, results_dir: str) -> str:
    d = os.path.join(results_dir, result.task, result.rule)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"seed{result.seed}_n{result.n}.json")
    with open(path, "w") as f:
        json.dump(result.to_dict(), f, indent=2)
    return path
