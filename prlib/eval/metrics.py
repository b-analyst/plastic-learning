"""Evaluation metrics & diagnostics (WP7, Section 7.2).

* ``test_accuracy``          — task accuracy on the test split.
* ``activation_sparsity``    — mean active-unit fraction (BDH sparse-positive).
* ``linear_probe_accuracy``  — logistic-regression probe on *frozen* states;
                               how linearly-decodable the substrate is.
* ``graph_modularity``       — Newman modularity of the thresholded |J| graph;
                               does modular structure emerge under C2/C3?
* ``copy_recall_curve``      — per-symbol recall vs. position for the copy task.

Heavy/optional dependencies (scikit-learn, networkx, python-louvain) are imported
lazily so ``import prlib`` stays light and the core training loop never needs them.
"""

from __future__ import annotations

import numpy as np
import torch

from ..data import get_task, get_task_meta


@torch.no_grad()
def _collect_states(reservoir, cfg, split="test", max_samples=2000):
    """Return (H: (M, n) frozen readout states, y: (M,)) for a probe."""
    meta = get_task_meta(cfg.train.task, cfg)
    dev = reservoir.J.device
    seq = meta.kind == "sequence"
    Hs, ys = [], []
    total = 0
    reservoir.eval()
    for batch in get_task(cfg.train.task, split, cfg):
        batch = batch.to(dev)
        out = reservoir.rollout(batch.x, collect=seq)
        if seq:
            h_seq = out["h_seq"]
            for k, t in enumerate(batch.readout_steps):
                Hs.append(h_seq[:, t].cpu())
                ys.append(batch.y[:, k].cpu())
                total += batch.y.shape[0]
        else:
            Hs.append(out["h_last"].cpu())
            ys.append(batch.y.cpu())
            total += batch.y.shape[0]
        if total >= max_samples:
            break
    H = torch.cat(Hs, dim=0)[:max_samples].numpy()
    y = torch.cat(ys, dim=0)[:max_samples].numpy()
    return H, y


@torch.no_grad()
def test_accuracy(reservoir, decoder, cfg, max_batches: int = 0) -> float:
    from ..train.supervised import evaluate  # avoid import cycle at module load
    meta = get_task_meta(cfg.train.task, cfg)
    return evaluate(reservoir, decoder, cfg, meta, max_batches)["test_acc"]


@torch.no_grad()
def activation_sparsity(reservoir, cfg, max_batches: int = 5) -> float:
    dev = reservoir.J.device
    fracs = []
    for bi, batch in enumerate(get_task(cfg.train.task, "test", cfg)):
        if bi >= max_batches:
            break
        batch = batch.to(dev)
        out = reservoir.rollout(batch.x, collect=True)
        fracs.append((out["h_seq"] > 0).float().mean().item())
    return float(np.mean(fracs)) if fracs else 0.0


def linear_probe_accuracy(reservoir, cfg, max_samples: int = 2000) -> float:
    """Logistic-regression probe accuracy on frozen reservoir states."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    H, y = _collect_states(reservoir, cfg, "test", max_samples)
    if len(np.unique(y)) < 2:
        return float("nan")
    Xtr, Xte, ytr, yte = train_test_split(H, y, test_size=0.3, random_state=0, stratify=y)
    clf = LogisticRegression(max_iter=500)
    clf.fit(Xtr, ytr)
    return float(clf.score(Xte, yte))


def graph_modularity(J: torch.Tensor, keep_frac: float = 0.05) -> float:
    """Newman modularity of the thresholded |J| graph.

    Keeps the top ``keep_frac`` of edges by |weight|, builds an undirected graph,
    detects communities (python-louvain if available, else networkx greedy), and
    returns the modularity Q. Diagnostic only — not a success metric.
    """
    import networkx as nx

    A = J.detach().abs().cpu().numpy()
    np.fill_diagonal(A, 0.0)
    n = A.shape[0]
    flat = A[np.triu_indices(n, k=1)]
    if flat.size == 0 or flat.max() == 0:
        return 0.0
    thresh = np.quantile(flat, 1.0 - keep_frac)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    iu, ju = np.where(np.triu(A, k=1) >= thresh)
    for i, j in zip(iu.tolist(), ju.tolist()):
        G.add_edge(i, j, weight=float(A[i, j]))
    if G.number_of_edges() == 0:
        return 0.0
    try:
        import community as community_louvain  # python-louvain

        partition = community_louvain.best_partition(G, weight="weight")
        return float(community_louvain.modularity(partition, G, weight="weight"))
    except Exception:
        from networkx.algorithms.community import (
            greedy_modularity_communities,
            modularity,
        )

        comms = list(greedy_modularity_communities(G, weight="weight"))
        return float(modularity(G, comms, weight="weight"))


@torch.no_grad()
def copy_recall_curve(reservoir, decoder, cfg, max_batches: int = 10):
    """Per-position symbol recall for the copy task. Returns np.array length L."""
    meta = get_task_meta(cfg.train.task, cfg)
    assert meta.kind == "sequence", "copy_recall_curve is for the copy task"
    dev = reservoir.J.device
    L = len(meta.readout_steps)
    correct = np.zeros(L)
    total = 0
    for bi, batch in enumerate(get_task(cfg.train.task, "test", cfg)):
        if bi >= max_batches:
            break
        batch = batch.to(dev)
        out = reservoir.rollout(batch.x, collect=True)
        h_seq = out["h_seq"]
        for k, t in enumerate(batch.readout_steps):
            pred = decoder(h_seq[:, t]).argmax(-1)
            correct[k] += (pred == batch.y[:, k]).sum().item()
        total += batch.y.shape[0]
    return correct / max(total, 1)


def max_recall_delay(recall_curve, threshold: float = 0.9) -> float:
    """Mean recall across positions (memory-capacity summary for H4)."""
    return float(np.mean(recall_curve))
