"""Figures + ablation tables from a results directory (WP7, Section 7.3).

Reads the per-run JSON files written by ``train_one`` (``results/{task}/{rule}/
seed{seed}_n{n}.json``), aggregates across seeds (mean ± std), and produces:

1. accuracy bar chart by condition, per task;
2. sample-efficiency curves (test acc vs. examples seen);
3. copy recall vs. delay per λ (H4);
4. a master ablation table (markdown + CSV).

matplotlib is imported lazily and uses the non-interactive "Agg" backend so this
runs headless (Colab / CI).
"""

from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import numpy as np

RULE_ORDER = ["frozen", "hebbian", "threefactor", "bptt"]
RULE_LABEL = {
    "frozen": "C1 Frozen",
    "hebbian": "C2 Hebbian",
    "threefactor": "C3 Three-factor",
    "bptt": "C4 BPTT",
}


def load_results(results_dir: str = "results") -> list[dict]:
    out = []
    for path in glob.glob(os.path.join(results_dir, "*", "*", "*.json")):
        with open(path) as f:
            out.append(json.load(f))
    return out


def _agg_final_acc(results):
    """(task, rule, n) -> (mean, std, list) of final test_acc across seeds."""
    buckets = defaultdict(list)
    for r in results:
        buckets[(r["task"], r["rule"], r["n"])].append(r.get("test_acc", 0.0))
    agg = {}
    for k, vals in buckets.items():
        agg[k] = (float(np.mean(vals)), float(np.std(vals)), vals)
    return agg


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def accuracy_bar_chart(results, task, out_path, n=None):
    plt = _mpl()
    agg = _agg_final_acc(results)
    rules = [r for r in RULE_ORDER
             if any(k[0] == task and k[1] == r and (n is None or k[2] == n) for k in agg)]
    means, stds = [], []
    for r in rules:
        keys = [k for k in agg if k[0] == task and k[1] == r and (n is None or k[2] == n)]
        vals = [agg[k][0] for k in keys]
        means.append(np.mean(vals) if vals else 0.0)
        stds.append(np.mean([agg[k][1] for k in keys]) if keys else 0.0)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([RULE_LABEL[r] for r in rules], means, yerr=stds, capsize=5,
           color=["#7A7A7A", "#0F6E56", "#534AB7", "#185FA5"][: len(rules)])
    ax.set_ylabel("Test accuracy")
    ax.set_title(f"Ablation — {task}")
    ax.set_ylim(0, 1)
    for i, m in enumerate(means):
        ax.text(i, m + 0.02, f"{m:.2f}", ha="center")
    plt.xticks(rotation=15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def sample_efficiency_curves(results, task, out_path, n=1024):
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(6, 4))
    by_rule = defaultdict(list)
    for r in results:
        if r["task"] == task and r["n"] == n:
            by_rule[r["rule"]].append(r["history"])
    for rule in RULE_ORDER:
        hists = by_rule.get(rule, [])
        if not hists:
            continue
        # align on examples_seen from the first seed; average test_acc where present
        xs = [rec["examples_seen"] for rec in hists[0] if "test_acc" in rec]
        series = []
        for h in hists:
            series.append([rec["test_acc"] for rec in h if "test_acc" in rec])
        L = min(len(s) for s in series)
        arr = np.array([s[:L] for s in series])
        ax.plot(xs[:L], arr.mean(0), marker="o", label=RULE_LABEL[rule])
        ax.fill_between(xs[:L], arr.mean(0) - arr.std(0), arr.mean(0) + arr.std(0), alpha=0.15)
    ax.set_xlabel("Training examples seen")
    ax.set_ylabel("Test accuracy")
    ax.set_title(f"Sample efficiency — {task}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def copy_recall_vs_delay(results, out_path):
    """H4 figure: mean copy recall (final test_acc) vs delay, one line per λ,
    faceted implicitly by rule via marker. Expects copy-task runs whose config
    carries copy_delay and rule.lam."""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(6, 4))
    pts = defaultdict(lambda: defaultdict(list))  # (rule, lam) -> delay -> [acc]
    for r in results:
        if r["task"] != "copy":
            continue
        cfg = r["config"]
        delay = cfg["train"].get("copy_delay", None)
        lam = cfg["rule"]["lam"]
        if delay is None:
            continue
        pts[(r["rule"], lam)][delay].append(r.get("test_acc", 0.0))
    for (rule, lam), dd in sorted(pts.items()):
        delays = sorted(dd)
        means = [np.mean(dd[d]) for d in delays]
        ax.plot(delays, means, marker="o", label=f"{rule} λ={lam:g}")
    ax.set_xlabel("Copy delay (steps)")
    ax.set_ylabel("Symbol recall")
    ax.set_title("H4 — memory capacity vs. delay & decay λ")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def ablation_table(results, out_dir):
    """Write ablation_table.md and ablation_table.csv. Returns the markdown str."""
    os.makedirs(out_dir, exist_ok=True)
    agg = _agg_final_acc(results)
    tasks = sorted({k[0] for k in agg})
    ns = sorted({k[2] for k in agg})
    lines = ["# Ablation results (final test accuracy, mean ± std over seeds)\n"]
    csv_rows = ["task,n,rule,mean_acc,std_acc,n_seeds"]
    for task in tasks:
        for n in ns:
            present = [r for r in RULE_ORDER if (task, r, n) in agg]
            if not present:
                continue
            lines.append(f"\n## {task}  (n={n})\n")
            lines.append("| Condition | Test acc |")
            lines.append("|-----------|----------|")
            for rule in present:
                m, s, vals = agg[(task, rule, n)]
                lines.append(f"| {RULE_LABEL[rule]} | {m:.3f} ± {s:.3f} |")
                csv_rows.append(f"{task},{n},{rule},{m:.4f},{s:.4f},{len(vals)}")
    md = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "ablation_table.md"), "w") as f:
        f.write(md)
    with open(os.path.join(out_dir, "ablation_table.csv"), "w") as f:
        f.write("\n".join(csv_rows) + "\n")
    return md


def make_all_figures(results_dir="results", fig_dir="figures"):
    """Generate every standard figure + the ablation table from results_dir."""
    os.makedirs(fig_dir, exist_ok=True)
    results = load_results(results_dir)
    if not results:
        raise RuntimeError(f"no result JSONs found under {results_dir}")
    made = []
    tasks = sorted({r["task"] for r in results})
    for task in tasks:
        if task == "copy":
            continue
        made.append(accuracy_bar_chart(results, task, os.path.join(fig_dir, f"acc_{task}.png")))
        # Pick the most-represented reservoir size for the sample-efficiency plot.
        ns = [r["n"] for r in results if r["task"] == task]
        n = max(set(ns), key=ns.count) if ns else 1024
        try:
            made.append(sample_efficiency_curves(
                results, task, os.path.join(fig_dir, f"sample_eff_{task}.png"), n=n))
        except Exception as e:  # pragma: no cover - plotting robustness
            print(f"skip sample-eff {task}: {e}")
    if any(r["task"] == "copy" for r in results):
        made.append(copy_recall_vs_delay(results, os.path.join(fig_dir, "h4_copy_recall.png")))
    made.append(ablation_table(results, fig_dir))
    return made
