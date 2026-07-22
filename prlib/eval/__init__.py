"""Evaluation package (WP7): metrics + plots."""

from .metrics import (
    activation_sparsity,
    copy_recall_curve,
    graph_modularity,
    linear_probe_accuracy,
    max_recall_delay,
    test_accuracy,
)
from .plots import (
    ablation_table,
    accuracy_bar_chart,
    copy_recall_vs_delay,
    load_results,
    make_all_figures,
    sample_efficiency_curves,
)

__all__ = [
    "test_accuracy",
    "activation_sparsity",
    "linear_probe_accuracy",
    "graph_modularity",
    "copy_recall_curve",
    "max_recall_delay",
    "load_results",
    "accuracy_bar_chart",
    "sample_efficiency_curves",
    "copy_recall_vs_delay",
    "ablation_table",
    "make_all_figures",
]
