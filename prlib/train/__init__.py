"""Training package (WP5): supervised loop, single-run driver, grid builders."""

from .grid import (
    CORE_TASKS,
    RULES,
    describe_grid,
    h4_copy_grid,
    make_cfg,
    primary_grid,
    size_sweep_grid,
)
from .supervised import (
    RunResult,
    evaluate,
    resolve_device,
    resolve_task_dims,
    set_all_seeds,
    train_one,
)

__all__ = [
    "train_one",
    "evaluate",
    "RunResult",
    "set_all_seeds",
    "resolve_device",
    "resolve_task_dims",
    "make_cfg",
    "primary_grid",
    "size_sweep_grid",
    "h4_copy_grid",
    "describe_grid",
    "RULES",
    "CORE_TASKS",
]
