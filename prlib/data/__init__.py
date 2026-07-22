"""Data pipeline (WP1): task registry + concrete tasks.

Importing this package registers all tasks as a side effect, so
``get_task("smnist_row", "train", cfg)`` works after ``import prlib.data``.
"""

from .base import (
    SequenceBatch,
    TaskMeta,
    get_task,
    get_task_meta,
    onehot,
    register_task,
)

# Registration side effects:
from . import copy_task  # noqa: F401
from . import smnist      # noqa: F401

__all__ = [
    "SequenceBatch",
    "TaskMeta",
    "get_task",
    "get_task_meta",
    "onehot",
    "register_task",
]
