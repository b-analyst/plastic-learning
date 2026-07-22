"""Learning rules C1–C4 (WP3): registry + concrete rules.

Importing this package registers all four rules, so
``build_rule("threefactor", reservoir, decoder, rule_cfg)`` works.
"""

from .base import LearningRule, build_rule, register_rule

# Registration side effects:
from . import frozen        # noqa: F401  C1
from . import hebbian       # noqa: F401  C2
from . import threefactor   # noqa: F401  C3
from . import bptt          # noqa: F401  C4

__all__ = ["LearningRule", "build_rule", "register_rule"]
