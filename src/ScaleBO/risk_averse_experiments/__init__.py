"""Budget-matched synthetic mean-variance BO experiments.

Run algorithm modules with ``python -m ScaleBO.risk_averse_experiments.<name>``.
Evaluation is independent of training: see :mod:`.accuracy`.
"""

from .common import ExperimentConfig

__all__ = ["ExperimentConfig"]
