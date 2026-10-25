"""Synthetic objectives and frozen finite-candidate HPO benchmarks."""

from .rf_hpo import RandomForestHPO
from .xgboost_hpo import XGBoostHPO

__all__ = ["RandomForestHPO", "XGBoostHPO"]
