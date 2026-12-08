"""Autonomous post-training release evaluation, statistics, and dashboard package."""

from .stats import (
    bootstrap_delta_ci,
    build_stratified_manifest,
    compare_runs,
    mcnemar_exact_p,
    summarize_eval_run,
)

__all__ = [
    "bootstrap_delta_ci",
    "build_stratified_manifest",
    "compare_runs",
    "mcnemar_exact_p",
    "summarize_eval_run",
]
