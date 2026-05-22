"""
Evaluation utilities for surrogate models.

Provides prediction collection, metrics computation, and result summarization
for all phases of surrogate model development.
"""

from .evaluator import (
    # Result containers
    EvalResults,
    MetricsSummary,
    # Core classes
    PredictionCollector,
    MetricsComputer,
    SurrogateEvaluator,
    # Convenience functions
    evaluate,
    compute_metrics,
    collect_predictions,
    print_summary,
    get_r2_distribution,
)


__all__ = [
    # Result containers
    'EvalResults',
    'MetricsSummary',
    # Core classes
    'PredictionCollector',
    'MetricsComputer',
    'SurrogateEvaluator',
    # Convenience functions
    'evaluate',
    'compute_metrics',
    'collect_predictions',
    'print_summary',
    'get_r2_distribution',
]