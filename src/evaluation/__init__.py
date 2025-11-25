"""Model evaluation package."""
from .metrics import (
    evaluate_regression,
    evaluate_classification,
    compare_models,
    print_evaluation_report
)

__all__ = [
    'evaluate_regression',
    'evaluate_classification',
    'compare_models',
    'print_evaluation_report'
]
