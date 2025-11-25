"""
Model evaluation utilities.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error, confusion_matrix, classification_report
)


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calculate regression metrics.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        Dictionary with RMSE, MAE, R2, and MAPE
    """
    # Remove NaN values
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true_clean = y_true[mask]
    y_pred_clean = y_pred[mask]
    
    if len(y_true_clean) == 0:
        return {
            'rmse': np.nan,
            'mae': np.nan,
            'r2': np.nan,
            'mape': np.nan,
            'n_samples': 0
        }
    
    rmse = np.sqrt(mean_squared_error(y_true_clean, y_pred_clean))
    mae = mean_absolute_error(y_true_clean, y_pred_clean)
    r2 = r2_score(y_true_clean, y_pred_clean) if y_true_clean.std() > 0 else np.nan
    
    # MAPE (avoid division by zero)
    mape = np.nan
    if (y_true_clean != 0).any():
        try:
            mape = mean_absolute_percentage_error(y_true_clean, y_pred_clean)
        except:
            pass
    
    return {
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mape': mape,
        'n_samples': len(y_true_clean)
    }


def evaluate_classification(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calculate classification metrics.
    
    Args:
        y_true: True labels (binary)
        y_pred: Predicted labels (binary)
        
    Returns:
        Dictionary with accuracy, precision, recall, F1, and confusion matrix
    """
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Metrics
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': {
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
            'tp': int(tp)
        },
        'n_samples': len(y_true)
    }


def compare_models(
    y_true: np.ndarray,
    y_pred_baseline: np.ndarray,
    y_pred_improved: np.ndarray,
    model_names: tuple = ("Baseline", "Improved")
) -> pd.DataFrame:
    """
    Compare two models side by side.
    
    Args:
        y_true: True values
        y_pred_baseline: Baseline predictions
        y_pred_improved: Improved predictions
        model_names: Tuple of model names
        
    Returns:
        DataFrame with comparison metrics
    """
    metrics_baseline = evaluate_regression(y_true, y_pred_baseline)
    metrics_improved = evaluate_regression(y_true, y_pred_improved)
    
    comparison = pd.DataFrame({
        model_names[0]: [
            f"{metrics_baseline['rmse']:.0f}",
            f"{metrics_baseline['mae']:.0f}",
            f"{metrics_baseline['r2']:.3f}" if not np.isnan(metrics_baseline['r2']) else "N/A",
            f"{metrics_baseline['mape']:.3f}" if not np.isnan(metrics_baseline['mape']) else "N/A"
        ],
        model_names[1]: [
            f"{metrics_improved['rmse']:.0f}",
            f"{metrics_improved['mae']:.0f}",
            f"{metrics_improved['r2']:.3f}" if not np.isnan(metrics_improved['r2']) else "N/A",
            f"{metrics_improved['mape']:.3f}" if not np.isnan(metrics_improved['mape']) else "N/A"
        ],
        'Improvement': [
            f"{(1 - metrics_improved['rmse']/metrics_baseline['rmse'])*100:+.1f}%",
            f"{(1 - metrics_improved['mae']/metrics_baseline['mae'])*100:+.1f}%",
            "N/A",
            "N/A"
        ]
    }, index=['RMSE (W)', 'MAE (W)', 'R²', 'MAPE'])
    
    return comparison


def print_evaluation_report(
    metrics: dict,
    title: str = "Model Performance"
):
    """
    Print formatted evaluation report.
    
    Args:
        metrics: Dictionary of metrics
        title: Report title
    """
    print("=" * 60)
    print(title)
    print("=" * 60)
    
    if 'rmse' in metrics:
        print(f"RMSE: {metrics['rmse']:.0f} W")
    if 'mae' in metrics:
        print(f"MAE:  {metrics['mae']:.0f} W")
    if 'r2' in metrics and not np.isnan(metrics['r2']):
        print(f"R²:   {metrics['r2']:.3f}")
    if 'mape' in metrics and not np.isnan(metrics['mape']):
        print(f"MAPE: {metrics['mape']:.3f}")
    
    if 'accuracy' in metrics:
        print(f"\nAccuracy:  {metrics['accuracy']:.3f}")
        print(f"Precision: {metrics['precision']:.3f}")
        print(f"Recall:    {metrics['recall']:.3f}")
        print(f"F1-Score:  {metrics['f1']:.3f}")
        
        if 'confusion_matrix' in metrics:
            cm = metrics['confusion_matrix']
            print("\nConfusion Matrix:")
            print(f"  TN={cm['tn']:>6,}  FP={cm['fp']:>6,}")
            print(f"  FN={cm['fn']:>6,}  TP={cm['tp']:>6,}")
    
    if 'n_samples' in metrics:
        print(f"\nSamples: {metrics['n_samples']:,}")
    
    print("=" * 60)
