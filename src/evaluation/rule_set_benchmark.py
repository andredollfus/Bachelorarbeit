"""
Rule Set Benchmarking for Fuzzy Snow Inference System
======================================================

This module provides comprehensive evaluation and comparison of different
fuzzy rule sets for snow adhesion prediction.

Metrics evaluated:
- Classification accuracy (binary and multi-class)
- MAE, RMSE for continuous prediction
- Precision, Recall, F1-Score per class
- Confusion matrices
- Rule activation statistics
- Feature importance per rule set
"""

import numpy as np
import pandas as pd
from pathlib import Path
import time
from sklearn.metrics import (
    accuracy_score, mean_absolute_error, mean_squared_error,
    precision_recall_fscore_support, confusion_matrix,
    classification_report
)
from typing import Dict, List, Tuple
import warnings

warnings.filterwarnings('ignore')


class RuleSetBenchmark:
    """
    Comprehensive benchmarking system for comparing fuzzy rule sets.
    """
    
    def __init__(self, data_path: str, output_dir: str = None):
        """
        Initialize benchmarking system.
        
        Parameters
        ----------
        data_path : str
            Path to the dataset CSV file
        output_dir : str, optional
            Directory to save benchmark results
        """
        self.data_path = Path(data_path)
        self.output_dir = Path(output_dir) if output_dir else Path("Notebooks/eda_outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load data
        print(f"Loading data from {self.data_path}")
        # Try to load with index as datetime, handle different index names
        try:
            self.df = pd.read_csv(self.data_path, index_col=0, parse_dates=[0])
        except:
            # Fallback to simple load
            self.df = pd.read_csv(self.data_path, index_col=0)
        
        # Results storage
        self.results = {}
        self.timing = {}
        
    def prepare_data(self, snow_threshold: float = 0.5, use_manual_labels: bool = True):
        """
        Prepare ground truth labels from data.
        
        Parameters
        ----------
        snow_threshold : float
            Threshold for binary snow classification (default 0.5)
        use_manual_labels : bool
            If True and 'manual_label' column exists, use it for ground truth
        """
        # Check if manual labels are available
        if use_manual_labels and 'manual_label' in self.df.columns:
            print(f"✓ Using manual ground truth labels")
            print(f"  Manual label distribution BEFORE conversion: {self.df['manual_label'].value_counts().to_dict()}")
            
            # Binary: complete = 1, none = 0
            self.df['has_snow_binary'] = (self.df['manual_label'] == 'complete').astype(int)
            # Multi-class: use manual labels directly
            self.df['adhesion_class'] = self.df['manual_label']
            
            print(f"  Binary distribution AFTER conversion: {self.df['has_snow_binary'].value_counts().to_dict()}")
            print(f"  ✓ Verified: {(self.df['has_snow_binary'] == 1).sum()} complete, {(self.df['has_snow_binary'] == 0).sum()} none")
        else:
            print(f"✓ Computing labels from adhesion values")
            # Create binary snow labels
            self.df['has_snow_binary'] = (self.df['adhesion'] >= snow_threshold).astype(int)
            
            # Create multi-class labels
            self.df['adhesion_class'] = pd.cut(
                self.df['adhesion'],
                bins=[-0.01, 0.15, 0.45, 0.75, 0.95, 1.01],
                labels=['none', 'light', 'moderate', 'heavy', 'complete']
            )
        
        print(f"\nData prepared: {len(self.df)} samples")
        print(f"Binary distribution: {self.df['has_snow_binary'].value_counts().to_dict()}")
        print(f"Multi-class distribution:\n{self.df['adhesion_class'].value_counts()}")
        
    def evaluate_rule_set(self, rule_set_id: str, fuzzy_system_class):
        """
        Evaluate a single rule set on the full dataset.
        
        Parameters
        ----------
        rule_set_id : str
            Rule set identifier ('A', 'B', 'C', 'D', 'E')
        fuzzy_system_class : class
            FuzzySnowInference class to instantiate
        
        Returns
        -------
        dict
            Comprehensive evaluation metrics
        """
        print(f"\n{'='*70}")
        print(f"Evaluating Rule Set {rule_set_id}")
        print(f"{'='*70}")
        
        # Initialize system with specific rule set
        start_time = time.time()
        fuzzy = fuzzy_system_class(rule_set_id=rule_set_id)
        init_time = time.time() - start_time
        
        # Get rule set info
        rule_info = fuzzy.get_rule_set_info()
        print(f"Rule Set: {rule_info['name']}")
        print(f"Description: {rule_info['description']}")
        print(f"Rule Count: {rule_info['rule_count']}")
        print(f"Features: {', '.join(rule_info['features'])}")
        
        # Inference on all samples
        predictions = []
        explanations = []
        inference_times = []
        
        print(f"Running inference on {len(self.df)} samples...")
        for idx, row in self.df.iterrows():
            try:
                start = time.time()
                crisp_value, explanation = fuzzy.infer_with_explanation(
                    snowfall_2d=row['snowfall_2d'],
                    temp_2m=row['temp_2m'],
                    shortfall=row['shortfall'],
                    snow_depth_today=row['snow_depth_today'],
                    snow_depth_increase=row.get('snow_depth_increase', 0),
                    irradiance=row['irradiance'],
                    cloud_cover=row['cloud_cover'],
                    wind_speed=row['wind_speed'],
                    temp_spread=row['temp_spread']
                )
                inference_times.append(time.time() - start)
                predictions.append(crisp_value)
                explanations.append(explanation)
            except Exception as e:
                print(f"Error at index {idx}: {e}")
                predictions.append(np.nan)
                explanations.append(None)
                inference_times.append(0)
        
        # Store predictions
        self.df[f'pred_{rule_set_id}'] = predictions
        self.df[f'pred_{rule_set_id}_binary'] = (np.array(predictions) >= 0.5).astype(int)
        
        # Compute metrics
        metrics = self._compute_metrics(
            rule_set_id=rule_set_id,
            y_true=self.df['adhesion'].values,
            y_pred=np.array(predictions),
            y_true_binary=self.df['has_snow_binary'].values,
            y_pred_binary=self.df[f'pred_{rule_set_id}_binary'].values,
            y_true_class=self.df['adhesion_class'].values,
            explanations=explanations
        )
        
        # Add timing information
        metrics['timing'] = {
            'initialization_sec': init_time,
            'total_inference_sec': sum(inference_times),
            'avg_inference_ms': np.mean(inference_times) * 1000,
            'std_inference_ms': np.std(inference_times) * 1000,
            'samples_per_sec': len(self.df) / sum(inference_times)
        }
        
        # Store results
        self.results[rule_set_id] = metrics
        self.timing[rule_set_id] = inference_times
        
        print(f"\n✅ Rule Set {rule_set_id} Evaluation Complete")
        print(f"Binary Accuracy: {metrics['binary']['accuracy']:.4f}")
        print(f"MAE: {metrics['regression']['mae']:.4f}")
        print(f"RMSE: {metrics['regression']['rmse']:.4f}")
        print(f"Avg Inference Time: {metrics['timing']['avg_inference_ms']:.2f} ms")
        
        return metrics
    
    def _compute_metrics(self, rule_set_id: str, y_true, y_pred, 
                         y_true_binary, y_pred_binary, y_true_class,
                         explanations: List[Dict]) -> Dict:
        """Compute comprehensive evaluation metrics."""
        
        # Remove NaN predictions
        valid_mask = ~np.isnan(y_pred)
        y_true = y_true[valid_mask]
        y_pred = y_pred[valid_mask]
        y_true_binary = y_true_binary[valid_mask]
        y_pred_binary = y_pred_binary[valid_mask]
        y_true_class = y_true_class[valid_mask]
        
        # Multi-class predictions
        y_pred_class = pd.cut(
            y_pred,
            bins=[-0.01, 0.15, 0.45, 0.75, 0.95, 1.01],
            labels=['none', 'light', 'moderate', 'heavy', 'complete']
        )
        
        metrics = {}
        
        # ===== REGRESSION METRICS =====
        metrics['regression'] = {
            'mae': float(mean_absolute_error(y_true, y_pred)),
            'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
            'mse': float(mean_squared_error(y_true, y_pred)),
            'r2': float(1 - (np.sum((y_true - y_pred)**2) / np.sum((y_true - np.mean(y_true))**2)))
        }
        
        # ===== BINARY CLASSIFICATION METRICS =====
        binary_precision, binary_recall, binary_f1, _ = precision_recall_fscore_support(
            y_true_binary, y_pred_binary, average='binary', zero_division=0
        )
        
        metrics['binary'] = {
            'accuracy': float(accuracy_score(y_true_binary, y_pred_binary)),
            'precision': float(binary_precision),
            'recall': float(binary_recall),
            'f1_score': float(binary_f1),
            'confusion_matrix': confusion_matrix(y_true_binary, y_pred_binary).tolist()
        }
        
        # ===== MULTI-CLASS CLASSIFICATION METRICS =====
        class_labels = ['none', 'light', 'moderate', 'heavy', 'complete']
        multi_precision, multi_recall, multi_f1, support = precision_recall_fscore_support(
            y_true_class, y_pred_class, labels=class_labels, average=None, zero_division=0
        )
        
        metrics['multiclass'] = {
            'accuracy': float(accuracy_score(y_true_class, y_pred_class)),
            'macro_precision': float(np.mean(multi_precision)),
            'macro_recall': float(np.mean(multi_recall)),
            'macro_f1': float(np.mean(multi_f1)),
            'per_class': {
                class_labels[i]: {
                    'precision': float(multi_precision[i]),
                    'recall': float(multi_recall[i]),
                    'f1_score': float(multi_f1[i]),
                    'support': int(support[i])
                }
                for i in range(len(class_labels))
            },
            'confusion_matrix': confusion_matrix(y_true_class, y_pred_class, labels=class_labels).tolist()
        }
        
        # ===== RULE ACTIVATION STATISTICS =====
        if explanations and explanations[0] is not None:
            rule_activations = []
            for expl in explanations:
                if expl and 'rules' in expl:
                    for rule_log in expl['rules']:
                        rule_activations.append({
                            'rule_id': rule_log.get('rule_id', 'unknown'),
                            'activation': rule_log.get('activation', 0.0)
                        })
            
            if rule_activations:
                activation_df = pd.DataFrame(rule_activations)
                rule_stats = activation_df.groupby('rule_id')['activation'].agg([
                    'count', 'mean', 'std', 'min', 'max'
                ]).round(4).to_dict('index')
                
                metrics['rule_statistics'] = rule_stats
        
        return metrics
    
    def benchmark_all(self, fuzzy_system_class, rule_set_ids: List[str] = None):
        """
        Benchmark all rule sets.
        
        Parameters
        ----------
        fuzzy_system_class : class
            FuzzySnowInference class
        rule_set_ids : list, optional
            List of rule set IDs to benchmark. If None, benchmarks all (A-E)
        """
        if rule_set_ids is None:
            rule_set_ids = ['A', 'B', 'C', 'D', 'E']
        
        for rule_set_id in rule_set_ids:
            try:
                self.evaluate_rule_set(rule_set_id, fuzzy_system_class)
            except Exception as e:
                print(f"❌ Error evaluating Rule Set {rule_set_id}: {e}")
                import traceback
                traceback.print_exc()
    
    def generate_comparison_report(self) -> pd.DataFrame:
        """
        Generate comparative summary of all rule sets.
        
        Returns
        -------
        pd.DataFrame
            Comparison table with key metrics for each rule set
        """
        comparison_data = []
        
        for rule_set_id, metrics in self.results.items():
            row = {
                'Rule Set': rule_set_id,
                'Rule Count': metrics.get('rule_count', 'N/A'),
                'Binary Accuracy': metrics['binary']['accuracy'],
                'Binary F1': metrics['binary']['f1_score'],
                'Multi-class Accuracy': metrics['multiclass']['accuracy'],
                'Multi-class F1': metrics['multiclass']['macro_f1'],
                'MAE': metrics['regression']['mae'],
                'RMSE': metrics['regression']['rmse'],
                'R²': metrics['regression']['r2'],
                'Avg Inference (ms)': metrics['timing']['avg_inference_ms'],
                'Samples/sec': metrics['timing']['samples_per_sec']
            }
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('Binary Accuracy', ascending=False)
        
        # Save to CSV
        output_path = self.output_dir / 'rule_set_comparison.csv'
        comparison_df.to_csv(output_path, index=False)
        print(f"\n✅ Comparison report saved to {output_path}")
        
        return comparison_df
    
    def save_detailed_results(self):
        """Save detailed results for each rule set to JSON."""
        import json
        
        for rule_set_id, metrics in self.results.items():
            output_path = self.output_dir / f'benchmark_{rule_set_id}_detailed.json'
            with open(output_path, 'w') as f:
                json.dump(metrics, f, indent=2)
            print(f"Saved detailed results for Rule Set {rule_set_id} to {output_path}")
    
    def save_predictions(self):
        """Save all predictions to CSV."""
        pred_cols = [col for col in self.df.columns if col.startswith('pred_')]
        output_cols = ['adhesion', 'has_snow_binary', 'adhesion_class'] + pred_cols
        
        output_path = self.output_dir / 'rule_set_predictions.csv'
        # Include index (timestamp) in the CSV
        self.df[output_cols].to_csv(output_path, index=True)
        print(f"✅ Predictions saved to {output_path}")


def run_benchmark(data_path: str, output_dir: str = None, rule_set_ids: List[str] = None):
    """
    Convenience function to run complete benchmarking pipeline.
    
    Parameters
    ----------
    data_path : str
        Path to dataset CSV
    output_dir : str, optional
        Output directory for results
    rule_set_ids : list, optional
        Rule sets to benchmark (default: all A-E)
    
    Returns
    -------
    RuleSetBenchmark
        Benchmark object with results
    """
    from models.fuzzy_system import FuzzySnowInference
    
    # Initialize benchmark
    benchmark = RuleSetBenchmark(data_path, output_dir)
    benchmark.prepare_data()
    
    # Run benchmarks
    benchmark.benchmark_all(FuzzySnowInference, rule_set_ids)
    
    # Generate reports
    comparison_df = benchmark.generate_comparison_report()
    print("\n" + "="*70)
    print("BENCHMARK COMPARISON SUMMARY")
    print("="*70)
    print(comparison_df.to_string(index=False))
    
    # Save results
    benchmark.save_detailed_results()
    benchmark.save_predictions()
    
    return benchmark


if __name__ == "__main__":
    # Example usage
    import sys
    
    data_path = sys.argv[1] if len(sys.argv) > 1 else "Data/processed_snow_data.csv"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "Notebooks/eda_outputs"
    
    benchmark = run_benchmark(data_path, output_dir)
    print("\n✅ Benchmarking complete!")
