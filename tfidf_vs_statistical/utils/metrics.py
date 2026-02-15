"""
Evaluation Metrics Utilities
Calculates and saves model evaluation metrics
"""

import json
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    cohen_kappa_score,
    classification_report,
    confusion_matrix
)
from typing import Dict, Any
import yaml


def load_config() -> dict:
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def calculate_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """
    Calculate comprehensive evaluation metrics
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Dictionary containing all metrics
    """
    config = load_config()
    priority_map = config['priority_encoding']
    class_names = sorted(priority_map.keys(), key=lambda x: priority_map[x])
    
    metrics = {
        # Primary metrics
        'macro_f1': float(f1_score(y_true, y_pred, average='macro')),
        'weighted_f1': float(f1_score(y_true, y_pred, average='weighted')),
        'cohen_kappa': float(cohen_kappa_score(y_true, y_pred)),
        
        # Secondary metrics
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_precision': float(precision_score(y_true, y_pred, average='macro')),
        'macro_recall': float(recall_score(y_true, y_pred, average='macro')),
        'weighted_precision': float(precision_score(y_true, y_pred, average='weighted')),
        'weighted_recall': float(recall_score(y_true, y_pred, average='weighted')),
        
        # Per-class metrics
        'per_class_metrics': {}
    }
    
    # Calculate per-class precision, recall, F1
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    for idx, class_name in enumerate(class_names):
        metrics['per_class_metrics'][class_name] = {
            'precision': float(precision_per_class[idx]),
            'recall': float(recall_per_class[idx]),
            'f1_score': float(f1_per_class[idx])
        }
    
    # Add confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = cm.tolist()
    
    # Classification report as dict
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    metrics['classification_report'] = report
    
    return metrics


def save_metrics(metrics: Dict[str, Any], filepath: str) -> None:
    """
    Save metrics to JSON file
    
    Args:
        metrics: Dictionary of metrics
        filepath: Path to save JSON file
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Metrics saved to {filepath}")


def print_metrics_summary(metrics: Dict[str, Any], model_name: str = "") -> None:
    """
    Pretty print metrics summary
    
    Args:
        metrics: Dictionary of metrics
        model_name: Name of the model (optional)
    """
    if model_name:
        print(f"\n{'='*60}")
        print(f"  {model_name} - Metrics Summary")
        print(f"{'='*60}")
    
    print(f"\n📊 Primary Metrics:")
    print(f"  • Macro F1:      {metrics['macro_f1']:.4f}")
    print(f"  • Weighted F1:   {metrics['weighted_f1']:.4f}")
    print(f"  • Cohen's Kappa: {metrics['cohen_kappa']:.4f}")
    
    print(f"\n📈 Secondary Metrics:")
    print(f"  • Accuracy:         {metrics['accuracy']:.4f}")
    print(f"  • Macro Precision:  {metrics['macro_precision']:.4f}")
    print(f"  • Macro Recall:     {metrics['macro_recall']:.4f}")
    
    print(f"\n🎯 Per-Class F1 Scores:")
    for class_name, class_metrics in metrics['per_class_metrics'].items():
        print(f"  • {class_name:12s}: {class_metrics['f1_score']:.4f}")
    
    print()


def compare_metrics(metrics1: Dict[str, Any], metrics2: Dict[str, Any], 
                   name1: str = "Model 1", name2: str = "Model 2") -> None:
    """
    Compare metrics between two models
    
    Args:
        metrics1: First model's metrics
        metrics2: Second model's metrics
        name1: Name of first model
        name2: Name of second model
    """
    print(f"\n{'='*70}")
    print(f"  Model Comparison: {name1} vs {name2}")
    print(f"{'='*70}")
    print(f"\n{'Metric':<25} {name1:>20} {name2:>20}")
    print(f"{'-'*70}")
    
    # Primary metrics
    for metric_name in ['macro_f1', 'weighted_f1', 'cohen_kappa']:
        val1 = metrics1[metric_name]
        val2 = metrics2[metric_name]
        diff = val2 - val1
        diff_str = f"{diff:+.4f}"
        print(f"{metric_name:<25} {val1:>20.4f} {val2:>20.4f} ({diff_str})")
    
    print()
