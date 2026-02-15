"""
Utility functions for JIRA Priority Prediction
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from typing import Dict, List, Any
import logging

logger = logging.getLogger(__name__)


def set_random_seed(seed: int = 42):
    """Set random seed for reproducibility"""
    np.random.seed(seed)
    import random
    random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_json(data: Dict, filepath: Path):
    """Save dictionary to JSON file"""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info(f"✓ Saved JSON: {filepath}")


def load_json(filepath: Path) -> Dict:
    """Load JSON file"""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    logger.info(f"✓ Loaded JSON: {filepath}")
    return data


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str = "Confusion Matrix",
    save_path: Path = None,
    figsize: tuple = (10, 8)
):
    """
    Plot confusion matrix with annotations
    
    Args:
        cm: Confusion matrix array
        class_names: List of class names
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    plt.figure(figsize=figsize)
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Create heatmap
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Proportion'}
    )
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"✓ Saved plot: {save_path}")
    
    plt.close()


def plot_class_distribution(
    y: pd.Series,
    title: str = "Class Distribution",
    save_path: Path = None,
    figsize: tuple = (10, 6)
):
    """
    Plot class distribution bar chart
    
    Args:
        y: Target variable series
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    plt.figure(figsize=figsize)
    
    counts = y.value_counts().sort_index()
    percentages = (counts / len(y) * 100).round(1)
    
    ax = counts.plot(kind='bar', color='steelblue', alpha=0.8)
    
    # Add percentage labels on bars
    for i, (count, pct) in enumerate(zip(counts, percentages)):
        ax.text(i, count, f'{count:,}\n({pct}%)', 
                ha='center', va='bottom', fontsize=10)
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Priority Class', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.xticks(rotation=45)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"✓ Saved plot: {save_path}")
    
    plt.close()


def calculate_critical_miss_rate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    critical_classes: List[int] = [3, 4]  # Critical, Blocker
) -> float:
    """
    Calculate Critical Miss Rate: proportion of critical issues misclassified
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        critical_classes: List of critical class indices
        
    Returns:
        Critical miss rate (0-1)
    """
    critical_mask = np.isin(y_true, critical_classes)
    n_critical = critical_mask.sum()
    
    if n_critical == 0:
        return 0.0
    
    critical_correct = (y_true[critical_mask] == y_pred[critical_mask]).sum()
    critical_miss_rate = 1 - (critical_correct / n_critical)
    
    return critical_miss_rate


def print_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str]
):
    """
    Print detailed classification report
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
    """
    from sklearn.metrics import classification_report, cohen_kappa_score
    
    print("\n" + "=" * 80)
    print("CLASSIFICATION REPORT")
    print("=" * 80)
    
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # Cohen's Kappa
    kappa = cohen_kappa_score(y_true, y_pred)
    print(f"\nCohen's Kappa: {kappa:.4f}")
    
    # Critical Miss Rate
    cmr = calculate_critical_miss_rate(y_true, y_pred)
    print(f"Critical Miss Rate: {cmr:.4f} ({cmr*100:.2f}%)")
    
    print("=" * 80)


def create_experiment_dir(base_dir: Path, experiment_name: str) -> Path:
    """
    Create experiment directory with timestamp
    
    Args:
        base_dir: Base experiments directory
        experiment_name: Name of experiment
        
    Returns:
        Path to created experiment directory
    """
    from datetime import datetime
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = base_dir / f"{experiment_name}_{timestamp}"
    
    # Create subdirectories
    (exp_dir / "logs").mkdir(parents=True, exist_ok=True)
    (exp_dir / "models").mkdir(parents=True, exist_ok=True)
    (exp_dir / "plots").mkdir(parents=True, exist_ok=True)
    
    logger.info(f"✓ Created experiment directory: {exp_dir}")
    
    return exp_dir


def log_metrics(metrics: Dict[str, float], filepath: Path):
    """
    Log metrics to JSON file
    
    Args:
        metrics: Dictionary of metrics
        filepath: Path to save metrics
    """
    save_json(metrics, filepath)
    
    # Also print to console
    print("\n" + "=" * 80)
    print("METRICS")
    print("=" * 80)
    for metric, value in metrics.items():
        print(f"{metric:30s} : {value:.4f}")
    print("=" * 80)
