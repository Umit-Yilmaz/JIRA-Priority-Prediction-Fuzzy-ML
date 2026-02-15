"""
Visualization Utilities
Creates plots and charts for model evaluation and data exploration
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from typing import List, Optional
import yaml


def load_config() -> dict:
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], 
                          title: str = "Confusion Matrix", 
                          save_path: Optional[str] = None) -> None:
    """
    Plot confusion matrix as heatmap
    
    Args:
        cm: Confusion matrix array
        class_names: List of class names
        title: Plot title
        save_path: Path to save figure (optional)
    """
    config = load_config()
    
    plt.figure(figsize=config['visualization']['figsize'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=config['visualization']['dpi'], 
                   bbox_inches='tight')
        print(f"✓ Confusion matrix saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_class_distribution(y: np.ndarray, class_names: List[str], 
                            title: str = "Class Distribution",
                            save_path: Optional[str] = None) -> None:
    """
    Plot class distribution as bar chart
    
    Args:
        y: Target labels array
        class_names: List of class names
        title: Plot title
        save_path: Path to save figure (optional)
    """
    config = load_config()
    
    unique, counts = np.unique(y, return_counts=True)
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar([class_names[i] for i in unique], counts, 
                   color=sns.color_palette(config['visualization']['color_palette'], len(unique)))
    
    # Add count labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height):,}',
                ha='center', va='bottom', fontsize=10)
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Priority Class', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=config['visualization']['dpi'], 
                   bbox_inches='tight')
        print(f"✓ Class distribution plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_feature_importance(importances: np.ndarray, feature_names: List[str],
                            title: str = "Feature Importance",
                            top_n: int = 20,
                            save_path: Optional[str] = None) -> None:
    """
    Plot feature importance for tree-based models
    
    Args:
        importances: Feature importance values
        feature_names: List of feature names
        title: Plot title
        top_n: Number of top features to display
        save_path: Path to save figure (optional)
    """
    config = load_config()
    
    # Sort by importance
    indices = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(top_importances)), top_importances, 
            color=sns.color_palette(config['visualization']['color_palette'], 1)[0])
    plt.yticks(range(len(top_importances)), top_features)
    plt.xlabel('Importance', fontsize=12)
    plt.title(f"{title} (Top {top_n})", fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=config['visualization']['dpi'], 
                   bbox_inches='tight')
        print(f"✓ Feature importance plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_metrics_comparison(metrics_dict: dict, metric_name: str = "macro_f1",
                           title: Optional[str] = None,
                           save_path: Optional[str] = None) -> None:
    """
    Compare metrics across multiple models
    
    Args:
        metrics_dict: Dictionary {model_name: metrics}
        metric_name: Metric to compare
        title: Plot title
        save_path: Path to save figure (optional)
    """
    config = load_config()
    
    model_names = list(metrics_dict.keys())
    values = [metrics_dict[name][metric_name] for name in model_names]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(model_names, values, 
                  color=sns.color_palette(config['visualization']['color_palette'], len(model_names)))
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontsize=10)
    
    if title is None:
        title = f"{metric_name.replace('_', ' ').title()} Comparison"
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel(metric_name.replace('_', ' ').title(), fontsize=12)
    plt.xlabel('Model', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1.0)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=config['visualization']['dpi'], 
                   bbox_inches='tight')
        print(f"✓ Metrics comparison plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()
