"""
Evaluation Module for JIRA Priority Prediction
Calculate metrics and generate comparison reports
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import sys
import json
from typing import Dict, List
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.append(str(Path(__file__).parent))
from config import (
    TEST_CSV_PATH, TEST_EMBEDDINGS_PATH,
    PLOTS_DIR, EXPERIMENTS_DIR,
    setup_logging
)
from utils import (
    plot_confusion_matrix,
    calculate_critical_miss_rate,
    print_classification_report,
    save_json
)

logger = setup_logging()


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, model_name: str) -> Dict:
    """
    Evaluate a single model
    
    Args:
        model: Trained model
        X_test: Test embeddings
        y_test: Test labels
        model_name: Name of the model
        
    Returns:
        Dictionary of metrics
    """
    from sklearn.metrics import (
        accuracy_score, f1_score, precision_score, recall_score,
        cohen_kappa_score, confusion_matrix
    )
    
    logger.info(f"\n{'='*80}")
    logger.info(f"EVALUATING: {model_name}")
    logger.info(f"{'='*80}")
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    metrics = {
        'model_name': model_name,
        'accuracy': accuracy_score(y_test, y_pred),
        'f1_macro': f1_score(y_test, y_pred, average='macro'),
        'f1_weighted': f1_score(y_test, y_pred, average='weighted'),
        'precision_macro': precision_score(y_test, y_pred, average='macro', zero_division=0),
        'recall_macro': recall_score(y_test, y_pred, average='macro', zero_division=0),
        'cohen_kappa': cohen_kappa_score(y_test, y_pred),
        'critical_miss_rate': calculate_critical_miss_rate(y_test, y_pred)
    }
    
    # Log metrics
    logger.info(f"\nMetrics:")
    for metric, value in metrics.items():
        if metric != 'model_name':
            logger.info(f"  {metric:20s}: {value:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Plot confusion matrix
    class_names = ['Trivial', 'Minor', 'Major', 'Critical', 'Blocker']
    plot_path = PLOTS_DIR / f"confusion_matrix_{model_name.replace(' ', '_')}.png"
    plot_confusion_matrix(cm, class_names, f"Confusion Matrix - {model_name}", plot_path)
    
    # Print detailed classification report
    print_classification_report(y_test, y_pred, class_names)
    
    return metrics


def compare_models(all_metrics: List[Dict]) -> pd.DataFrame:
    """
    Compare all models
    
    Args:
        all_metrics: List of metric dictionaries
        
    Returns:
        DataFrame with comparison
    """
    logger.info("\n" + "=" * 80)
    logger.info("MODEL COMPARISON")
    logger.info("=" * 80)
    
    df = pd.DataFrame(all_metrics)
    df = df.sort_values('accuracy', ascending=False)
    
    logger.info("\n" + df.to_string(index=False))
    
    # Save comparison
    comparison_path = EXPERIMENTS_DIR / "model_comparison.csv"
    df.to_csv(comparison_path, index=False)
    logger.info(f"\n✓ Comparison saved: {comparison_path}")
    
    # Create comparison plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    metrics_to_plot = ['accuracy', 'f1_weighted', 'cohen_kappa', 'critical_miss_rate']
    titles = ['Accuracy', 'F1-Score (Weighted)', 'Cohen\'s Kappa', 'Critical Miss Rate']
    
    for ax, metric, title in zip(axes.flat, metrics_to_plot, titles):
        df_sorted = df.sort_values(metric, ascending=(metric == 'critical_miss_rate'))
        
        ax.barh(df_sorted['model_name'], df_sorted[metric], color='steelblue', alpha=0.8)
        ax.set_xlabel(title, fontsize=12)
        ax.set_title(f'{title} Comparison', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(df_sorted[metric]):
            ax.text(v, i, f' {v:.3f}', va='center', fontsize=10)
    
    plt.tight_layout()
    plot_path = PLOTS_DIR / "model_comparison.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"✓ Comparison plot saved: {plot_path}")
    
    return df


def main():
    """
    Main evaluation pipeline
    """
    logger.info("\n" + "=" * 80)
    logger.info("EVALUATION PIPELINE")
    logger.info("=" * 80)
    
    # Load test data
    logger.info("\nLoading test data...")
    test_df = pd.read_csv(TEST_CSV_PATH)
    X_test = np.load(TEST_EMBEDDINGS_PATH)
    y_test = test_df['PRIORITY_ENCODED'].values
    
    logger.info(f"  Test samples: {len(X_test):,}")
    logger.info(f"  Features: {X_test.shape[1]}")
    
    # Load trained models
    logger.info("\nLoading trained models...")
    from pathlib import Path
    import joblib
    
    model_files = list(Path(MODELS_DIR).glob("*_best.pkl"))
    
    if not model_files:
        logger.warning("No trained models found! Run train.py first.")
        return
    
    all_metrics = []
    
    for model_path in model_files:
        model_name = model_path.stem.replace('_best', '')
        logger.info(f"\nLoading: {model_name}")
        
        model = joblib.load(model_path)
        metrics = evaluate_model(model, X_test, y_test, model_name)
        all_metrics.append(metrics)
    
    # Compare models
    if all_metrics:
        comparison_df = compare_models(all_metrics)
        
        # Save all metrics
        metrics_path = EXPERIMENTS_DIR / "all_metrics.json"
        save_json(all_metrics, metrics_path)
        
        logger.info("\n" + "=" * 80)
        logger.info("EVALUATION COMPLETE")
        logger.info("=" * 80)
        
        # Print best model
        best_model = comparison_df.iloc[0]
        logger.info(f"\n🏆 Best Model: {best_model['model_name']}")
        logger.info(f"   Accuracy: {best_model['accuracy']:.4f}")
        logger.info(f"   F1-Weighted: {best_model['f1_weighted']:.4f}")
        logger.info(f"   Critical Miss Rate: {best_model['critical_miss_rate']:.4f}")
        
        return comparison_df
    else:
        logger.warning("No models evaluated")
        return None


if __name__ == "__main__":
    results = main()
