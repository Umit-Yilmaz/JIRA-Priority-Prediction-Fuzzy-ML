"""
Ablation Study: URGENCY and IMPACT Impact Analysis
Compares models with and without URGENCY/IMPACT features
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
import yaml
import logging
import json
import sys

sys.path.append(str(Path(__file__).parent.parent))
from utils.metrics import calculate_all_metrics, save_metrics, print_metrics_summary, compare_metrics

logger = logging.getLogger(__name__)


def load_config() -> dict:
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def train_model_without_urgency_impact(model_type: str, X_train: pd.DataFrame, y_train: pd.Series,
                                      X_val: pd.DataFrame, y_val: pd.Series) -> tuple:
    """
    Train model without URGENCY and IMPACT features
    
    Args:
        model_type: 'rf' or 'xgb'
        X_train, y_train: Training data
        X_val, y_val: Validation data
        
    Returns:
        Tuple of (model, metrics)
    """
    config = load_config()
    
    # Remove URGENCY/IMPACT related features
    exclude_cols = ['URGENCY_ENCODED', 'IMPACT_ENCODED', 'has_urgency', 'has_impact']
    X_train_ablated = X_train.drop(columns=exclude_cols, errors='ignore')
    X_val_ablated = X_val.drop(columns=exclude_cols, errors='ignore')
    
    logger.info(f"\n  Features: {X_train.shape[1]} → {X_train_ablated.shape[1]} (removed URGENCY/IMPACT)")
    
    if model_type == 'rf':
        model_config = config['random_forest']
        model = RandomForestClassifier(**model_config['final_params'])
        param_distributions = model_config['param_distributions']
        search_config = model_config['randomized_search']
    else:  # xgb
        model_config = config['xgboost']
        model = XGBClassifier(**model_config['final_params'])
        param_distributions = model_config['param_distributions']
        search_config = model_config['randomized_search']
    
    # Randomized search
    random_search = RandomizedSearchCV(
        model,
        param_distributions=param_distributions,
        n_iter=search_config['n_iter'],
        cv=search_config['cv'],
        scoring=search_config['scoring'],
        n_jobs=search_config['n_jobs'],
        random_state=search_config['random_state'],
        verbose=0
    )
    
    random_search.fit(X_train_ablated, y_train)
    best_model = random_search.best_estimator_
    
    # Evaluate
    y_pred = best_model.predict(X_val_ablated)
    metrics = calculate_all_metrics(y_val, y_pred)
    
    return best_model, metrics


def main():
    """Main execution function"""
    logger.info("\n" + "="*60)
    logger.info("Ablation Study: URGENCY and IMPACT Impact")
    logger.info("="*60 + "\n")
    
    config = load_config()
    exp2_dir = Path(__file__).parent.parent / config['data']['exp2_dir']
    results_dir = Path(__file__).parent.parent / 'results' / 'ablation'
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Load Experiment 2 data (statistical features)
    logger.info("Loading Experiment 2 data...")
    with open(exp2_dir / 'train_smote.pkl', 'rb') as f:
        train_data = pickle.load(f)
    with open(exp2_dir / 'val_statfeat.pkl', 'rb') as f:
        val_data = pickle.load(f)
    
    X_train = train_data['X']
    y_train = train_data['y']
    X_val = val_data['X']
    y_val = val_data['y']
    
    logger.info(f"  ✓ Training: X={X_train.shape}, y={len(y_train)}")
    logger.info(f"  ✓ Validation: X={X_val.shape}, y={len(y_val)}")
    
    # Load baseline metrics (with URGENCY/IMPACT)
    logger.info("\nLoading baseline metrics (with URGENCY/IMPACT)...")
    with open(Path(__file__).parent.parent / 'results' / 'experiment2' / 'metrics_ml.json', 'r') as f:
        baseline_metrics = json.load(f)
    
    rf_baseline = baseline_metrics['random_forest']['validation_metrics']
    xgb_baseline = baseline_metrics['xgboost']['validation_metrics']
    
    # Train models without URGENCY/IMPACT
    logger.info("\n" + "="*60)
    logger.info("Training Random Forest WITHOUT URGENCY/IMPACT")
    logger.info("="*60)
    rf_ablated, rf_ablated_metrics = train_model_without_urgency_impact('rf', X_train, y_train, X_val, y_val)
    print_metrics_summary(rf_ablated_metrics, "Random Forest (No URGENCY/IMPACT)")
    
    logger.info("\n" + "="*60)
    logger.info("Training XGBoost WITHOUT URGENCY/IMPACT")
    logger.info("="*60)
    xgb_ablated, xgb_ablated_metrics = train_model_without_urgency_impact('xgb', X_train, y_train, X_val, y_val)
    print_metrics_summary(xgb_ablated_metrics, "XGBoost (No URGENCY/IMPACT)")
    
    # Compare results
    logger.info("\n" + "="*60)
    logger.info("Ablation Study Results")
    logger.info("="*60 + "\n")
    
    compare_metrics(rf_ablated_metrics, rf_baseline, "RF (No URGENCY/IMPACT)", "RF (With URGENCY/IMPACT)")
    compare_metrics(xgb_ablated_metrics, xgb_baseline, "XGBoost (No URGENCY/IMPACT)", "XGBoost (With URGENCY/IMPACT)")
    
    # Save ablation results
    ablation_results = {
        'random_forest': {
            'with_urgency_impact': rf_baseline,
            'without_urgency_impact': rf_ablated_metrics,
            'delta': {
                'macro_f1': rf_baseline['macro_f1'] - rf_ablated_metrics['macro_f1'],
                'weighted_f1': rf_baseline['weighted_f1'] - rf_ablated_metrics['weighted_f1'],
                'cohen_kappa': rf_baseline['cohen_kappa'] - rf_ablated_metrics['cohen_kappa']
            }
        },
        'xgboost': {
            'with_urgency_impact': xgb_baseline,
            'without_urgency_impact': xgb_ablated_metrics,
            'delta': {
                'macro_f1': xgb_baseline['macro_f1'] - xgb_ablated_metrics['macro_f1'],
                'weighted_f1': xgb_baseline['weighted_f1'] - xgb_ablated_metrics['weighted_f1'],
                'cohen_kappa': xgb_baseline['cohen_kappa'] - xgb_ablated_metrics['cohen_kappa']
            }
        }
    }
    
    save_metrics(ablation_results, results_dir / 'urgency_impact_comparison.json')
    
    # Summary table
    logger.info("\n" + "="*60)
    logger.info("Summary: Impact of URGENCY and IMPACT Features")
    logger.info("="*60 + "\n")
    
    print(f"{'Model':<15} {'With':>12} {'Without':>12} {'Delta':>12}")
    print("-" * 60)
    print(f"{'RF Macro F1':<15} {rf_baseline['macro_f1']:>12.4f} {rf_ablated_metrics['macro_f1']:>12.4f} "
          f"{ablation_results['random_forest']['delta']['macro_f1']:>12.4f}")
    print(f"{'XGB Macro F1':<15} {xgb_baseline['macro_f1']:>12.4f} {xgb_ablated_metrics['macro_f1']:>12.4f} "
          f"{ablation_results['xgboost']['delta']['macro_f1']:>12.4f}")
    print()
    
    logger.info("\n✅ Ablation study complete!\n")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()
