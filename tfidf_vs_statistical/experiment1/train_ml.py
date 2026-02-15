"""
Experiment 1: Classical ML Model Training
Trains Random Forest and XGBoost with RandomizedSearchCV
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
# RandomizedSearchCV removed - using fixed parameters
import yaml
import logging
import json
import sys

sys.path.append(str(Path(__file__).parent.parent))
from utils.metrics import calculate_all_metrics, save_metrics, print_metrics_summary

logger = logging.getLogger(__name__)


def load_config() -> dict:
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series,
                       X_val: pd.DataFrame, y_val: pd.Series) -> tuple:
    """
    Train Random Forest with fixed parameters (no hyperparameter optimization)
    
    Returns:
        Tuple of (model, params, val_metrics)
    """
    config = load_config()
    rf_config = config['random_forest']
    
    logger.info("\n" + "="*60)
    logger.info("Training Random Forest")
    logger.info("="*60 + "\n")
    
    # Fixed parameters for faster training
    params = {
        'n_estimators': 200,
        'max_depth': 20,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'max_features': 'sqrt',
        'random_state': 42,
        'n_jobs': -1,
        'class_weight': None
    }
    
    logger.info(f"Training with fixed parameters: {params}\n")
    
    # Train model
    rf = RandomForestClassifier(**params)
    rf.fit(X_train, y_train)
    
    logger.info("✓ Training complete")
    
    # Evaluate on validation set
    y_pred = rf.predict(X_val)
    val_metrics = calculate_all_metrics(y_val, y_pred)
    
    print_metrics_summary(val_metrics, "Random Forest - Validation")
    
    return rf, params, val_metrics


def train_xgboost(X_train: pd.DataFrame, y_train: pd.Series,
                 X_val: pd.DataFrame, y_val: pd.Series) -> tuple:
    """
    Train XGBoost with fixed parameters (no hyperparameter optimization)
    
    Returns:
        Tuple of (model, params, val_metrics)
    """
    config = load_config()
    xgb_config = config['xgboost']
    
    logger.info("\n" + "="*60)
    logger.info("Training XGBoost")
    logger.info("="*60 + "\n")
    
    # Fixed parameters for faster training
    params = {
        'n_estimators': 200,
        'max_depth': 7,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'gamma': 0.1,
        'min_child_weight': 3,
        'random_state': 42,
        'objective': 'multi:softmax',
        'num_class': 5,
        'eval_metric': 'mlogloss',
        'use_label_encoder': False
    }
    
    logger.info(f"Training with fixed parameters: {params}\n")
    
    # Train model
    xgb = XGBClassifier(**params)
    xgb.fit(X_train, y_train)
    
    logger.info("✓ Training complete")
    
    # Evaluate on validation set
    y_pred = xgb.predict(X_val)
    val_metrics = calculate_all_metrics(y_val, y_pred)
    
    print_metrics_summary(val_metrics, "XGBoost - Validation")
    
    return xgb, params, val_metrics


def main():
    """Main execution function"""
    logger.info("\n" + "="*60)
    logger.info("Experiment 1: Classical ML Training")
    logger.info("="*60 + "\n")
    
    # Load configuration
    config = load_config()
    exp1_dir = Path(__file__).parent.parent / config['data']['exp1_dir']
    models_dir = Path(__file__).parent.parent / 'models' / 'experiment1'
    results_dir = Path(__file__).parent.parent / 'results' / 'experiment1'
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Load SMOTE-balanced training data
    logger.info("Loading SMOTE-balanced training data...")
    with open(exp1_dir / 'train_smote.pkl', 'rb') as f:
        train_data = pickle.load(f)
    X_train = train_data['X']
    y_train = train_data['y']
    logger.info(f"  ✓ Training set: X={X_train.shape}, y={len(y_train)}")
    
    # Load validation data
    logger.info("Loading validation data...")
    with open(exp1_dir / 'val_tfidf.pkl', 'rb') as f:
        val_data = pickle.load(f)
    X_val = val_data['X']
    y_val = val_data['y']
    logger.info(f"  ✓ Validation set: X={X_val.shape}, y={len(y_val)}")
    
    # Train Random Forest
    rf_model, rf_params, rf_metrics = train_random_forest(X_train, y_train, X_val, y_val)
    
    # Save Random Forest model
    with open(models_dir / 'rf_model.pkl', 'wb') as f:
        pickle.dump(rf_model, f)
    logger.info(f"✓ Random Forest model saved to {models_dir / 'rf_model.pkl'}")
    
    # Train XGBoost
    xgb_model, xgb_params, xgb_metrics = train_xgboost(X_train, y_train, X_val, y_val)
    
    # Save XGBoost model
    with open(models_dir / 'xgb_model.pkl', 'wb') as f:
        pickle.dump(xgb_model, f)
    logger.info(f"✓ XGBoost model saved to {models_dir / 'xgb_model.pkl'}")
    
    # Combine metrics
    all_metrics = {
        'random_forest': {
            'best_params': rf_params,
            'validation_metrics': rf_metrics
        },
        'xgboost': {
            'best_params': xgb_params,
            'validation_metrics': xgb_metrics
        }
    }
    
    # Save metrics
    save_metrics(all_metrics, results_dir / 'metrics_ml.json')
    
    # Summary comparison
    logger.info("\n" + "="*60)
    logger.info("Model Comparison Summary")
    logger.info("="*60 + "\n")
    
    print(f"{'Model':<20} {'Macro F1':>12} {'Weighted F1':>12} {'Cohen Kappa':>12}")
    print("-" * 60)
    print(f"{'Random Forest':<20} {rf_metrics['macro_f1']:>12.4f} "
          f"{rf_metrics['weighted_f1']:>12.4f} {rf_metrics['cohen_kappa']:>12.4f}")
    print(f"{'XGBoost':<20} {xgb_metrics['macro_f1']:>12.4f} "
          f"{xgb_metrics['weighted_f1']:>12.4f} {xgb_metrics['cohen_kappa']:>12.4f}")
    print()
    
    logger.info("\n✅ Experiment 1 ML training complete!\n")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()
