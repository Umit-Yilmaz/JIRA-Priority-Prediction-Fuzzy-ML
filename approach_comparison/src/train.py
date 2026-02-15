"""
Training Pipeline for JIRA Priority Prediction
LazyPredict baselines and model training
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import sys
import joblib
from typing import Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(str(Path(__file__).parent))
from config import (
    TRAIN_CSV_PATH, VAL_CSV_PATH, TEST_CSV_PATH,
    TRAIN_EMBEDDINGS_PATH, VAL_EMBEDDINGS_PATH, TEST_EMBEDDINGS_PATH,
    MODELS_DIR, RANDOM_SEED,
    setup_logging
)
from utils import set_random_seed

logger = setup_logging()
set_random_seed(RANDOM_SEED)


def load_data_and_embeddings() -> Tuple:
    """
    Load datasets and embeddings
    
    Returns:
        Tuple of (train_df, val_df, test_df, train_X, val_X, test_X, train_y, val_y, test_y)
    """
    logger.info("\n" + "=" * 80)
    logger.info("LOADING DATA AND EMBEDDINGS")
    logger.info("=" * 80)
    
    # Load datasets
    logger.info("\nLoading datasets...")
    train_df = pd.read_csv(TRAIN_CSV_PATH)
    val_df = pd.read_csv(VAL_CSV_PATH)
    test_df = pd.read_csv(TEST_CSV_PATH)
    
    logger.info(f"  Train: {len(train_df):,} samples")
    logger.info(f"  Val:   {len(val_df):,} samples")
    logger.info(f"  Test:  {len(test_df):,} samples")
    
    # Load embeddings
    logger.info("\nLoading embeddings...")
    train_X = np.load(TRAIN_EMBEDDINGS_PATH)
    val_X = np.load(VAL_EMBEDDINGS_PATH)
    test_X = np.load(TEST_EMBEDDINGS_PATH)
    
    logger.info(f"  Train: {train_X.shape}")
    logger.info(f"  Val:   {val_X.shape}")
    logger.info(f"  Test:  {test_X.shape}")
    
    # Extract labels
    logger.info("\nExtracting labels...")
    train_y = train_df['PRIORITY_ENCODED'].values
    val_y = val_df['PRIORITY_ENCODED'].values
    test_y = test_df['PRIORITY_ENCODED'].values
    
    logger.info(f"  Train labels: {len(train_y):,}")
    logger.info(f"  Val labels:   {len(val_y):,}")
    logger.info(f"  Test labels:  {len(test_y):,}")
    
    # Check for NaN in labels
    if np.isnan(train_y).any() or np.isnan(val_y).any() or np.isnan(test_y).any():
        logger.error("✗ NaN values found in labels!")
        raise ValueError("NaN values in labels")
    
    logger.info("\n✓ Data and embeddings loaded successfully")
    
    return train_df, val_df, test_df, train_X, val_X, test_X, train_y, val_y, test_y


def run_lazypredict(X_train: np.ndarray, X_test: np.ndarray, y_train: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
    """
    Run LazyPredict to test multiple classifiers
    
    Args:
        X_train: Training embeddings
        X_test: Test embeddings (use validation set for quick testing)
        y_train: Training labels
        y_test: Test labels
        
    Returns:
        DataFrame with model results
    """
    logger.info("\n" + "=" * 80)
    logger.info("LAZYPREDICT - AUTOMATED MODEL TESTING")
    logger.info("=" * 80)
    
    try:
        from lazypredict.Supervised import LazyClassifier
        
        logger.info("\nInitializing LazyPredict...")
        logger.info(f"  Training samples: {len(X_train):,}")
        logger.info(f"  Test samples: {len(X_test):,}")
        logger.info(f"  Features: {X_train.shape[1]}")
        logger.info(f"  Classes: {len(np.unique(y_train))}")
        
        logger.info("\nRunning LazyPredict (this may take 5-10 minutes)...")
        
        clf = LazyClassifier(verbose=0, ignore_warnings=True, custom_metric=None)
        models, predictions = clf.fit(X_train, X_test, y_train, y_test)
        
        logger.info("\n✓ LazyPredict completed!")
        logger.info(f"\nTested {len(models)} models")
        
        # Display top 10 models
        logger.info("\n" + "=" * 80)
        logger.info("TOP 10 MODELS BY ACCURACY")
        logger.info("=" * 80)
        
        top_models = models.sort_values('Accuracy', ascending=False).head(10)
        
        for idx, (model_name, row) in enumerate(top_models.iterrows(), 1):
            logger.info(f"\n{idx}. {model_name}")
            logger.info(f"   Accuracy: {row['Accuracy']:.4f}")
            logger.info(f"   F1 Score: {row.get('F1 Score', 'N/A')}")
            logger.info(f"   Time: {row['Time Taken']:.2f}s")
        
        # Save results
        results_path = MODELS_DIR / "lazypredict_results.csv"
        models.to_csv(results_path)
        logger.info(f"\n✓ Results saved to: {results_path}")
        
        return models
        
    except ImportError:
        logger.error("✗ LazyPredict not installed!")
        logger.info("Installing LazyPredict...")
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "lazypredict"], check=True)
        logger.info("✓ LazyPredict installed. Please run again.")
        return None
    except Exception as e:
        logger.error(f"✗ Error running LazyPredict: {e}")
        raise


def train_top_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    top_model_names: list
) -> Dict:
    """
    Train top models with hyperparameter tuning
    
    Args:
        X_train: Training embeddings
        y_train: Training labels
        X_val: Validation embeddings
        y_val: Validation labels
        top_model_names: List of top model names from LazyPredict
        
    Returns:
        Dictionary of trained models
    """
    from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.model_selection import GridSearchCV
    
    logger.info("\n" + "=" * 80)
    logger.info("TRAINING TOP MODELS WITH HYPERPARAMETER TUNING")
    logger.info("=" * 80)
    
    trained_models = {}
    
    # Define model configurations
    model_configs = {
        'RandomForestClassifier': {
            'model': RandomForestClassifier(random_state=RANDOM_SEED),
            'params': {
                'n_estimators': [100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5]
            }
        },
        'ExtraTreesClassifier': {
            'model': ExtraTreesClassifier(random_state=RANDOM_SEED),
            'params': {
                'n_estimators': [100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5]
            }
        },
        'LogisticRegression': {
            'model': LogisticRegression(random_state=RANDOM_SEED, max_iter=1000),
            'params': {
                'C': [0.1, 1.0, 10.0],
                'penalty': ['l2']
            }
        }
    }
    
    for model_name in top_model_names[:3]:  # Top 3 models
        if model_name in model_configs:
            logger.info(f"\n{'='*60}")
            logger.info(f"Training: {model_name}")
            logger.info(f"{'='*60}")
            
            config = model_configs[model_name]
            
            # Grid search
            logger.info("Running GridSearchCV...")
            grid_search = GridSearchCV(
                config['model'],
                config['params'],
                cv=3,
                scoring='f1_weighted',
                n_jobs=-1,
                verbose=1
            )
            
            grid_search.fit(X_train, y_train)
            
            logger.info(f"✓ Best parameters: {grid_search.best_params_}")
            logger.info(f"✓ Best CV score: {grid_search.best_score_:.4f}")
            
            # Evaluate on validation set
            val_score = grid_search.score(X_val, y_val)
            logger.info(f"✓ Validation score: {val_score:.4f}")
            
            # Save model
            model_path = MODELS_DIR / f"{model_name}_best.pkl"
            joblib.dump(grid_search.best_estimator_, model_path)
            logger.info(f"✓ Model saved: {model_path}")
            
            trained_models[model_name] = grid_search.best_estimator_
    
    logger.info(f"\n✓ Trained {len(trained_models)} models")
    
    return trained_models


def main():
    """
    Main training pipeline
    """
    logger.info("\n" + "=" * 80)
    logger.info("TRAINING PIPELINE")
    logger.info("=" * 80)
    
    # Load data
    train_df, val_df, test_df, train_X, val_X, test_X, train_y, val_y, test_y = load_data_and_embeddings()
    
    # Run LazyPredict on validation set (faster than test set)
    logger.info("\nRunning LazyPredict on validation set for quick testing...")
    lazypredict_results = run_lazypredict(train_X, val_X, train_y, val_y)
    
    if lazypredict_results is not None:
        # Get top 3 model names
        top_models = lazypredict_results.sort_values('Accuracy', ascending=False).head(3)
        top_model_names = top_models.index.tolist()
        
        logger.info(f"\nTop 3 models selected: {top_model_names}")
        
        # Train top models with hyperparameter tuning
        trained_models = train_top_models(train_X, train_y, val_X, val_y, top_model_names)
        
        logger.info("\n" + "=" * 80)
        logger.info("TRAINING PIPELINE COMPLETE")
        logger.info("=" * 80)
        
        return trained_models, lazypredict_results
    else:
        logger.warning("LazyPredict not available, skipping...")
        return None, None


if __name__ == "__main__":
    models, results = main()
