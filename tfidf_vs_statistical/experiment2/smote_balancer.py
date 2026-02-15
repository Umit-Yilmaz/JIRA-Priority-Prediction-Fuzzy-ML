"""
Experiment 2: SMOTE Balancer
Applies SMOTE to statistical features training data
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from imblearn.over_sampling import SMOTE
import yaml
import logging

logger = logging.getLogger(__name__)


def load_config() -> dict:
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def apply_smote(X_train: pd.DataFrame, y_train: pd.Series) -> tuple:
    """
    Apply SMOTE to balance training data
    
    Args:
        X_train: Training features
        y_train: Training target
        
    Returns:
        Tuple of (X_resampled, y_resampled)
    """
    config = load_config()
    smote_config = config['smote']
    
    logger.info("\n" + "="*60)
    logger.info("Applying SMOTE to Training Data (Experiment 2)")
    logger.info("="*60 + "\n")
    
    # Class distribution before SMOTE
    logger.info("Class distribution BEFORE SMOTE:")
    dist_before = y_train.value_counts().sort_index()
    for class_label, count in dist_before.items():
        priority_name = [k for k, v in config['priority_encoding'].items() if v == class_label][0]
        logger.info(f"  {priority_name:12s} ({class_label}): {count:,}")
    
    # Apply SMOTE
    smote = SMOTE(
        sampling_strategy=smote_config['sampling_strategy'],
        k_neighbors=smote_config['k_neighbors'],
        random_state=smote_config['random_state']
    )
    
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    
    # Convert back to DataFrame/Series
    X_resampled = pd.DataFrame(X_resampled, columns=X_train.columns)
    y_resampled = pd.Series(y_resampled, name=y_train.name)
    
    # Class distribution after SMOTE
    logger.info("\nClass distribution AFTER SMOTE:")
    dist_after = y_resampled.value_counts().sort_index()
    for class_label, count in dist_after.items():
        priority_name = [k for k, v in config['priority_encoding'].items() if v == class_label][0]
        change = count - dist_before.get(class_label, 0)
        logger.info(f"  {priority_name:12s} ({class_label}): {count:,} (+{change:,})")
    
    logger.info(f"\n✓ Training set size: {len(y_train):,} → {len(y_resampled):,}")
    logger.info(f"✓ Synthetic samples created: {len(y_resampled) - len(y_train):,}")
    
    return X_resampled, y_resampled


def main():
    """Main execution function"""
    logger.info("\n" + "="*60)
    logger.info("Experiment 2: SMOTE Application")
    logger.info("="*60 + "\n")
    
    # Load configuration
    config = load_config()
    exp2_dir = Path(__file__).parent.parent / config['data']['exp2_dir']
    
    # Load training data
    logger.info("Loading training data...")
    with open(exp2_dir / 'train_statfeat.pkl', 'rb') as f:
        train_data = pickle.load(f)
    
    X_train = train_data['X']
    y_train = train_data['y']
    
    logger.info(f"  ✓ Original train size: X={X_train.shape}, y={len(y_train)}")
    
    # Apply SMOTE
    X_train_smote, y_train_smote = apply_smote(X_train, y_train)
    
    # Save SMOTE-balanced data
    train_smote_data = {
        'X': X_train_smote,
        'y': y_train_smote,
        'original_size': len(y_train),
        'smote_size': len(y_train_smote)
    }
    
    save_path = exp2_dir / 'train_smote.pkl'
    with open(save_path, 'wb') as f:
        pickle.dump(train_smote_data, f)
    
    logger.info(f"\n✓ SMOTE-balanced training data saved to {save_path}")
    logger.info("\n✅ SMOTE application complete!\n")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()
