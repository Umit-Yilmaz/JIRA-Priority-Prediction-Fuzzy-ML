"""
Experiment 2: Statistical Text Feature Extractor
Extracts 16 statistical features from SUMMARY and DESCRIPTION
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import yaml
import logging
import sys

sys.path.append(str(Path(__file__).parent.parent))
from utils.text_utils import (
    get_word_count, get_char_count, get_unique_word_count,
    contains_digits, get_uppercase_ratio, contains_url,
    get_avg_word_length, get_special_char_count, is_text_empty
)

logger = logging.getLogger(__name__)


def load_config() -> dict:
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def extract_statistical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract 16 statistical text features + 1 empty flag
    
    Args:
        df: DataFrame with SUMMARY and DESCRIPTION columns
        
    Returns:
        DataFrame with 17 statistical features
    """
    logger.info("Extracting statistical text features...")
    
    features = {}
    
    # SUMMARY features (8)
    logger.info("  • Processing SUMMARY features...")
    features['summary_word_count'] = df['SUMMARY'].apply(get_word_count)
    features['summary_char_count'] = df['SUMMARY'].apply(get_char_count)
    features['summary_unique_words'] = df['SUMMARY'].apply(get_unique_word_count)
    features['summary_contains_digits'] = df['SUMMARY'].apply(contains_digits).astype(int)
    features['summary_uppercase_ratio'] = df['SUMMARY'].apply(get_uppercase_ratio)
    features['summary_contains_url'] = df['SUMMARY'].apply(contains_url).astype(int)
    features['summary_avg_word_length'] = df['SUMMARY'].apply(get_avg_word_length)
    features['summary_special_chars'] = df['SUMMARY'].apply(get_special_char_count)
    
    # DESCRIPTION features (8)
    logger.info("  • Processing DESCRIPTION features...")
    features['desc_word_count'] = df['DESCRIPTION'].apply(get_word_count)
    features['desc_char_count'] = df['DESCRIPTION'].apply(get_char_count)
    features['desc_unique_words'] = df['DESCRIPTION'].apply(get_unique_word_count)
    features['desc_contains_digits'] = df['DESCRIPTION'].apply(contains_digits).astype(int)
    features['desc_uppercase_ratio'] = df['DESCRIPTION'].apply(get_uppercase_ratio)
    features['desc_contains_url'] = df['DESCRIPTION'].apply(contains_url).astype(int)
    features['desc_avg_word_length'] = df['DESCRIPTION'].apply(get_avg_word_length)
    features['desc_special_chars'] = df['DESCRIPTION'].apply(get_special_char_count)
    
    # Additional flag (1)
    features['is_description_empty'] = df['DESCRIPTION'].apply(is_text_empty).astype(int)
    
    features_df = pd.DataFrame(features, index=df.index)
    
    logger.info(f"  ✓ Extracted {len(features_df.columns)} statistical features")
    logger.info(f"    - SUMMARY: 8 features")
    logger.info(f"    - DESCRIPTION: 8 features")
    logger.info(f"    - Additional: 1 feature (is_description_empty)")
    
    return features_df


def main():
    """Main execution function"""
    logger.info("\n" + "="*60)
    logger.info("Experiment 2: Statistical Feature Extraction")
    logger.info("="*60 + "\n")
    
    # Load configuration
    config = load_config()
    processed_dir = Path(__file__).parent.parent / config['data']['processed_dir']
    splits_dir = Path(__file__).parent.parent / config['data']['splits_dir']
    exp2_dir = Path(__file__).parent.parent / config['data']['exp2_dir']
    exp2_dir.mkdir(parents=True, exist_ok=True)
    
    # Load base features
    logger.info("Loading base features...")
    with open(processed_dir / 'base.pkl', 'rb') as f:
        base_data = pickle.load(f)
    
    features_df = base_data['features']
    target = base_data['target']
    text_columns = base_data['text_columns']
    
    # Load split indices
    logger.info("Loading split indices...")
    with open(splits_dir / 'train_idx.pkl', 'rb') as f:
        train_idx = pickle.load(f)
    with open(splits_dir / 'val_idx.pkl', 'rb') as f:
        val_idx = pickle.load(f)
    with open(splits_dir / 'test_idx.pkl', 'rb') as f:
        test_idx = pickle.load(f)
    
    # Extract statistical features for all data
    stat_features = extract_statistical_features(text_columns)
    
    # Combine statistical features with structured features
    logger.info("\nCombining statistical features with structured features...")
    
    all_features = pd.concat([stat_features, features_df], axis=1)
    
    logger.info(f"  ✓ Total features: {all_features.shape[1]}")
    logger.info(f"    - Statistical text features: {stat_features.shape[1]}")
    logger.info(f"    - Structured features: {features_df.shape[1]}")
    
    # Create train/val/test datasets
    final_datasets = {}
    for split_name, indices in [('train', train_idx), ('val', val_idx), ('test', test_idx)]:
        X_split = all_features.loc[indices]
        y_split = target.loc[indices]
        
        final_datasets[split_name] = {
            'X': X_split,
            'y': y_split,
            'indices': indices
        }
        
        logger.info(f"\n{split_name.upper()} dataset: X={X_split.shape}, y={len(y_split)}")
    
    # Save datasets (before SMOTE)
    for split_name in ['train', 'val', 'test']:
        save_path = exp2_dir / f'{split_name}_statfeat.pkl'
        with open(save_path, 'wb') as f:
            pickle.dump(final_datasets[split_name], f)
        logger.info(f"✓ {split_name.upper()} dataset saved to {save_path}")
    
    logger.info("\n✅ Experiment 2 statistical feature extraction complete!\n")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()
