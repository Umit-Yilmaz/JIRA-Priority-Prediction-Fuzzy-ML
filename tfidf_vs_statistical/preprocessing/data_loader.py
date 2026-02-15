"""
Data Loader Module
Loads raw data, performs initial filtering, and creates stratified train/val/test splits
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.model_selection import train_test_split
import yaml
import logging

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config() -> dict:
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_raw_data() -> pd.DataFrame:
    """
    Load raw JIRA data from Excel file
    
    Returns:
        DataFrame with raw data
    """
    config = load_config()
    data_path = Path(__file__).parent.parent / config['data']['raw_file']
    
    logger.info(f"Loading raw data from {data_path}")
    df = pd.read_excel(data_path)
    
    logger.info(f"✓ Loaded {len(df):,} rows with {len(df.columns)} columns")
    return df


def filter_null_priority(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter out rows where PRIORITY is null
    
    Args:
        df: Input DataFrame
        
    Returns:
        Filtered DataFrame
    """
    initial_count = len(df)
    df_filtered = df[df['PRIORITY'].notna()].copy()
    filtered_count = initial_count - len(df_filtered)
    
    logger.info(f"✓ Filtered {filtered_count:,} rows with null PRIORITY")
    logger.info(f"✓ Remaining: {len(df_filtered):,} rows")
    
    return df_filtered


def create_stratified_splits(df: pd.DataFrame) -> tuple:
    """
    Create stratified train/validation/test splits
    
    Args:
        df: Input DataFrame
        
    Returns:
        Tuple of (train_indices, val_indices, test_indices)
    """
    config = load_config()
    
    train_ratio = config['split']['train_ratio']
    val_ratio = config['split']['val_ratio']
    test_ratio = config['split']['test_ratio']
    random_seed = config['random_seed']
    
    logger.info(f"Creating stratified splits: {train_ratio:.0%} train / {val_ratio:.0%} val / {test_ratio:.0%} test")
    
    # First split: train vs (val + test)
    train_idx, temp_idx = train_test_split(
        df.index,
        test_size=(val_ratio + test_ratio),
        stratify=df['PRIORITY'],
        random_state=random_seed
    )
    
    # Second split: val vs test
    val_size_adjusted = val_ratio / (val_ratio + test_ratio)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=(1 - val_size_adjusted),
        stratify=df.loc[temp_idx, 'PRIORITY'],
        random_state=random_seed
    )
    
    logger.info(f"✓ Train: {len(train_idx):,} samples")
    logger.info(f"✓ Val:   {len(val_idx):,} samples")
    logger.info(f"✓ Test:  {len(test_idx):,} samples")
    
    return train_idx, val_idx, test_idx


def save_split_indices(train_idx, val_idx, test_idx) -> None:
    """
    Save split indices to disk
    
    Args:
        train_idx: Training set indices
        val_idx: Validation set indices
        test_idx: Test set indices
    """
    config = load_config()
    splits_dir = Path(__file__).parent.parent / config['data']['splits_dir']
    splits_dir.mkdir(parents=True, exist_ok=True)
    
    # Save as pickle files
    with open(splits_dir / 'train_idx.pkl', 'wb') as f:
        pickle.dump(train_idx, f)
    
    with open(splits_dir / 'val_idx.pkl', 'wb') as f:
        pickle.dump(val_idx, f)
    
    with open(splits_dir / 'test_idx.pkl', 'wb') as f:
        pickle.dump(test_idx, f)
    
    logger.info(f"✓ Split indices saved to {splits_dir}")


def verify_stratification(df: pd.DataFrame, train_idx, val_idx, test_idx) -> None:
    """
    Verify that class distributions are maintained across splits
    
    Args:
        df: Original DataFrame
        train_idx: Training set indices
        val_idx: Validation set indices
        test_idx: Test set indices
    """
    logger.info("\n" + "="*60)
    logger.info("Verifying Stratification")
    logger.info("="*60)
    
    # Overall distribution
    overall_dist = df['PRIORITY'].value_counts(normalize=True).sort_index()
    train_dist = df.loc[train_idx, 'PRIORITY'].value_counts(normalize=True).sort_index()
    val_dist = df.loc[val_idx, 'PRIORITY'].value_counts(normalize=True).sort_index()
    test_dist = df.loc[test_idx, 'PRIORITY'].value_counts(normalize=True).sort_index()
    
    print(f"\n{'Priority':<12} {'Overall':>10} {'Train':>10} {'Val':>10} {'Test':>10}")
    print("-" * 60)
    
    for priority in overall_dist.index:
        print(f"{priority:<12} {overall_dist[priority]:>9.1%} {train_dist[priority]:>9.1%} "
              f"{val_dist[priority]:>9.1%} {test_dist[priority]:>9.1%}")
    
    print()


def main():
    """Main execution function"""
    logger.info("\n" + "="*60)
    logger.info("JIRA Priority Prediction - Data Loading & Splitting")
    logger.info("="*60 + "\n")
    
    # Load raw data
    df = load_raw_data()
    
    # Filter null priority
    df = filter_null_priority(df)
    
    # Create stratified splits
    train_idx, val_idx, test_idx = create_stratified_splits(df)
    
    # Verify stratification
    verify_stratification(df, train_idx, val_idx, test_idx)
    
    # Save split indices
    save_split_indices(train_idx, val_idx, test_idx)
    
    # Save raw dataframe for feature engineering
    config = load_config()
    processed_dir = Path(__file__).parent.parent / config['data']['processed_dir']
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    df.to_pickle(processed_dir / 'raw_filtered.pkl')
    logger.info(f"✓ Filtered data saved to {processed_dir / 'raw_filtered.pkl'}")
    
    logger.info("\n✅ Data loading and splitting complete!\n")


if __name__ == "__main__":
    main()
