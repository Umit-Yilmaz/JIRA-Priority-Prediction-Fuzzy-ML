"""
Data Preprocessing for JIRA Priority Prediction
Handles cleaning, undersampling, text processing, and train/val/test splitting
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import re
from typing import Tuple
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent))
from config import (
    RAW_CSV_PATH, CLEANED_CSV_PATH,
    TRAIN_CSV_PATH, VAL_CSV_PATH, TEST_CSV_PATH,
    RANDOM_SEED, TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
    PRIORITY_MAPPING, UNDERSAMPLING_STRATEGY, TEXT_SEPARATOR,
    setup_logging
)
from utils import set_random_seed

logger = setup_logging()
set_random_seed(RANDOM_SEED)


def clean_text(text: str) -> str:
    """
    Clean text by removing special characters and normalizing whitespace
    
    Args:
        text: Input text
        
    Returns:
        Cleaned text
    """
    if pd.isna(text) or text == '':
        return ''
    
    # Convert to string
    text = str(text)
    
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', ' ', text)
    
    # Remove special characters but keep Turkish characters
    text = re.sub(r'[^a-zA-ZğüşıöçĞÜŞİÖÇ0-9\s.,!?-]', ' ', text)
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    return text


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate rows
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame without duplicates
    """
    logger.info("\n" + "=" * 80)
    logger.info("REMOVING DUPLICATES")
    logger.info("=" * 80)
    
    n_before = len(df)
    df_clean = df.drop_duplicates()
    n_after = len(df_clean)
    n_removed = n_before - n_after
    
    logger.info(f"Before: {n_before:,} rows")
    logger.info(f"After: {n_after:,} rows")
    logger.info(f"Removed: {n_removed:,} duplicates ({n_removed/n_before*100:.2f}%)")
    
    return df_clean.reset_index(drop=True)


def remove_empty_descriptions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows with empty DESCRIPTION
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame without empty descriptions
    """
    logger.info("\n" + "=" * 80)
    logger.info("REMOVING EMPTY DESCRIPTIONS")
    logger.info("=" * 80)
    
    n_before = len(df)
    
    # Check if DESCRIPTION column exists
    if 'DESCRIPTION' not in df.columns:
        logger.warning("DESCRIPTION column not found, skipping...")
        return df
    
    # Remove rows where DESCRIPTION is null or empty string
    df_clean = df[df['DESCRIPTION'].notna() & (df['DESCRIPTION'].str.strip() != '')]
    
    n_after = len(df_clean)
    n_removed = n_before - n_after
    
    logger.info(f"Before: {n_before:,} rows")
    logger.info(f"After: {n_after:,} rows")
    logger.info(f"Removed: {n_removed:,} rows with empty descriptions ({n_removed/n_before*100:.2f}%)")
    
    return df_clean.reset_index(drop=True)


def apply_text_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply text cleaning to SUMMARY and DESCRIPTION
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with cleaned text
    """
    logger.info("\n" + "=" * 80)
    logger.info("CLEANING TEXT")
    logger.info("=" * 80)
    
    df_clean = df.copy()
    
    if 'SUMMARY' in df.columns:
        logger.info("Cleaning SUMMARY...")
        df_clean['SUMMARY'] = df_clean['SUMMARY'].apply(clean_text)
    
    if 'DESCRIPTION' in df.columns:
        logger.info("Cleaning DESCRIPTION...")
        df_clean['DESCRIPTION'] = df_clean['DESCRIPTION'].apply(clean_text)
    
    logger.info("✓ Text cleaning complete")
    
    return df_clean


def create_combined_text(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create combined text field: SUMMARY + [SEP] + DESCRIPTION
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with COMBINED_TEXT column
    """
    logger.info("\n" + "=" * 80)
    logger.info("CREATING COMBINED TEXT")
    logger.info("=" * 80)
    
    df_combined = df.copy()
    
    if 'SUMMARY' in df.columns and 'DESCRIPTION' in df.columns:
        df_combined['COMBINED_TEXT'] = (
            df_combined['SUMMARY'].fillna('') + 
            TEXT_SEPARATOR + 
            df_combined['DESCRIPTION'].fillna('')
        )
        
        # Log statistics
        text_lengths = df_combined['COMBINED_TEXT'].str.len()
        logger.info(f"Combined text length statistics:")
        logger.info(f"  Mean: {text_lengths.mean():.1f} chars")
        logger.info(f"  Median: {text_lengths.median():.1f} chars")
        logger.info(f"  Max: {text_lengths.max()} chars")
        
        logger.info("✓ Combined text created")
    else:
        logger.warning("SUMMARY or DESCRIPTION column missing, skipping...")
    
    return df_combined


def extract_statistical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract statistical features from text
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with statistical features
    """
    logger.info("\n" + "=" * 80)
    logger.info("EXTRACTING STATISTICAL FEATURES")
    logger.info("=" * 80)
    
    df_features = df.copy()
    
    if 'COMBINED_TEXT' in df.columns:
        # Text length
        df_features['text_length'] = df_features['COMBINED_TEXT'].str.len()
        
        # Word count
        df_features['word_count'] = df_features['COMBINED_TEXT'].str.split().str.len()
        
        # Average word length
        df_features['avg_word_length'] = df_features['text_length'] / df_features['word_count'].replace(0, 1)
        
        # Sentence count (approximate)
        df_features['sentence_count'] = df_features['COMBINED_TEXT'].str.count(r'[.!?]+') + 1
        
        # Text complexity score (normalized)
        df_features['text_complexity'] = (
            df_features['avg_word_length'] * df_features['sentence_count']
        ).rank(pct=True)
        
        logger.info("✓ Statistical features extracted:")
        logger.info(f"  - text_length")
        logger.info(f"  - word_count")
        logger.info(f"  - avg_word_length")
        logger.info(f"  - sentence_count")
        logger.info(f"  - text_complexity")
    
    # Engagement score (if comment columns exist)
    if 'COMMENT_COUNT' in df.columns and 'COMMENTOR_COUNT' in df.columns:
        df_features['engagement_score'] = (
            df_features['COMMENT_COUNT'] + df_features['COMMENTOR_COUNT']
        ).rank(pct=True)
        logger.info(f"  - engagement_score")
    
    return df_features


def encode_priority(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode PRIORITY as numeric labels
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with PRIORITY_ENCODED column
    """
    logger.info("\n" + "=" * 80)
    logger.info("ENCODING PRIORITY")
    logger.info("=" * 80)
    
    df_encoded = df.copy()
    
    if 'PRIORITY' in df.columns:
        df_encoded['PRIORITY_ENCODED'] = df_encoded['PRIORITY'].map(PRIORITY_MAPPING)
        
        # Check for unmapped values
        unmapped = df_encoded['PRIORITY_ENCODED'].isna().sum()
        if unmapped > 0:
            logger.warning(f"⚠️  {unmapped} rows have unmapped PRIORITY values")
            logger.warning(f"Unique unmapped values: {df_encoded[df_encoded['PRIORITY_ENCODED'].isna()]['PRIORITY'].unique()}")
        
        logger.info(f"✓ Priority encoded: {PRIORITY_MAPPING}")
    else:
        logger.error("✗ PRIORITY column not found")
    
    return df_encoded


def apply_undersampling(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply undersampling to balance classes (train set only)
    
    Args:
        df: Input DataFrame (train set)
        
    Returns:
        Undersampled DataFrame
    """
    logger.info("\n" + "=" * 80)
    logger.info("APPLYING UNDERSAMPLING (TRAIN SET ONLY)")
    logger.info("=" * 80)
    
    if 'PRIORITY' not in df.columns:
        logger.error("✗ PRIORITY column not found")
        return df
    
    # Log before distribution
    logger.info("Before undersampling:")
    priority_counts = df['PRIORITY'].value_counts()
    for priority, count in priority_counts.items():
        pct = count / len(df) * 100
        logger.info(f"  {priority:15s}: {count:6,} ({pct:5.2f}%)")
    
    # Apply undersampling
    df_undersampled = []
    
    for priority, ratio in UNDERSAMPLING_STRATEGY.items():
        priority_df = df[df['PRIORITY'] == priority]
        n_samples = int(len(priority_df) * ratio)
        
        if n_samples < len(priority_df):
            priority_df = priority_df.sample(n=n_samples, random_state=RANDOM_SEED)
            logger.info(f"  {priority}: {len(priority_df):,} samples (reduced by {(1-ratio)*100:.1f}%)")
        else:
            logger.info(f"  {priority}: {len(priority_df):,} samples (kept all)")
        
        df_undersampled.append(priority_df)
    
    df_result = pd.concat(df_undersampled, ignore_index=True)
    df_result = df_result.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)  # Shuffle
    
    # Log after distribution
    logger.info("\nAfter undersampling:")
    priority_counts = df_result['PRIORITY'].value_counts()
    for priority, count in priority_counts.items():
        pct = count / len(df_result) * 100
        logger.info(f"  {priority:15s}: {count:6,} ({pct:5.2f}%)")
    
    logger.info(f"\nTotal samples: {len(df):,} → {len(df_result):,} ({len(df_result)/len(df)*100:.1f}%)")
    
    return df_result


def stratified_split(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    random_state: int = RANDOM_SEED
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Stratified train/val/test split
    
    Args:
        df: Input DataFrame
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        random_state: Random seed
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    from sklearn.model_selection import train_test_split
    
    logger.info("\n" + "=" * 80)
    logger.info("STRATIFIED TRAIN/VAL/TEST SPLIT")
    logger.info("=" * 80)
    
    if 'PRIORITY' not in df.columns:
        logger.error("✗ PRIORITY column not found")
        return df, pd.DataFrame(), pd.DataFrame()
    
    # First split: train vs (val + test)
    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        stratify=df['PRIORITY'],
        random_state=random_state
    )
    
    # Second split: val vs test
    val_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=val_test_ratio,
        stratify=temp_df['PRIORITY'],
        random_state=random_state
    )
    
    # Log split statistics
    logger.info(f"Split ratios: {train_ratio:.0%} / {val_ratio:.0%} / {test_ratio:.0%}")
    logger.info(f"\nTrain set: {len(train_df):,} samples")
    logger.info(f"Val set:   {len(val_df):,} samples")
    logger.info(f"Test set:  {len(test_df):,} samples")
    logger.info(f"Total:     {len(df):,} samples")
    
    # Verify stratification
    logger.info("\nPriority distribution verification:")
    logger.info(f"{'Priority':<15} {'Train %':>10} {'Val %':>10} {'Test %':>10}")
    logger.info("-" * 50)
    
    for priority in sorted(df['PRIORITY'].unique()):
        train_pct = (train_df['PRIORITY'] == priority).sum() / len(train_df) * 100
        val_pct = (val_df['PRIORITY'] == priority).sum() / len(val_df) * 100
        test_pct = (test_df['PRIORITY'] == priority).sum() / len(test_df) * 100
        
        logger.info(f"{priority:<15} {train_pct:>9.2f}% {val_pct:>9.2f}% {test_pct:>9.2f}%")
    
    logger.info("✓ Stratified split complete")
    
    return train_df, val_df, test_df


def preprocess_pipeline(apply_undersampling_flag: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Full preprocessing pipeline
    
    Args:
        apply_undersampling_flag: Whether to apply undersampling to train set
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    logger.info("\n" + "=" * 80)
    logger.info("PREPROCESSING PIPELINE")
    logger.info("=" * 80)
    
    # Load data
    logger.info(f"\nLoading data from: {RAW_CSV_PATH}")
    df = pd.read_csv(RAW_CSV_PATH, encoding='utf-8')
    logger.info(f"✓ Loaded {len(df):,} rows")
    
    # Step 1: Remove duplicates
    df = remove_duplicates(df)
    
    # Step 2: Remove empty descriptions
    df = remove_empty_descriptions(df)
    
    # Step 3: Clean text
    df = apply_text_cleaning(df)
    
    # Step 4: Create combined text
    df = create_combined_text(df)
    
    # Step 5: Extract statistical features
    df = extract_statistical_features(df)
    
    # Step 6: Encode priority
    df = encode_priority(df)
    
    # Step 6.5: Remove rows with missing PRIORITY
    logger.info(f"\nRemoving rows with missing PRIORITY...")
    n_before = len(df)
    df = df[df['PRIORITY_ENCODED'].notna()]
    n_after = len(df)
    n_removed = n_before - n_after
    logger.info(f"Removed {n_removed:,} rows with missing PRIORITY ({n_removed/n_before*100:.2f}%)")
    
    # Save cleaned data
    logger.info(f"\nSaving cleaned data to: {CLEANED_CSV_PATH}")
    df.to_csv(CLEANED_CSV_PATH, index=False, encoding='utf-8')
    logger.info("✓ Cleaned data saved")
    
    # Step 7: Stratified split
    train_df, val_df, test_df = stratified_split(df)
    
    # Step 8: Apply undersampling to train set only
    if apply_undersampling_flag:
        train_df = apply_undersampling(train_df)
    
    # Save splits
    logger.info(f"\nSaving splits...")
    train_df.to_csv(TRAIN_CSV_PATH, index=False, encoding='utf-8')
    logger.info(f"✓ Train set saved: {TRAIN_CSV_PATH}")
    
    val_df.to_csv(VAL_CSV_PATH, index=False, encoding='utf-8')
    logger.info(f"✓ Val set saved: {VAL_CSV_PATH}")
    
    test_df.to_csv(TEST_CSV_PATH, index=False, encoding='utf-8')
    logger.info(f"✓ Test set saved: {TEST_CSV_PATH}")
    
    logger.info("\n" + "=" * 80)
    logger.info("PREPROCESSING COMPLETE")
    logger.info("=" * 80)
    
    return train_df, val_df, test_df


def main():
    """Main execution function"""
    train_df, val_df, test_df = preprocess_pipeline(apply_undersampling_flag=True)
    
    logger.info("\n✓ Preprocessing pipeline completed successfully!")
    logger.info(f"  Train: {len(train_df):,} samples")
    logger.info(f"  Val:   {len(val_df):,} samples")
    logger.info(f"  Test:  {len(test_df):,} samples")
    
    return train_df, val_df, test_df


if __name__ == "__main__":
    train_df, val_df, test_df = main()
