"""
Data Loading Utilities for JIRA Priority Prediction
Handles Excel/CSV loading, initial validation, and conversion
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Tuple, Optional
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent))
from config import (
    RAW_EXCEL_PATH, RAW_CSV_PATH, CLEANED_CSV_PATH,
    setup_logging
)

logger = setup_logging()


def load_excel_to_csv(
    excel_path: str = RAW_EXCEL_PATH,
    csv_path: str = RAW_CSV_PATH,
    force_reload: bool = False
) -> pd.DataFrame:
    """
    Load Excel file and convert to CSV for faster subsequent loading
    
    Args:
        excel_path: Path to Excel file
        csv_path: Path to save CSV file
        force_reload: Force reload from Excel even if CSV exists
        
    Returns:
        DataFrame with loaded data
    """
    logger.info("=" * 80)
    logger.info("STEP 1: DATA LOADING")
    logger.info("=" * 80)
    
    # Check if CSV already exists
    if Path(csv_path).exists() and not force_reload:
        logger.info(f"CSV file already exists: {csv_path}")
        logger.info("Loading from CSV (faster)...")
        df = pd.read_csv(csv_path, encoding='utf-8')
        logger.info(f"✓ Loaded {len(df):,} records from CSV")
        return df
    
    # Check if source file is already CSV
    if excel_path.endswith('.csv'):
        logger.info(f"Source file is CSV: {excel_path}")
        logger.info("Loading from CSV...")
        df = pd.read_csv(excel_path, encoding='utf-8')
        logger.info(f"✓ Successfully loaded {len(df):,} records from CSV")
        
        # Copy to project data folder
        logger.info(f"Copying to project data folder: {csv_path}")
        df.to_csv(csv_path, index=False, encoding='utf-8')
        logger.info(f"✓ Saved to CSV")
        
        return df
    
    # Load from Excel
    logger.info(f"Loading Excel file: {excel_path}")
    logger.info("This may take a few minutes for large files...")
    
    try:
        # Try openpyxl engine first (for .xlsx)
        try:
            df = pd.read_excel(excel_path, engine='openpyxl')
        except:
            # Fallback to xlrd for .xls
            df = pd.read_excel(excel_path, engine='xlrd')
        
        logger.info(f"✓ Successfully loaded {len(df):,} records from Excel")
        
        # Save to CSV for faster future loading
        logger.info(f"Saving to CSV: {csv_path}")
        df.to_csv(csv_path, index=False, encoding='utf-8')
        logger.info(f"✓ Saved to CSV")
        
        return df
        
    except Exception as e:
        logger.error(f"✗ Error loading Excel file: {e}")
        raise


def validate_dataset(df: pd.DataFrame) -> dict:
    """
    Validate dataset structure and log statistics
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary with validation results
    """
    logger.info("\n" + "=" * 80)
    logger.info("DATA VALIDATION")
    logger.info("=" * 80)
    
    validation_results = {}
    
    # Basic info
    logger.info(f"\n📊 Dataset Shape: {df.shape}")
    logger.info(f"   Rows: {df.shape[0]:,}")
    logger.info(f"   Columns: {df.shape[1]}")
    
    validation_results['n_rows'] = df.shape[0]
    validation_results['n_cols'] = df.shape[1]
    
    # Column names
    logger.info(f"\n📋 Columns ({len(df.columns)}):")
    for i, col in enumerate(df.columns, 1):
        logger.info(f"   {i:2d}. {col}")
    
    validation_results['columns'] = df.columns.tolist()
    
    # Check for required columns
    required_cols = ['SUMMARY', 'DESCRIPTION', 'PRIORITY']
    optional_cols = ['URGENCY', 'IMPACT', 'COMMENT_COUNT', 'COMMENTOR_COUNT']
    
    missing_required = [col for col in required_cols if col not in df.columns]
    missing_optional = [col for col in optional_cols if col not in df.columns]
    
    if missing_required:
        logger.warning(f"\n⚠️  Missing REQUIRED columns: {missing_required}")
        validation_results['missing_required'] = missing_required
    else:
        logger.info(f"\n✓ All required columns present")
        validation_results['missing_required'] = []
    
    if missing_optional:
        logger.warning(f"⚠️  Missing OPTIONAL columns: {missing_optional}")
        validation_results['missing_optional'] = missing_optional
    else:
        logger.info(f"✓ All optional columns present")
        validation_results['missing_optional'] = []
    
    # Data types
    logger.info(f"\n📝 Data Types:")
    for col in df.columns:
        logger.info(f"   {col:30s} : {df[col].dtype}")
    
    # Missing values
    logger.info(f"\n🔍 Missing Values:")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    
    for col in df.columns:
        if missing[col] > 0:
            logger.info(f"   {col:30s} : {missing[col]:6,} ({missing_pct[col]:5.2f}%)")
    
    validation_results['missing_values'] = missing.to_dict()
    
    # Priority distribution
    if 'PRIORITY' in df.columns:
        logger.info(f"\n🎯 Priority Distribution:")
        priority_counts = df['PRIORITY'].value_counts()
        priority_pct = (priority_counts / len(df) * 100).round(2)
        
        for priority, count in priority_counts.items():
            logger.info(f"   {priority:15s} : {count:6,} ({priority_pct[priority]:5.2f}%)")
        
        validation_results['priority_distribution'] = priority_counts.to_dict()
    
    # Duplicates
    n_duplicates = df.duplicated().sum()
    logger.info(f"\n🔄 Duplicate Rows: {n_duplicates:,}")
    validation_results['n_duplicates'] = n_duplicates
    
    # Text statistics (if SUMMARY and DESCRIPTION exist)
    if 'SUMMARY' in df.columns and 'DESCRIPTION' in df.columns:
        logger.info(f"\n📝 Text Statistics:")
        
        # Summary length
        summary_lengths = df['SUMMARY'].fillna('').str.len()
        logger.info(f"   SUMMARY length (chars):")
        logger.info(f"      Mean: {summary_lengths.mean():.1f}")
        logger.info(f"      Median: {summary_lengths.median():.1f}")
        logger.info(f"      Max: {summary_lengths.max()}")
        
        # Description length
        desc_lengths = df['DESCRIPTION'].fillna('').str.len()
        logger.info(f"   DESCRIPTION length (chars):")
        logger.info(f"      Mean: {desc_lengths.mean():.1f}")
        logger.info(f"      Median: {desc_lengths.median():.1f}")
        logger.info(f"      Max: {desc_lengths.max()}")
        
        validation_results['text_stats'] = {
            'summary_mean_length': summary_lengths.mean(),
            'description_mean_length': desc_lengths.mean()
        }
    
    logger.info("\n" + "=" * 80)
    
    return validation_results


def get_dataset_summary(df: pd.DataFrame) -> str:
    """
    Generate a concise summary of the dataset
    
    Args:
        df: Input DataFrame
        
    Returns:
        Summary string
    """
    summary = f"""
Dataset Summary:
- Total records: {len(df):,}
- Columns: {len(df.columns)}
- Missing values: {df.isnull().sum().sum():,}
- Duplicates: {df.duplicated().sum():,}
"""
    
    if 'PRIORITY' in df.columns:
        priority_dist = df['PRIORITY'].value_counts()
        summary += f"\nPriority Distribution:\n"
        for priority, count in priority_dist.items():
            pct = count / len(df) * 100
            summary += f"  {priority}: {count:,} ({pct:.1f}%)\n"
    
    return summary


def main():
    """Main execution function"""
    # Load data
    df = load_excel_to_csv()
    
    # Validate
    validation_results = validate_dataset(df)
    
    # Print summary
    logger.info("\n" + get_dataset_summary(df))
    
    return df, validation_results


if __name__ == "__main__":
    df, results = main()
