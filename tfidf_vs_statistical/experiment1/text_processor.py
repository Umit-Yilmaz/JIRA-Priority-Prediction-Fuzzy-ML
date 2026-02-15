"""
Experiment 1: TF-IDF Text Processing
Extracts TF-IDF features separately from SUMMARY and DESCRIPTION fields
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
import yaml
import logging
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from utils.text_utils import get_stopwords, combine_text_fields, is_text_empty

logger = logging.getLogger(__name__)


def load_config() -> dict:
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def filter_empty_text(df: pd.DataFrame) -> tuple:
    """
    Filter rows where both SUMMARY and DESCRIPTION are empty
    
    Args:
        df: Input DataFrame with SUMMARY and DESCRIPTION columns
        
    Returns:
        Tuple of (filtered_df, dropped_indices)
    """
    logger.info("Filtering rows with empty text...")
    
    initial_count = len(df)
    
    # Check if both are empty
    summary_empty = df['SUMMARY'].apply(is_text_empty)
    desc_empty = df['DESCRIPTION'].apply(is_text_empty)
    both_empty = summary_empty & desc_empty
    
    dropped_indices = df[both_empty].index
    df_filtered = df[~both_empty].copy()
    
    dropped_count = initial_count - len(df_filtered)
    logger.info(f"  ✓ Dropped {dropped_count:,} rows with empty SUMMARY and DESCRIPTION")
    logger.info(f"  ✓ Remaining: {len(df_filtered):,} rows")
    
    return df_filtered, dropped_indices


def create_tfidf_vectorizers(config: dict) -> tuple:
    """
    Create separate TF-IDF vectorizers for SUMMARY and DESCRIPTION
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Tuple of (summary_vectorizer, description_vectorizer)
    """
    tfidf_config = config['tfidf']
    stopwords = list(get_stopwords())
    
    logger.info("Creating TF-IDF vectorizers...")
    
    summary_vectorizer = TfidfVectorizer(
        max_features=tfidf_config['max_features'],
        min_df=tfidf_config['min_df'],
        max_df=tfidf_config['max_df'],
        ngram_range=tuple(tfidf_config['ngram_range']),
        lowercase=tfidf_config['lowercase'],
        analyzer=tfidf_config['analyzer'],
        stop_words=stopwords,
        token_pattern=r'(?u)\b\w\w+\b'  # At least 2 characters
    )
    
    description_vectorizer = TfidfVectorizer(
        max_features=tfidf_config['max_features'],
        min_df=tfidf_config['min_df'],
        max_df=tfidf_config['max_df'],
        ngram_range=tuple(tfidf_config['ngram_range']),
        lowercase=tfidf_config['lowercase'],
        analyzer=tfidf_config['analyzer'],
        stop_words=stopwords,
        token_pattern=r'(?u)\b\w\w+\b'
    )
    
    logger.info(f"  ✓ Config: max_features={tfidf_config['max_features']}, "
                f"ngram_range={tfidf_config['ngram_range']}, "
                f"min_df={tfidf_config['min_df']}, max_df={tfidf_config['max_df']}")
    
    return summary_vectorizer, description_vectorizer


def fit_transform_tfidf(summary_vectorizer, description_vectorizer,
                       train_summary: pd.Series, train_description: pd.Series,
                       val_summary: pd.Series, val_description: pd.Series,
                       test_summary: pd.Series, test_description: pd.Series) -> dict:
    """
    Fit TF-IDF on train set, transform all sets
    
    Returns:
        Dictionary with transformed features for train/val/test
    """
    logger.info("\nFitting TF-IDF vectorizers on training data...")
    
    # Prepare text: replace NaN/empty with empty string
    def prepare_text(series):
        return series.fillna('').astype(str).apply(lambda x: x if x.strip() != 'nan' else '')
    
    train_summary_clean = prepare_text(train_summary)
    train_description_clean = prepare_text(train_description)
    
    # Fit on train set
    summary_vectorizer.fit(train_summary_clean)
    description_vectorizer.fit(train_description_clean)
    
    logger.info(f"  ✓ SUMMARY vocabulary size: {len(summary_vectorizer.vocabulary_)}")
    logger.info(f"  ✓ DESCRIPTION vocabulary size: {len(description_vectorizer.vocabulary_)}")
    
    # Transform all sets
    logger.info("\nTransforming all datasets...")
    
    results = {}
    
    for split_name, summary_series, desc_series in [
        ('train', train_summary, train_description),
        ('val', val_summary, val_description),
        ('test', test_summary, test_description)
    ]:
        summary_clean = prepare_text(summary_series)
        desc_clean = prepare_text(desc_series)
        
        summary_tfidf = summary_vectorizer.transform(summary_clean).toarray()
        desc_tfidf = description_vectorizer.transform(desc_clean).toarray()
        
        # Create column names
        summary_cols = [f"tfidf_summary_{i}" for i in range(summary_tfidf.shape[1])]
        desc_cols = [f"tfidf_description_{i}" for i in range(desc_tfidf.shape[1])]
        
        # Create DataFrames
        summary_df = pd.DataFrame(summary_tfidf, index=summary_series.index, columns=summary_cols)
        desc_df = pd.DataFrame(desc_tfidf, index=desc_series.index, columns=desc_cols)
        
        # Combine
        tfidf_features = pd.concat([summary_df, desc_df], axis=1)
        
        results[split_name] = tfidf_features
        logger.info(f"  ✓ {split_name.upper()}: {tfidf_features.shape} TF-IDF features")
    
    return results


def main():
    """Main execution function"""
    logger.info("\n" + "="*60)
    logger.info("Experiment 1: TF-IDF Feature Extraction")
    logger.info("="*60 + "\n")
    
    # Load configuration
    config = load_config()
    processed_dir = Path(__file__).parent.parent / config['data']['processed_dir']
    splits_dir = Path(__file__).parent.parent / config['data']['splits_dir']
    exp1_dir = Path(__file__).parent.parent / config['data']['exp1_dir']
    exp1_dir.mkdir(parents=True, exist_ok=True)
    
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
    
    # Filter empty text rows
    text_columns_filtered, dropped_indices = filter_empty_text(text_columns)
    
    # Update indices to exclude dropped rows
    train_idx = train_idx[~train_idx.isin(dropped_indices)]
    val_idx = val_idx[~val_idx.isin(dropped_indices)]
    test_idx = test_idx[~test_idx.isin(dropped_indices)]
    
    logger.info(f"\nUpdated split sizes:")
    logger.info(f"  • Train: {len(train_idx):,}")
    logger.info(f"  • Val:   {len(val_idx):,}")
    logger.info(f"  • Test:  {len(test_idx):,}")
    
    # Create TF-IDF vectorizers
    summary_vectorizer, description_vectorizer = create_tfidf_vectorizers(config)
    
    # Fit and transform
    tfidf_results = fit_transform_tfidf(
        summary_vectorizer, description_vectorizer,
        text_columns_filtered.loc[train_idx, 'SUMMARY'],
        text_columns_filtered.loc[train_idx, 'DESCRIPTION'],
        text_columns_filtered.loc[val_idx, 'SUMMARY'],
        text_columns_filtered.loc[val_idx, 'DESCRIPTION'],
        text_columns_filtered.loc[test_idx, 'SUMMARY'],
        text_columns_filtered.loc[test_idx, 'DESCRIPTION']
    )
    
    # Combine TF-IDF features with structured features
    logger.info("\nCombining TF-IDF with structured features...")
    
    final_datasets = {}
    for split_name, indices in [('train', train_idx), ('val', val_idx), ('test', test_idx)]:
        tfidf_feats = tfidf_results[split_name]
        struct_feats = features_df.loc[indices]
        target_split = target.loc[indices]
        
        # Align indices
        combined_features = pd.concat([tfidf_feats, struct_feats], axis=1)
        
        final_datasets[split_name] = {
            'X': combined_features,
            'y': target_split,
            'indices': indices
        }
        
        logger.info(f"  ✓ {split_name.upper()}: X={combined_features.shape}, y={len(target_split)}")
    
    # Save vectorizers
    vectorizers_path = exp1_dir / 'tfidf_vectorizers.pkl'
    with open(vectorizers_path, 'wb') as f:
        pickle.dump({
            'summary': summary_vectorizer,
            'description': description_vectorizer
        }, f)
    logger.info(f"\n✓ Vectorizers saved to {vectorizers_path}")
    
    # Save datasets (before SMOTE)
    for split_name in ['train', 'val', 'test']:
        save_path = exp1_dir / f'{split_name}_tfidf.pkl'
        with open(save_path, 'wb') as f:
            pickle.dump(final_datasets[split_name], f)
        logger.info(f"✓ {split_name.upper()} dataset saved to {save_path}")
    
    logger.info("\n✅ Experiment 1 TF-IDF processing complete!\n")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()
