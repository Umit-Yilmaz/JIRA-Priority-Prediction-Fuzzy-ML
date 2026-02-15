"""
Feature Extraction for JIRA Priority Prediction
BERT embeddings and statistical features
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Tuple
import sys
from tqdm import tqdm

# Add src to path
sys.path.append(str(Path(__file__).parent))
from config import (
    TRAIN_CSV_PATH, VAL_CSV_PATH, TEST_CSV_PATH,
    TRAIN_EMBEDDINGS_PATH, VAL_EMBEDDINGS_PATH, TEST_EMBEDDINGS_PATH,
    PRIMARY_BERT_MODEL, DEVICE, EMBEDDING_BATCH_SIZE,
    setup_logging
)

logger = setup_logging()


def load_bert_model(model_name: str = PRIMARY_BERT_MODEL):
    """
    Load BERT model for embedding extraction
    
    Args:
        model_name: HuggingFace model name
        
    Returns:
        SentenceTransformer model
    """
    logger.info("\n" + "=" * 80)
    logger.info("LOADING BERT MODEL")
    logger.info("=" * 80)
    
    try:
        from sentence_transformers import SentenceTransformer
        
        logger.info(f"Model: {model_name}")
        logger.info(f"Device: {DEVICE}")
        logger.info("Loading model (this may take a few minutes)...")
        
        model = SentenceTransformer(model_name, device=DEVICE)
        
        logger.info(f"✓ Model loaded successfully")
        logger.info(f"  Embedding dimension: {model.get_sentence_embedding_dimension()}")
        
        return model
        
    except Exception as e:
        logger.error(f"✗ Error loading BERT model: {e}")
        raise


def extract_embeddings(
    texts: list,
    model,
    batch_size: int = EMBEDDING_BATCH_SIZE,
    show_progress: bool = True
) -> np.ndarray:
    """
    Extract BERT embeddings from texts
    
    Args:
        texts: List of text strings
        model: SentenceTransformer model
        batch_size: Batch size for processing
        show_progress: Show progress bar
        
    Returns:
        Numpy array of embeddings (n_samples, embedding_dim)
    """
    logger.info(f"\nExtracting embeddings for {len(texts):,} texts...")
    logger.info(f"Batch size: {batch_size}")
    logger.info(f"Device: {DEVICE}")
    
    try:
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=False  # Keep raw embeddings
        )
        
        logger.info(f"✓ Embeddings extracted")
        logger.info(f"  Shape: {embeddings.shape}")
        logger.info(f"  Dtype: {embeddings.dtype}")
        logger.info(f"  Memory: {embeddings.nbytes / 1024 / 1024:.2f} MB")
        
        # Check for NaN values
        n_nan = np.isnan(embeddings).sum()
        if n_nan > 0:
            logger.warning(f"⚠️  Found {n_nan} NaN values in embeddings")
        else:
            logger.info(f"  No NaN values ✓")
        
        return embeddings
        
    except Exception as e:
        logger.error(f"✗ Error extracting embeddings: {e}")
        raise


def save_embeddings(embeddings: np.ndarray, filepath: Path):
    """
    Save embeddings to .npy file
    
    Args:
        embeddings: Numpy array of embeddings
        filepath: Path to save file
    """
    logger.info(f"\nSaving embeddings to: {filepath}")
    
    try:
        np.save(filepath, embeddings)
        logger.info(f"✓ Embeddings saved")
        logger.info(f"  File size: {filepath.stat().st_size / 1024 / 1024:.2f} MB")
        
    except Exception as e:
        logger.error(f"✗ Error saving embeddings: {e}")
        raise


def load_embeddings(filepath: Path) -> np.ndarray:
    """
    Load embeddings from .npy file
    
    Args:
        filepath: Path to .npy file
        
    Returns:
        Numpy array of embeddings
    """
    logger.info(f"\nLoading embeddings from: {filepath}")
    
    try:
        embeddings = np.load(filepath)
        logger.info(f"✓ Embeddings loaded")
        logger.info(f"  Shape: {embeddings.shape}")
        
        return embeddings
        
    except Exception as e:
        logger.error(f"✗ Error loading embeddings: {e}")
        raise


def process_split(
    csv_path: Path,
    embeddings_path: Path,
    model,
    split_name: str,
    force_recompute: bool = False
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Process a single data split (train/val/test)
    
    Args:
        csv_path: Path to CSV file
        embeddings_path: Path to save embeddings
        model: BERT model
        split_name: Name of split (for logging)
        force_recompute: Force recompute even if embeddings exist
        
    Returns:
        Tuple of (dataframe, embeddings)
    """
    logger.info("\n" + "=" * 80)
    logger.info(f"PROCESSING {split_name.upper()} SET")
    logger.info("=" * 80)
    
    # Load data
    logger.info(f"Loading data from: {csv_path}")
    df = pd.read_csv(csv_path, encoding='utf-8')
    logger.info(f"✓ Loaded {len(df):,} samples")
    
    # Check if embeddings already exist
    if embeddings_path.exists() and not force_recompute:
        logger.info(f"\nEmbeddings already exist: {embeddings_path}")
        logger.info("Loading existing embeddings (use force_recompute=True to regenerate)")
        embeddings = load_embeddings(embeddings_path)
        
        # Verify shape matches
        if len(embeddings) != len(df):
            logger.warning(f"⚠️  Shape mismatch: {len(embeddings)} embeddings vs {len(df)} samples")
            logger.warning("Recomputing embeddings...")
        else:
            return df, embeddings
    
    # Extract texts
    if 'COMBINED_TEXT' not in df.columns:
        logger.error("✗ COMBINED_TEXT column not found in dataset")
        raise ValueError("COMBINED_TEXT column missing")
    
    texts = df['COMBINED_TEXT'].fillna('').tolist()
    logger.info(f"Extracted {len(texts):,} texts")
    
    # Extract embeddings
    embeddings = extract_embeddings(texts, model)
    
    # Save embeddings
    save_embeddings(embeddings, embeddings_path)
    
    logger.info(f"\n✓ {split_name.upper()} set processing complete")
    
    return df, embeddings


def verify_embeddings():
    """
    Verify all embeddings are correctly saved
    """
    logger.info("\n" + "=" * 80)
    logger.info("VERIFYING EMBEDDINGS")
    logger.info("=" * 80)
    
    all_good = True
    
    for split_name, emb_path, csv_path in [
        ("Train", TRAIN_EMBEDDINGS_PATH, TRAIN_CSV_PATH),
        ("Val", VAL_EMBEDDINGS_PATH, VAL_CSV_PATH),
        ("Test", TEST_EMBEDDINGS_PATH, TEST_CSV_PATH)
    ]:
        logger.info(f"\n{split_name} set:")
        
        # Check if file exists
        if not emb_path.exists():
            logger.error(f"  ✗ Embeddings file not found: {emb_path}")
            all_good = False
            continue
        
        # Load embeddings
        embeddings = np.load(emb_path)
        
        # Load CSV to check shape
        df = pd.read_csv(csv_path)
        
        # Verify shape
        if len(embeddings) != len(df):
            logger.error(f"  ✗ Shape mismatch: {len(embeddings)} embeddings vs {len(df)} samples")
            all_good = False
        else:
            logger.info(f"  ✓ Shape: {embeddings.shape}")
        
        # Check for NaN
        n_nan = np.isnan(embeddings).sum()
        if n_nan > 0:
            logger.warning(f"  ⚠️  {n_nan} NaN values found")
            all_good = False
        else:
            logger.info(f"  ✓ No NaN values")
        
        # Check embedding statistics
        logger.info(f"  Mean: {embeddings.mean():.4f}")
        logger.info(f"  Std: {embeddings.std():.4f}")
        logger.info(f"  Min: {embeddings.min():.4f}")
        logger.info(f"  Max: {embeddings.max():.4f}")
    
    if all_good:
        logger.info("\n✓ All embeddings verified successfully")
    else:
        logger.error("\n✗ Some embeddings have issues")
    
    return all_good


def main(force_recompute: bool = False):
    """
    Main execution function
    
    Args:
        force_recompute: Force recompute embeddings even if they exist
    """
    logger.info("\n" + "=" * 80)
    logger.info("BERT EMBEDDING EXTRACTION PIPELINE")
    logger.info("=" * 80)
    
    # Load BERT model
    model = load_bert_model()
    
    # Process each split
    train_df, train_embeddings = process_split(
        TRAIN_CSV_PATH,
        TRAIN_EMBEDDINGS_PATH,
        model,
        "train",
        force_recompute
    )
    
    val_df, val_embeddings = process_split(
        VAL_CSV_PATH,
        VAL_EMBEDDINGS_PATH,
        model,
        "val",
        force_recompute
    )
    
    test_df, test_embeddings = process_split(
        TEST_CSV_PATH,
        TEST_EMBEDDINGS_PATH,
        model,
        "test",
        force_recompute
    )
    
    # Verify all embeddings
    verify_embeddings()
    
    logger.info("\n" + "=" * 80)
    logger.info("EMBEDDING EXTRACTION COMPLETE")
    logger.info("=" * 80)
    logger.info(f"\nTrain: {train_embeddings.shape}")
    logger.info(f"Val:   {val_embeddings.shape}")
    logger.info(f"Test:  {test_embeddings.shape}")
    
    return train_df, val_df, test_df, train_embeddings, val_embeddings, test_embeddings


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract BERT embeddings")
    parser.add_argument("--force", action="store_true", help="Force recompute embeddings")
    args = parser.parse_args()
    
    results = main(force_recompute=args.force)
