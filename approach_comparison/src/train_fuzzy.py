"""
Train Fuzzy Logic System for JIRA Priority Prediction
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import sys
import joblib

# Add src to path
sys.path.append(str(Path(__file__).parent))
from config import (
    TRAIN_CSV_PATH, VAL_CSV_PATH, TEST_CSV_PATH,
    TRAIN_EMBEDDINGS_PATH, VAL_EMBEDDINGS_PATH, TEST_EMBEDDINGS_PATH,
    MODELS_DIR, RANDOM_SEED,
    setup_logging
)
from model_fuzzy import (
    train_semantic_extractors,
    create_fuzzy_system,
    predict_fuzzy
)
from utils import set_random_seed

logger = setup_logging()
set_random_seed(RANDOM_SEED)


def main():
    """
    Train fuzzy logic system
    """
    logger.info("\n" + "=" * 80)
    logger.info("FUZZY LOGIC SYSTEM TRAINING")
    logger.info("=" * 80)
    
    # Load data
    logger.info("\nLoading datasets...")
    train_df = pd.read_csv(TRAIN_CSV_PATH)
    val_df = pd.read_csv(VAL_CSV_PATH)
    
    logger.info(f"  Train: {len(train_df):,} samples")
    logger.info(f"  Val:   {len(val_df):,} samples")
    
    # Load embeddings
    logger.info("\nLoading embeddings...")
    train_X = np.load(TRAIN_EMBEDDINGS_PATH)
    val_X = np.load(VAL_EMBEDDINGS_PATH)
    
    logger.info(f"  Train: {train_X.shape}")
    logger.info(f"  Val:   {val_X.shape}")
    
    # Extract categorical features
    logger.info("\nExtracting categorical features...")
    
    # URGENCY mapping
    urgency_map = {'Low': 0.2, 'Medium': 0.5, 'High': 0.8}
    train_urgency_cat = train_df['URGENCY'].map(urgency_map).fillna(0.5).values
    val_urgency_cat = val_df['URGENCY'].map(urgency_map).fillna(0.5).values
    
    # IMPACT mapping
    impact_map = {
        'No Critical Affect': 0.1,
        'Affects Some Users': 0.4,
        'Affects Most Users': 0.7,
        'All Business Stop': 0.95
    }
    train_impact_cat = train_df['IMPACT'].map(impact_map).fillna(0.5).values
    val_impact_cat = val_df['IMPACT'].map(impact_map).fillna(0.5).values
    
    # Text complexity (already in dataframe)
    train_text_complexity = train_df['text_complexity'].values
    val_text_complexity = val_df['text_complexity'].values
    
    # Engagement score (already in dataframe)
    train_engagement = train_df['engagement_score'].values
    val_engagement = val_df['engagement_score'].values
    
    logger.info("  Categorical features extracted")
    
    # Train semantic extractors (BERT → urgency/impact scores)
    logger.info("\nTraining semantic extractors...")
    urgency_model, impact_model, urgency_encoder, impact_encoder = train_semantic_extractors(
        train_X,
        train_df['URGENCY'].values,
        train_df['IMPACT'].values,
        val_X,
        val_df['URGENCY'].values,
        val_df['IMPACT'].values
    )
    
    # Save semantic extractors
    joblib.dump(urgency_model, MODELS_DIR / "urgency_extractor.pkl")
    joblib.dump(impact_model, MODELS_DIR / "impact_extractor.pkl")
    joblib.dump(urgency_encoder, MODELS_DIR / "urgency_encoder.pkl")
    joblib.dump(impact_encoder, MODELS_DIR / "impact_encoder.pkl")
    
    logger.info("✓ Semantic extractors saved")
    
    # Predict urgency and impact scores from BERT embeddings
    logger.info("\nExtracting urgency and impact scores from BERT embeddings...")
    train_urgency_bert = urgency_model.predict(train_X)
    train_impact_bert = impact_model.predict(train_X)
    
    val_urgency_bert = urgency_model.predict(val_X)
    val_impact_bert = impact_model.predict(val_X)
    
    logger.info(f"  Train urgency scores: [{train_urgency_bert.min():.3f}, {train_urgency_bert.max():.3f}]")
    logger.info(f"  Train impact scores: [{train_impact_bert.min():.3f}, {train_impact_bert.max():.3f}]")
    
    # Create fuzzy system
    logger.info("\nCreating fuzzy inference system...")
    fuzzy_system = create_fuzzy_system()
    
    # Save fuzzy system
    joblib.dump(fuzzy_system, MODELS_DIR / "fuzzy_system.pkl")
    logger.info("✓ Fuzzy system saved")
    
    # Make predictions on validation set
    logger.info("\nMaking predictions on validation set...")
    val_predictions = predict_fuzzy(
        val_urgency_bert,
        val_impact_bert,
        val_text_complexity,
        val_engagement,
        fuzzy_system
    )
    
    # Evaluate
    from sklearn.metrics import accuracy_score, f1_score, classification_report
    
    val_labels = val_df['PRIORITY_ENCODED'].values
    
    accuracy = accuracy_score(val_labels, val_predictions)
    f1_macro = f1_score(val_labels, val_predictions, average='macro')
    f1_weighted = f1_score(val_labels, val_predictions, average='weighted')
    
    logger.info("\n" + "=" * 80)
    logger.info("FUZZY SYSTEM VALIDATION RESULTS")
    logger.info("=" * 80)
    logger.info(f"\nAccuracy:    {accuracy:.4f}")
    logger.info(f"F1-Macro:    {f1_macro:.4f}")
    logger.info(f"F1-Weighted: {f1_weighted:.4f}")
    
    # Classification report
    class_names = ['Trivial', 'Minor', 'Major', 'Critical', 'Blocker']
    logger.info("\nClassification Report:")
    logger.info("\n" + classification_report(val_labels, val_predictions, target_names=class_names))
    
    # Save predictions
    results = {
        'model': 'FuzzySystem',
        'accuracy': accuracy,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'predictions': val_predictions.tolist(),
        'true_labels': val_labels.tolist()
    }
    
    import json
    with open(MODELS_DIR / "fuzzy_val_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info("\n✓ Fuzzy system training complete!")
    logger.info(f"✓ Results saved to: {MODELS_DIR / 'fuzzy_val_results.json'}")
    
    return fuzzy_system, results


if __name__ == "__main__":
    fuzzy_system, results = main()
