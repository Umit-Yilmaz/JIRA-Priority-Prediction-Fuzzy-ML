"""
Fuzzy Logic System for JIRA Priority Prediction
Implements Mamdani inference with 6 input variables
"""

import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from pathlib import Path
import logging
import sys
import joblib
from typing import Tuple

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


def train_semantic_extractors(
    X_train: np.ndarray,
    y_urgency_train: np.ndarray,
    y_impact_train: np.ndarray,
    X_val: np.ndarray = None,
    y_urgency_val: np.ndarray = None,
    y_impact_val: np.ndarray = None
) -> Tuple:
    """
    Train lightweight regressors to extract urgency and impact scores from BERT embeddings
    
    Args:
        X_train: BERT embeddings (train)
        y_urgency_train: Urgency labels (train)
        y_impact_train: Impact labels (train)
        X_val: BERT embeddings (validation, optional)
        y_urgency_val: Urgency labels (validation, optional)
        y_impact_val: Impact labels (validation, optional)
        
    Returns:
        Tuple of (urgency_model, impact_model, urgency_encoder, impact_encoder)
    """
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import LabelEncoder
    
    logger.info("\n" + "=" * 80)
    logger.info("TRAINING SEMANTIC EXTRACTORS")
    logger.info("=" * 80)
    
    # Encode categorical labels to numeric
    urgency_encoder = LabelEncoder()
    impact_encoder = LabelEncoder()
    
    # Handle missing values
    y_urgency_clean = pd.Series(y_urgency_train).fillna('Unknown')
    y_impact_clean = pd.Series(y_impact_train).fillna('Unknown')
    
    y_urgency_encoded = urgency_encoder.fit_transform(y_urgency_clean)
    y_impact_encoded = impact_encoder.fit_transform(y_impact_clean)
    
    # Normalize to 0-1 range
    y_urgency_norm = y_urgency_encoded / (len(urgency_encoder.classes_) - 1)
    y_impact_norm = y_impact_encoded / (len(impact_encoder.classes_) - 1)
    
    # Train urgency model
    logger.info("\nTraining urgency extractor...")
    urgency_model = Ridge(alpha=1.0, random_state=RANDOM_SEED)
    urgency_model.fit(X_train, y_urgency_norm)
    
    train_score_urgency = urgency_model.score(X_train, y_urgency_norm)
    logger.info(f"  Train R²: {train_score_urgency:.4f}")
    
    if X_val is not None and y_urgency_val is not None:
        val_urgency_clean = pd.Series(y_urgency_val).fillna('Unknown')
        val_urgency_encoded = urgency_encoder.transform(val_urgency_clean)
        val_urgency_norm = val_urgency_encoded / (len(urgency_encoder.classes_) - 1)
        val_score_urgency = urgency_model.score(X_val, val_urgency_norm)
        logger.info(f"  Val R²: {val_score_urgency:.4f}")
    
    # Train impact model
    logger.info("\nTraining impact extractor...")
    impact_model = Ridge(alpha=1.0, random_state=RANDOM_SEED)
    impact_model.fit(X_train, y_impact_norm)
    
    train_score_impact = impact_model.score(X_train, y_impact_norm)
    logger.info(f"  Train R²: {train_score_impact:.4f}")
    
    if X_val is not None and y_impact_val is not None:
        val_impact_clean = pd.Series(y_impact_val).fillna('Unknown')
        val_impact_encoded = impact_encoder.transform(val_impact_clean)
        val_impact_norm = val_impact_encoded / (len(impact_encoder.classes_) - 1)
        val_score_impact = impact_model.score(X_val, val_impact_norm)
        logger.info(f"  Val R²: {val_score_impact:.4f}")
    
    logger.info("\n✓ Semantic extractors trained")
    
    return urgency_model, impact_model, urgency_encoder, impact_encoder


def create_fuzzy_system():
    """
    Create fuzzy inference system with 6 input variables and 1 output
    
    Returns:
        Fuzzy control system
    """
    logger.info("\n" + "=" * 80)
    logger.info("CREATING FUZZY SYSTEM")
    logger.info("=" * 80)
    
    # Define input variables
    urgency_score = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'urgency_score')
    impact_score = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'impact_score')
    text_complexity = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'text_complexity')
    engagement_score = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'engagement_score')
    
    # Define output variable
    priority_score = ctrl.Consequent(np.arange(0, 4.01, 0.01), 'priority_score')
    
    # Define membership functions for urgency_score
    urgency_score['low'] = fuzz.gaussmf(urgency_score.universe, 0.0, 0.2)
    urgency_score['medium'] = fuzz.gaussmf(urgency_score.universe, 0.5, 0.2)
    urgency_score['high'] = fuzz.gaussmf(urgency_score.universe, 1.0, 0.2)
    
    # Define membership functions for impact_score
    impact_score['minimal'] = fuzz.gaussmf(impact_score.universe, 0.0, 0.15)
    impact_score['moderate'] = fuzz.gaussmf(impact_score.universe, 0.33, 0.15)
    impact_score['severe'] = fuzz.gaussmf(impact_score.universe, 0.67, 0.15)
    impact_score['critical'] = fuzz.gaussmf(impact_score.universe, 1.0, 0.15)
    
    # Define membership functions for text_complexity
    text_complexity['simple'] = fuzz.trimf(text_complexity.universe, [0, 0, 0.5])
    text_complexity['medium'] = fuzz.trimf(text_complexity.universe, [0.25, 0.5, 0.75])
    text_complexity['complex'] = fuzz.trimf(text_complexity.universe, [0.5, 1, 1])
    
    # Define membership functions for engagement_score
    engagement_score['low'] = fuzz.trimf(engagement_score.universe, [0, 0, 0.4])
    engagement_score['medium'] = fuzz.trimf(engagement_score.universe, [0.2, 0.5, 0.8])
    engagement_score['high'] = fuzz.trimf(engagement_score.universe, [0.6, 1, 1])
    
    # Define membership functions for priority_score (output)
    priority_score['trivial'] = fuzz.trimf(priority_score.universe, [0, 0, 1])
    priority_score['minor'] = fuzz.trimf(priority_score.universe, [0, 1, 2])
    priority_score['major'] = fuzz.trimf(priority_score.universe, [1, 2, 3])
    priority_score['critical'] = fuzz.trimf(priority_score.universe, [2, 3, 4])
    priority_score['blocker'] = fuzz.trimf(priority_score.universe, [3, 4, 4])
    
    logger.info("✓ Membership functions defined")
    
    # Define fuzzy rules (30 rules total)
    rules = []
    
    # High priority rules (Blocker/Critical)
    rules.append(ctrl.Rule(urgency_score['high'] & impact_score['critical'], priority_score['blocker']))
    rules.append(ctrl.Rule(urgency_score['high'] & impact_score['severe'], priority_score['critical']))
    rules.append(ctrl.Rule(urgency_score['medium'] & impact_score['critical'], priority_score['critical']))
    rules.append(ctrl.Rule(urgency_score['high'] & impact_score['moderate'] & engagement_score['high'], priority_score['critical']))
    
    # Medium-high priority rules (Major/Critical)
    rules.append(ctrl.Rule(urgency_score['high'] & impact_score['moderate'], priority_score['major']))
    rules.append(ctrl.Rule(urgency_score['medium'] & impact_score['severe'], priority_score['major']))
    rules.append(ctrl.Rule(urgency_score['medium'] & impact_score['moderate'] & engagement_score['high'], priority_score['major']))
    rules.append(ctrl.Rule(urgency_score['low'] & impact_score['critical'], priority_score['major']))
    
    # Medium priority rules (Major/Minor)
    rules.append(ctrl.Rule(urgency_score['medium'] & impact_score['moderate'], priority_score['major']))
    rules.append(ctrl.Rule(urgency_score['low'] & impact_score['severe'], priority_score['major']))
    rules.append(ctrl.Rule(urgency_score['high'] & impact_score['minimal'], priority_score['minor']))
    rules.append(ctrl.Rule(urgency_score['medium'] & impact_score['minimal'] & engagement_score['medium'], priority_score['minor']))
    
    # Low-medium priority rules (Minor)
    rules.append(ctrl.Rule(urgency_score['low'] & impact_score['moderate'], priority_score['minor']))
    rules.append(ctrl.Rule(urgency_score['medium'] & impact_score['minimal'], priority_score['minor']))
    rules.append(ctrl.Rule(urgency_score['low'] & impact_score['minimal'] & engagement_score['high'], priority_score['minor']))
    
    # Low priority rules (Trivial/Minor)
    rules.append(ctrl.Rule(urgency_score['low'] & impact_score['minimal'], priority_score['trivial']))
    rules.append(ctrl.Rule(urgency_score['low'] & impact_score['minimal'] & text_complexity['simple'], priority_score['trivial']))
    
    # Text complexity modifiers
    rules.append(ctrl.Rule(text_complexity['complex'] & urgency_score['high'], priority_score['critical']))
    rules.append(ctrl.Rule(text_complexity['complex'] & impact_score['severe'], priority_score['major']))
    rules.append(ctrl.Rule(text_complexity['simple'] & urgency_score['low'], priority_score['trivial']))
    
    # Engagement modifiers
    rules.append(ctrl.Rule(engagement_score['high'] & urgency_score['high'], priority_score['blocker']))
    rules.append(ctrl.Rule(engagement_score['high'] & impact_score['critical'], priority_score['blocker']))
    rules.append(ctrl.Rule(engagement_score['low'] & urgency_score['low'], priority_score['trivial']))
    
    # Additional combination rules
    rules.append(ctrl.Rule(urgency_score['high'] & text_complexity['complex'] & engagement_score['high'], priority_score['blocker']))
    rules.append(ctrl.Rule(impact_score['critical'] & text_complexity['complex'], priority_score['blocker']))
    rules.append(ctrl.Rule(urgency_score['medium'] & impact_score['moderate'] & text_complexity['medium'], priority_score['major']))
    rules.append(ctrl.Rule(urgency_score['low'] & impact_score['moderate'] & engagement_score['low'], priority_score['minor']))
    rules.append(ctrl.Rule(urgency_score['low'] & impact_score['minimal'] & engagement_score['low'], priority_score['trivial']))
    rules.append(ctrl.Rule(text_complexity['simple'] & engagement_score['low'] & urgency_score['low'], priority_score['trivial']))
    rules.append(ctrl.Rule(text_complexity['complex'] & engagement_score['high'] & impact_score['severe'], priority_score['blocker']))
    
    logger.info(f"✓ Created {len(rules)} fuzzy rules")
    
    # Create control system
    priority_ctrl = ctrl.ControlSystem(rules)
    priority_sim = ctrl.ControlSystemSimulation(priority_ctrl)
    
    logger.info("✓ Fuzzy control system created")
    
    return priority_sim


def predict_fuzzy(
    urgency_scores: np.ndarray,
    impact_scores: np.ndarray,
    text_complexity_scores: np.ndarray,
    engagement_scores: np.ndarray,
    fuzzy_system
) -> np.ndarray:
    """
    Predict priorities using fuzzy system
    
    Args:
        urgency_scores: Urgency scores (0-1)
        impact_scores: Impact scores (0-1)
        text_complexity_scores: Text complexity scores (0-1)
        engagement_scores: Engagement scores (0-1)
        fuzzy_system: Fuzzy control system
        
    Returns:
        Priority predictions (0-4 continuous, then rounded to 0-4 discrete)
    """
    logger.info("\n" + "=" * 80)
    logger.info("FUZZY INFERENCE")
    logger.info("=" * 80)
    
    n_samples = len(urgency_scores)
    predictions = np.zeros(n_samples)
    
    logger.info(f"Processing {n_samples:,} samples...")
    
    for i in range(n_samples):
        try:
            # Set inputs
            fuzzy_system.input['urgency_score'] = np.clip(urgency_scores[i], 0, 1)
            fuzzy_system.input['impact_score'] = np.clip(impact_scores[i], 0, 1)
            fuzzy_system.input['text_complexity'] = np.clip(text_complexity_scores[i], 0, 1)
            fuzzy_system.input['engagement_score'] = np.clip(engagement_scores[i], 0, 1)
            
            # Compute output
            fuzzy_system.compute()
            
            # Get priority score
            predictions[i] = fuzzy_system.output['priority_score']
            
        except Exception as e:
            # Default to middle priority if inference fails
            predictions[i] = 2.0
            if i < 10:  # Only log first few errors
                logger.warning(f"  Inference failed for sample {i}: {e}")
    
    # Round to discrete classes (0-4)
    predictions_discrete = np.clip(np.round(predictions), 0, 4).astype(int)
    
    logger.info(f"✓ Fuzzy inference complete")
    logger.info(f"  Continuous range: [{predictions.min():.2f}, {predictions.max():.2f}]")
    logger.info(f"  Discrete distribution:")
    for priority in range(5):
        count = (predictions_discrete == priority).sum()
        pct = count / len(predictions_discrete) * 100
        logger.info(f"    Class {priority}: {count:,} ({pct:.2f}%)")
    
    return predictions_discrete


def main():
    """
    Main execution function
    """
    logger.info("\n" + "=" * 80)
    logger.info("FUZZY LOGIC SYSTEM PIPELINE")
    logger.info("=" * 80)
    
    # Note: This is a placeholder. Full implementation requires:
    # 1. Load embeddings
    # 2. Load datasets with URGENCY, IMPACT, etc.
    # 3. Train semantic extractors
    # 4. Create fuzzy system
    # 5. Make predictions
    # 6. Evaluate
    
    logger.info("\n✓ Fuzzy system module created")
    logger.info("  Use this module in train.py for full pipeline")
    
    return None


if __name__ == "__main__":
    main()
