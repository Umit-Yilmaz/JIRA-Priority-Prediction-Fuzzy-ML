"""
Approach 2: Optimized Fuzzy System
BERT embeddings + Optimized semantic extractors + Expanded defuzzification range
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import sys
import joblib
import json

# Add src to path
sys.path.append(str(Path(__file__).parent))
from config import (
    TRAIN_CSV_PATH, VAL_CSV_PATH,
    TRAIN_EMBEDDINGS_PATH, VAL_EMBEDDINGS_PATH,
    APPROACH2_DIR, RANDOM_SEED,
    setup_logging
)
from utils import set_random_seed

logger = setup_logging()
set_random_seed(RANDOM_SEED)


def train_optimized_semantic_extractors(
    X_train: np.ndarray,
    y_urgency_train: np.ndarray,
    y_impact_train: np.ndarray,
    X_val: np.ndarray = None,
    y_urgency_val: np.ndarray = None,
    y_impact_val: np.ndarray = None
):
    """
    Train OPTIMIZED semantic extractors with regularization
    """
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    
    logger.info("\n" + "=" * 80)
    logger.info("TRAINING OPTIMIZED SEMANTIC EXTRACTORS")
    logger.info("=" * 80)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Encode labels
    urgency_encoder = LabelEncoder()
    impact_encoder = LabelEncoder()
    
    y_urgency_clean = pd.Series(y_urgency_train).fillna('Unknown')
    y_impact_clean = pd.Series(y_impact_train).fillna('Unknown')
    
    y_urgency_encoded = urgency_encoder.fit_transform(y_urgency_clean)
    y_impact_encoded = impact_encoder.fit_transform(y_impact_clean)
    
    # Normalize to [0, 1]
    y_urgency_norm = y_urgency_encoded / (len(urgency_encoder.classes_) - 1)
    y_impact_norm = y_impact_encoded / (len(impact_encoder.classes_) - 1)
    
    # Train with STRONGER regularization
    logger.info("\nTraining urgency extractor (alpha=10.0)...")
    urgency_model = Ridge(alpha=10.0, random_state=RANDOM_SEED)
    urgency_model.fit(X_train_scaled, y_urgency_norm)
    
    train_score_urgency = urgency_model.score(X_train_scaled, y_urgency_norm)
    logger.info(f"  Train R²: {train_score_urgency:.4f}")
    
    if X_val is not None and y_urgency_val is not None:
        X_val_scaled = scaler.transform(X_val)
        val_urgency_clean = pd.Series(y_urgency_val).fillna('Unknown')
        val_urgency_encoded = urgency_encoder.transform(val_urgency_clean)
        val_urgency_norm = val_urgency_encoded / (len(urgency_encoder.classes_) - 1)
        val_score_urgency = urgency_model.score(X_val_scaled, val_urgency_norm)
        logger.info(f"  Val R²: {val_score_urgency:.4f}")
    
    logger.info("\nTraining impact extractor (alpha=10.0)...")
    impact_model = Ridge(alpha=10.0, random_state=RANDOM_SEED)
    impact_model.fit(X_train_scaled, y_impact_norm)
    
    train_score_impact = impact_model.score(X_train_scaled, y_impact_norm)
    logger.info(f"  Train R²: {train_score_impact:.4f}")
    
    if X_val is not None and y_impact_val is not None:
        val_impact_clean = pd.Series(y_impact_val).fillna('Unknown')
        val_impact_encoded = impact_encoder.transform(val_impact_clean)
        val_impact_norm = val_impact_encoded / (len(impact_encoder.classes_) - 1)
        val_score_impact = impact_model.score(X_val_scaled, val_impact_norm)
        logger.info(f"  Val R²: {val_score_impact:.4f}")
    
    logger.info("\n✓ Optimized semantic extractors trained")
    
    return urgency_model, impact_model, urgency_encoder, impact_encoder, scaler


def create_optimized_fuzzy_system():
    """
    Create OPTIMIZED fuzzy system with:
    - Expanded defuzzification range [0, 4.5]
    - Overlapping triangular membership functions
    """
    import skfuzzy as fuzz
    from skfuzzy import control as ctrl
    
    logger.info("\n" + "=" * 80)
    logger.info("CREATING OPTIMIZED FUZZY SYSTEM")
    logger.info("=" * 80)
    
    # Input variables
    urgency_score = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'urgency_score')
    impact_score = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'impact_score')
    text_complexity = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'text_complexity')
    engagement = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'engagement_score')
    
    # EXPANDED output range [0, 4.5]
    priority_score = ctrl.Consequent(np.arange(0, 4.51, 0.01), 'priority_score')
    
    # Triangular membership functions with OVERLAP
    for var in [urgency_score, impact_score, text_complexity, engagement]:
        var['low'] = fuzz.trimf(var.universe, [0, 0, 0.5])
        var['medium'] = fuzz.trimf(var.universe, [0.2, 0.5, 0.8])
        var['high'] = fuzz.trimf(var.universe, [0.5, 1.0, 1.0])
    
    # OVERLAPPING output membership functions
    priority_score['trivial'] = fuzz.trimf(priority_score.universe, [0, 0, 1.5])
    priority_score['minor'] = fuzz.trimf(priority_score.universe, [0.5, 1.5, 2.5])
    priority_score['major'] = fuzz.trimf(priority_score.universe, [1.5, 2.5, 3.5])
    priority_score['critical'] = fuzz.trimf(priority_score.universe, [2.5, 3.5, 4.5])
    priority_score['blocker'] = fuzz.trimf(priority_score.universe, [3.5, 4.5, 4.5])
    
    logger.info("✓ Membership functions defined (triangular with overlap, range [0, 4.5])")
    
    # Fuzzy rules (30 rules)
    rules = []
    
    # High urgency + High impact = Critical/Blocker
    rules.append(ctrl.Rule(urgency_score['high'] & impact_score['high'], priority_score['blocker']))
    rules.append(ctrl.Rule(urgency_score['high'] & impact_score['medium'], priority_score['critical']))
    rules.append(ctrl.Rule(urgency_score['medium'] & impact_score['high'], priority_score['critical']))
    
    # High urgency/impact + high engagement = Critical
    rules.append(ctrl.Rule(urgency_score['high'] & engagement['high'], priority_score['critical']))
    rules.append(ctrl.Rule(impact_score['high'] & engagement['high'], priority_score['critical']))
    
    # Medium urgency + Medium impact = Major
    rules.append(ctrl.Rule(urgency_score['medium'] & impact_score['medium'], priority_score['major']))
    rules.append(ctrl.Rule(urgency_score['high'] & impact_score['low'], priority_score['major']))
    rules.append(ctrl.Rule(urgency_score['low'] & impact_score['high'], priority_score['major']))
    
    # Low urgency + Low impact = Trivial/Minor
    rules.append(ctrl.Rule(urgency_score['low'] & impact_score['low'], priority_score['trivial']))
    rules.append(ctrl.Rule(urgency_score['low'] & impact_score['medium'], priority_score['minor']))
    rules.append(ctrl.Rule(urgency_score['medium'] & impact_score['low'], priority_score['minor']))
    
    # Text complexity rules
    rules.append(ctrl.Rule(text_complexity['high'] & urgency_score['high'], priority_score['critical']))
    rules.append(ctrl.Rule(text_complexity['high'] & urgency_score['medium'], priority_score['major']))
    rules.append(ctrl.Rule(text_complexity['low'] & urgency_score['low'], priority_score['trivial']))
    
    # Engagement rules
    rules.append(ctrl.Rule(engagement['high'] & urgency_score['medium'], priority_score['major']))
    rules.append(ctrl.Rule(engagement['low'] & urgency_score['low'], priority_score['minor']))
    
    # Combined rules
    rules.append(ctrl.Rule(urgency_score['high'] & impact_score['high'] & text_complexity['high'], priority_score['blocker']))
    rules.append(ctrl.Rule(urgency_score['medium'] & impact_score['medium'] & text_complexity['medium'], priority_score['major']))
    rules.append(ctrl.Rule(urgency_score['low'] & impact_score['low'] & text_complexity['low'], priority_score['trivial']))
    
    # Edge cases
    rules.append(ctrl.Rule(urgency_score['high'] & impact_score['low'] & engagement['high'], priority_score['major']))
    rules.append(ctrl.Rule(urgency_score['low'] & impact_score['high'] & engagement['high'], priority_score['major']))
    rules.append(ctrl.Rule(urgency_score['medium'] & impact_score['medium'] & engagement['high'], priority_score['critical']))
    rules.append(ctrl.Rule(urgency_score['low'] & impact_score['low'] & engagement['low'], priority_score['trivial']))
    rules.append(ctrl.Rule(urgency_score['medium'] & impact_score['low'] & text_complexity['low'], priority_score['minor']))
    rules.append(ctrl.Rule(urgency_score['low'] & impact_score['medium'] & text_complexity['low'], priority_score['minor']))
    
    # Additional rules for better coverage
    rules.append(ctrl.Rule(urgency_score['high'] & text_complexity['high'], priority_score['critical']))
    rules.append(ctrl.Rule(impact_score['high'] & text_complexity['high'], priority_score['critical']))
    rules.append(ctrl.Rule(urgency_score['low'] & impact_score['low'] & engagement['medium'], priority_score['minor']))
    rules.append(ctrl.Rule(urgency_score['medium'] & impact_score['medium'] & engagement['low'], priority_score['major']))
    rules.append(ctrl.Rule(urgency_score['high'] & impact_score['medium'] & engagement['high'], priority_score['blocker']))
    rules.append(ctrl.Rule(urgency_score['medium'] & impact_score['high'] & engagement['high'], priority_score['blocker']))
    
    logger.info(f"✓ Created {len(rules)} fuzzy rules")
    
    # Create control system
    priority_ctrl = ctrl.ControlSystem(rules)
    priority_sim = ctrl.ControlSystemSimulation(priority_ctrl)
    
    logger.info("✓ Optimized fuzzy control system created")
    
    return priority_sim


def predict_optimized_fuzzy(
    urgency_scores: np.ndarray,
    impact_scores: np.ndarray,
    text_complexity: np.ndarray,
    engagement: np.ndarray,
    fuzzy_system
) -> np.ndarray:
    """
    Make predictions using optimized fuzzy system
    """
    logger.info("\n" + "=" * 80)
    logger.info("OPTIMIZED FUZZY INFERENCE")
    logger.info("=" * 80)
    logger.info(f"Processing {len(urgency_scores):,} samples...")
    
    predictions = []
    
    for i in range(len(urgency_scores)):
        try:
            # Clip to [0, 1] range
            fuzzy_system.input['urgency_score'] = np.clip(urgency_scores[i], 0, 1)
            fuzzy_system.input['impact_score'] = np.clip(impact_scores[i], 0, 1)
            fuzzy_system.input['text_complexity'] = np.clip(text_complexity[i], 0, 1)
            fuzzy_system.input['engagement_score'] = np.clip(engagement[i], 0, 1)
            
            fuzzy_system.compute()
            score = fuzzy_system.output['priority_score']
            
            # Round to nearest class [0, 4]
            pred = int(np.clip(np.round(score), 0, 4))
            predictions.append(pred)
            
        except Exception as e:
            # Default to Major if fuzzy inference fails
            predictions.append(2)
    
    predictions = np.array(predictions)
    
    logger.info("✓ Optimized fuzzy inference complete")
    logger.info(f"  Continuous range: [{predictions.min():.2f}, {predictions.max():.2f}]")
    logger.info(f"  Discrete distribution:")
    for cls in range(5):
        count = np.sum(predictions == cls)
        logger.info(f"    Class {cls}: {count} ({count/len(predictions)*100:.2f}%)")
    
    return predictions


def main():
    """
    Train and evaluate Optimized Fuzzy system
    """
    logger.info("\n" + "=" * 80)
    logger.info("APPROACH 2: OPTIMIZED FUZZY SYSTEM")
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
    
    # Train optimized semantic extractors
    logger.info("\nTraining optimized semantic extractors...")
    urgency_model, impact_model, urgency_encoder, impact_encoder, scaler = train_optimized_semantic_extractors(
        train_X,
        train_df['URGENCY'].values,
        train_df['IMPACT'].values,
        val_X,
        val_df['URGENCY'].values,
        val_df['IMPACT'].values
    )
    
    # Save extractors
    joblib.dump(urgency_model, APPROACH2_DIR / "urgency_extractor.pkl")
    joblib.dump(impact_model, APPROACH2_DIR / "impact_extractor.pkl")
    joblib.dump(scaler, APPROACH2_DIR / "scaler.pkl")
    logger.info("✓ Semantic extractors saved")
    
    # Extract scores
    logger.info("\nExtracting urgency and impact scores...")
    val_X_scaled = scaler.transform(val_X)
    val_urgency_scores = urgency_model.predict(val_X_scaled)
    val_impact_scores = impact_model.predict(val_X_scaled)
    
    logger.info(f"  Urgency scores: [{val_urgency_scores.min():.3f}, {val_urgency_scores.max():.3f}]")
    logger.info(f"  Impact scores: [{val_impact_scores.min():.3f}, {val_impact_scores.max():.3f}]")
    
    # Get other features
    val_complexity = val_df['text_complexity'].values
    val_engagement = val_df['engagement_score'].values
    
    # Create optimized fuzzy system
    logger.info("\nCreating optimized fuzzy system...")
    fuzzy_system = create_optimized_fuzzy_system()
    
    # Save fuzzy system
    joblib.dump(fuzzy_system, APPROACH2_DIR / "fuzzy_system.pkl")
    logger.info(f"✓ Fuzzy system saved")
    
    # Make predictions
    logger.info("\nMaking predictions on validation set...")
    val_predictions = predict_optimized_fuzzy(
        val_urgency_scores,
        val_impact_scores,
        val_complexity,
        val_engagement,
        fuzzy_system
    )
    
    # Evaluate
    from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
    from utils import calculate_critical_miss_rate, plot_confusion_matrix
    
    val_labels = val_df['PRIORITY_ENCODED'].values
    
    accuracy = accuracy_score(val_labels, val_predictions)
    f1_macro = f1_score(val_labels, val_predictions, average='macro')
    f1_weighted = f1_score(val_labels, val_predictions, average='weighted')
    critical_miss = calculate_critical_miss_rate(val_labels, val_predictions)
    
    logger.info("\n" + "=" * 80)
    logger.info("APPROACH 2: OPTIMIZED FUZZY - VALIDATION RESULTS")
    logger.info("=" * 80)
    logger.info(f"\nAccuracy:          {accuracy:.4f}")
    logger.info(f"F1-Macro:          {f1_macro:.4f}")
    logger.info(f"F1-Weighted:       {f1_weighted:.4f}")
    logger.info(f"Critical Miss Rate: {critical_miss:.4f}")
    
    # Classification report
    class_names = ['Trivial', 'Minor', 'Major', 'Critical', 'Blocker']
    logger.info("\nClassification Report:")
    logger.info("\n" + classification_report(val_labels, val_predictions, target_names=class_names))
    
    # Confusion matrix
    cm = confusion_matrix(val_labels, val_predictions)
    plot_confusion_matrix(
        cm,
        class_names,
        "Confusion Matrix - Optimized Fuzzy System",
        APPROACH2_DIR / "confusion_matrix.png"
    )
    
    # Save results
    results = {
        'approach': 'Optimized Fuzzy (BERT + Expanded Range)',
        'accuracy': float(accuracy),
        'f1_macro': float(f1_macro),
        'f1_weighted': float(f1_weighted),
        'critical_miss_rate': float(critical_miss),
        'predictions': val_predictions.tolist(),
        'true_labels': val_labels.tolist()
    }
    
    with open(APPROACH2_DIR / "results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\n✓ Results saved to {APPROACH2_DIR / 'results.json'}")
    logger.info("✓ Approach 2 (Optimized Fuzzy) complete!")
    
    return fuzzy_system, results


if __name__ == "__main__":
    fuzzy_system, results = main()
