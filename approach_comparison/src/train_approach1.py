"""
Approach 1: Pure Fuzzy System (Direct Categorical Features)
No BERT embeddings - uses only categorical and statistical features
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
    APPROACH1_DIR, RANDOM_SEED,
    setup_logging
)
from utils import set_random_seed

logger = setup_logging()
set_random_seed(RANDOM_SEED)


def create_pure_fuzzy_system():
    """
    Create fuzzy system using only direct categorical and statistical features
    No BERT embeddings required
    
    Returns:
        Fuzzy control system simulation
    """
    import skfuzzy as fuzz
    from skfuzzy import control as ctrl
    
    logger.info("\n" + "=" * 80)
    logger.info("CREATING PURE FUZZY SYSTEM (Direct Features)")
    logger.info("=" * 80)
    
    # Define input variables (all normalized to [0, 1])
    urgency_cat = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'urgency_categorical')
    impact_cat = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'impact_categorical')
    text_complexity = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'text_complexity')
    engagement = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'engagement_score')
    word_count_norm = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'word_count_norm')
    sentence_count_norm = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'sentence_count_norm')
    
    # Define output variable with EXPANDED range [0, 4.5] and OVERLAPPING triangular functions
    priority_score = ctrl.Consequent(np.arange(0, 4.51, 0.01), 'priority_score')
    
    # Triangular membership functions for inputs (with overlap)
    for var in [urgency_cat, impact_cat, text_complexity, engagement, word_count_norm, sentence_count_norm]:
        var['low'] = fuzz.trimf(var.universe, [0, 0, 0.5])
        var['medium'] = fuzz.trimf(var.universe, [0.2, 0.5, 0.8])
        var['high'] = fuzz.trimf(var.universe, [0.5, 1.0, 1.0])
    
    # Output membership functions - OVERLAPPING triangular
    priority_score['trivial'] = fuzz.trimf(priority_score.universe, [0, 0, 1.5])
    priority_score['minor'] = fuzz.trimf(priority_score.universe, [0.5, 1.5, 2.5])
    priority_score['major'] = fuzz.trimf(priority_score.universe, [1.5, 2.5, 3.5])
    priority_score['critical'] = fuzz.trimf(priority_score.universe, [2.5, 3.5, 4.5])
    priority_score['blocker'] = fuzz.trimf(priority_score.universe, [3.5, 4.5, 4.5])
    
    logger.info("✓ Membership functions defined (triangular with overlap)")
    
    # Define fuzzy rules (30 rules)
    rules = []
    
    # High urgency + High impact = Critical/Blocker
    rules.append(ctrl.Rule(urgency_cat['high'] & impact_cat['high'], priority_score['blocker']))
    rules.append(ctrl.Rule(urgency_cat['high'] & impact_cat['medium'], priority_score['critical']))
    rules.append(ctrl.Rule(urgency_cat['medium'] & impact_cat['high'], priority_score['critical']))
    
    # High urgency/impact + high engagement = Critical
    rules.append(ctrl.Rule(urgency_cat['high'] & engagement['high'], priority_score['critical']))
    rules.append(ctrl.Rule(impact_cat['high'] & engagement['high'], priority_score['critical']))
    
    # Medium urgency + Medium impact = Major
    rules.append(ctrl.Rule(urgency_cat['medium'] & impact_cat['medium'], priority_score['major']))
    rules.append(ctrl.Rule(urgency_cat['high'] & impact_cat['low'], priority_score['major']))
    rules.append(ctrl.Rule(urgency_cat['low'] & impact_cat['high'], priority_score['major']))
    
    # Low urgency + Low impact = Trivial/Minor
    rules.append(ctrl.Rule(urgency_cat['low'] & impact_cat['low'], priority_score['trivial']))
    rules.append(ctrl.Rule(urgency_cat['low'] & impact_cat['medium'], priority_score['minor']))
    rules.append(ctrl.Rule(urgency_cat['medium'] & impact_cat['low'], priority_score['minor']))
    
    # Text complexity rules
    rules.append(ctrl.Rule(text_complexity['high'] & urgency_cat['high'], priority_score['critical']))
    rules.append(ctrl.Rule(text_complexity['high'] & urgency_cat['medium'], priority_score['major']))
    rules.append(ctrl.Rule(text_complexity['low'] & urgency_cat['low'], priority_score['trivial']))
    
    # Engagement rules
    rules.append(ctrl.Rule(engagement['high'] & urgency_cat['medium'], priority_score['major']))
    rules.append(ctrl.Rule(engagement['low'] & urgency_cat['low'], priority_score['minor']))
    
    # Word count rules (longer text = potentially more complex)
    rules.append(ctrl.Rule(word_count_norm['high'] & impact_cat['high'], priority_score['critical']))
    rules.append(ctrl.Rule(word_count_norm['high'] & impact_cat['medium'], priority_score['major']))
    rules.append(ctrl.Rule(word_count_norm['low'] & impact_cat['low'], priority_score['minor']))
    
    # Sentence count rules
    rules.append(ctrl.Rule(sentence_count_norm['high'] & urgency_cat['high'], priority_score['critical']))
    rules.append(ctrl.Rule(sentence_count_norm['low'] & urgency_cat['low'], priority_score['trivial']))
    
    # Combined rules (urgency + impact + complexity)
    rules.append(ctrl.Rule(urgency_cat['high'] & impact_cat['high'] & text_complexity['high'], priority_score['blocker']))
    rules.append(ctrl.Rule(urgency_cat['medium'] & impact_cat['medium'] & text_complexity['medium'], priority_score['major']))
    rules.append(ctrl.Rule(urgency_cat['low'] & impact_cat['low'] & text_complexity['low'], priority_score['trivial']))
    
    # Edge cases
    rules.append(ctrl.Rule(urgency_cat['high'] & impact_cat['low'] & engagement['high'], priority_score['major']))
    rules.append(ctrl.Rule(urgency_cat['low'] & impact_cat['high'] & engagement['high'], priority_score['major']))
    rules.append(ctrl.Rule(urgency_cat['medium'] & impact_cat['medium'] & engagement['high'], priority_score['critical']))
    rules.append(ctrl.Rule(urgency_cat['low'] & impact_cat['low'] & engagement['low'], priority_score['trivial']))
    rules.append(ctrl.Rule(urgency_cat['medium'] & impact_cat['low'] & text_complexity['low'], priority_score['minor']))
    rules.append(ctrl.Rule(urgency_cat['low'] & impact_cat['medium'] & text_complexity['low'], priority_score['minor']))
    
    logger.info(f"✓ Created {len(rules)} fuzzy rules")
    
    # Create control system
    priority_ctrl = ctrl.ControlSystem(rules)
    priority_sim = ctrl.ControlSystemSimulation(priority_ctrl)
    
    logger.info("✓ Pure fuzzy control system created")
    
    return priority_sim


def predict_pure_fuzzy(
    urgency_cat: np.ndarray,
    impact_cat: np.ndarray,
    text_complexity: np.ndarray,
    engagement: np.ndarray,
    word_count_norm: np.ndarray,
    sentence_count_norm: np.ndarray,
    fuzzy_system
) -> np.ndarray:
    """
    Make predictions using pure fuzzy system
    
    Args:
        All inputs normalized to [0, 1]
        
    Returns:
        Predictions (0-4)
    """
    logger.info("\n" + "=" * 80)
    logger.info("PURE FUZZY INFERENCE")
    logger.info("=" * 80)
    logger.info(f"Processing {len(urgency_cat):,} samples...")
    
    predictions = []
    
    for i in range(len(urgency_cat)):
        try:
            fuzzy_system.input['urgency_categorical'] = urgency_cat[i]
            fuzzy_system.input['impact_categorical'] = impact_cat[i]
            fuzzy_system.input['text_complexity'] = text_complexity[i]
            fuzzy_system.input['engagement_score'] = engagement[i]
            fuzzy_system.input['word_count_norm'] = word_count_norm[i]
            fuzzy_system.input['sentence_count_norm'] = sentence_count_norm[i]
            
            fuzzy_system.compute()
            score = fuzzy_system.output['priority_score']
            
            # Round to nearest class [0, 4]
            pred = int(np.clip(np.round(score), 0, 4))
            predictions.append(pred)
            
        except Exception as e:
            # Default to Major if fuzzy inference fails
            predictions.append(2)
    
    predictions = np.array(predictions)
    
    logger.info("✓ Pure fuzzy inference complete")
    logger.info(f"  Continuous range: [{predictions.min():.2f}, {predictions.max():.2f}]")
    logger.info(f"  Discrete distribution:")
    for cls in range(5):
        count = np.sum(predictions == cls)
        logger.info(f"    Class {cls}: {count} ({count/len(predictions)*100:.2f}%)")
    
    return predictions


def main():
    """
    Train and evaluate Pure Fuzzy system
    """
    logger.info("\n" + "=" * 80)
    logger.info("APPROACH 1: PURE FUZZY SYSTEM")
    logger.info("=" * 80)
    
    # Load data
    logger.info("\nLoading datasets...")
    train_df = pd.read_csv(TRAIN_CSV_PATH)
    val_df = pd.read_csv(VAL_CSV_PATH)
    
    logger.info(f"  Train: {len(train_df):,} samples")
    logger.info(f"  Val:   {len(val_df):,} samples")
    
    # Extract and normalize features
    logger.info("\nExtracting and normalizing features...")
    
    # URGENCY mapping
    urgency_map = {'Low': 0.2, 'Medium': 0.5, 'High': 0.8}
    train_urgency = train_df['URGENCY'].map(urgency_map).fillna(0.5).values
    val_urgency = val_df['URGENCY'].map(urgency_map).fillna(0.5).values
    
    # IMPACT mapping
    impact_map = {
        'No Critical Affect': 0.1,
        'Affects Some Users': 0.4,
        'Affects Most Users': 0.7,
        'All Business Stop': 0.95
    }
    train_impact = train_df['IMPACT'].map(impact_map).fillna(0.5).values
    val_impact = val_df['IMPACT'].map(impact_map).fillna(0.5).values
    
    # Text complexity (already normalized)
    train_complexity = train_df['text_complexity'].values
    val_complexity = val_df['text_complexity'].values
    
    # Engagement score (already normalized)
    train_engagement = train_df['engagement_score'].values
    val_engagement = val_df['engagement_score'].values
    
    # Word count (normalize)
    max_words = max(train_df['word_count'].max(), val_df['word_count'].max())
    train_word_count = train_df['word_count'].values / max_words
    val_word_count = val_df['word_count'].values / max_words
    
    # Sentence count (normalize)
    max_sentences = max(train_df['sentence_count'].max(), val_df['sentence_count'].max())
    train_sentence_count = train_df['sentence_count'].values / max_sentences
    val_sentence_count = val_df['sentence_count'].values / max_sentences
    
    logger.info("  Features extracted and normalized")
    
    # Create fuzzy system
    logger.info("\nCreating pure fuzzy system...")
    fuzzy_system = create_pure_fuzzy_system()
    
    # Save fuzzy system
    joblib.dump(fuzzy_system, APPROACH1_DIR / "fuzzy_system.pkl")
    logger.info(f"✓ Fuzzy system saved to {APPROACH1_DIR / 'fuzzy_system.pkl'}")
    
    # Make predictions on validation set
    logger.info("\nMaking predictions on validation set...")
    val_predictions = predict_pure_fuzzy(
        val_urgency,
        val_impact,
        val_complexity,
        val_engagement,
        val_word_count,
        val_sentence_count,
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
    logger.info("APPROACH 1: PURE FUZZY - VALIDATION RESULTS")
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
        "Confusion Matrix - Pure Fuzzy System",
        APPROACH1_DIR / "confusion_matrix.png"
    )
    
    # Save results
    results = {
        'approach': 'Pure Fuzzy (Direct Features)',
        'accuracy': float(accuracy),
        'f1_macro': float(f1_macro),
        'f1_weighted': float(f1_weighted),
        'critical_miss_rate': float(critical_miss),
        'predictions': val_predictions.tolist(),
        'true_labels': val_labels.tolist()
    }
    
    with open(APPROACH1_DIR / "results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\n✓ Results saved to {APPROACH1_DIR / 'results.json'}")
    logger.info("✓ Approach 1 (Pure Fuzzy) complete!")
    
    return fuzzy_system, results


if __name__ == "__main__":
    fuzzy_system, results = main()
