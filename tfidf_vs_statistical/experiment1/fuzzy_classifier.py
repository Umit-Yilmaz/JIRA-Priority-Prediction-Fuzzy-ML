"""
Experiment 1: Fuzzy Classifier
Type-1 Mamdani Fuzzy Rule-Based System for Priority Prediction

Uses only structured + statistical features (NOT TF-IDF)
- Membership functions: Triangular
- Inference: Min-Max (Mamdani)
- Defuzzification: Centroid
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import yaml
import logging
import sys

sys.path.append(str(Path(__file__).parent.parent))
from utils.metrics import calculate_all_metrics, save_metrics, print_metrics_summary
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


def extract_statistical_features(text_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract statistical text features from SUMMARY and DESCRIPTION
    
    Args:
        text_df: DataFrame with SUMMARY and DESCRIPTION columns
        
    Returns:
        DataFrame with statistical features
    """
    logger.info("Extracting statistical text features...")
    
    features = {}
    
    # SUMMARY features
    features['summary_word_count'] = text_df['SUMMARY'].apply(get_word_count)
    features['summary_char_count'] = text_df['SUMMARY'].apply(get_char_count)
    features['summary_unique_words'] = text_df['SUMMARY'].apply(get_unique_word_count)
    features['summary_contains_digits'] = text_df['SUMMARY'].apply(contains_digits).astype(int)
    features['summary_uppercase_ratio'] = text_df['SUMMARY'].apply(get_uppercase_ratio)
    features['summary_contains_url'] = text_df['SUMMARY'].apply(contains_url).astype(int)
    features['summary_avg_word_length'] = text_df['SUMMARY'].apply(get_avg_word_length)
    features['summary_special_chars'] = text_df['SUMMARY'].apply(get_special_char_count)
    
    # DESCRIPTION features
    features['desc_word_count'] = text_df['DESCRIPTION'].apply(get_word_count)
    features['desc_char_count'] = text_df['DESCRIPTION'].apply(get_char_count)
    features['desc_unique_words'] = text_df['DESCRIPTION'].apply(get_unique_word_count)
    features['desc_contains_digits'] = text_df['DESCRIPTION'].apply(contains_digits).astype(int)
    features['desc_uppercase_ratio'] = text_df['DESCRIPTION'].apply(get_uppercase_ratio)
    features['desc_contains_url'] = text_df['DESCRIPTION'].apply(contains_url).astype(int)
    features['desc_avg_word_length'] = text_df['DESCRIPTION'].apply(get_avg_word_length)
    features['desc_special_chars'] = text_df['DESCRIPTION'].apply(get_special_char_count)
    
    # Additional flag
    features['is_description_empty'] = text_df['DESCRIPTION'].apply(is_text_empty).astype(int)
    
    features_df = pd.DataFrame(features, index=text_df.index)
    
    logger.info(f"  ✓ Extracted {len(features_df.columns)} statistical text features")
    
    return features_df


def create_fuzzy_system() -> tuple:
    """
    Create Type-1 Mamdani Fuzzy System with triangular membership functions
    
    Returns:
        Tuple of (fuzzy_control_system, input_variables, output_variable)
    """
    logger.info("\nCreating Type-1 Mamdani Fuzzy System...")
    
    # Input variables with triangular membership functions
    
    # URGENCY (0=Unknown, 1=Low, 2=Medium, 3=High)
    urgency = ctrl.Antecedent(np.arange(0, 4, 0.1), 'urgency')
    urgency['unknown'] = fuzz.trimf(urgency.universe, [0, 0, 1])
    urgency['low'] = fuzz.trimf(urgency.universe, [0, 1, 2])
    urgency['medium'] = fuzz.trimf(urgency.universe, [1, 2, 3])
    urgency['high'] = fuzz.trimf(urgency.universe, [2, 3, 3])
    
    # IMPACT (0=Unknown, 1=Low, 2=Medium, 3=High)
    impact = ctrl.Antecedent(np.arange(0, 4, 0.1), 'impact')
    impact['unknown'] = fuzz.trimf(impact.universe, [0, 0, 1])
    impact['low'] = fuzz.trimf(impact.universe, [0, 1, 2])
    impact['medium'] = fuzz.trimf(impact.universe, [1, 2, 3])
    impact['high'] = fuzz.trimf(impact.universe, [2, 3, 3])
    
    # COMMENT_COUNT (0-100, capped for fuzzy)
    comment_count = ctrl.Antecedent(np.arange(0, 101, 1), 'comment_count')
    comment_count['low'] = fuzz.trimf(comment_count.universe, [0, 0, 10])
    comment_count['medium'] = fuzz.trimf(comment_count.universe, [5, 20, 40])
    comment_count['high'] = fuzz.trimf(comment_count.universe, [30, 100, 100])
    
    # SUMMARY_WORD_COUNT (0-200, capped)
    summary_words = ctrl.Antecedent(np.arange(0, 201, 1), 'summary_words')
    summary_words['short'] = fuzz.trimf(summary_words.universe, [0, 0, 10])
    summary_words['medium'] = fuzz.trimf(summary_words.universe, [5, 20, 40])
    summary_words['long'] = fuzz.trimf(summary_words.universe, [30, 200, 200])
    
    # Output variable: PRIORITY (0=Trivial, 1=Minor, 2=Major, 3=Critical, 4=Blocker)
    priority = ctrl.Consequent(np.arange(0, 5, 0.1), 'priority')
    priority['trivial'] = fuzz.trimf(priority.universe, [0, 0, 1])
    priority['minor'] = fuzz.trimf(priority.universe, [0, 1, 2])
    priority['major'] = fuzz.trimf(priority.universe, [1, 2, 3])
    priority['critical'] = fuzz.trimf(priority.universe, [2, 3, 4])
    priority['blocker'] = fuzz.trimf(priority.universe, [3, 4, 4])
    
    # Fuzzy rules (expert knowledge)
    rules = [
        # High urgency/impact → High priority
        ctrl.Rule(urgency['high'] & impact['high'], priority['blocker']),
        ctrl.Rule(urgency['high'] & impact['medium'], priority['critical']),
        ctrl.Rule(urgency['medium'] & impact['high'], priority['critical']),
        
        # Medium urgency/impact → Medium priority
        ctrl.Rule(urgency['medium'] & impact['medium'], priority['major']),
        ctrl.Rule(urgency['low'] & impact['high'], priority['major']),
        ctrl.Rule(urgency['high'] & impact['low'], priority['major']),
        
        # Low urgency/impact → Low priority
        ctrl.Rule(urgency['low'] & impact['medium'], priority['minor']),
        ctrl.Rule(urgency['medium'] & impact['low'], priority['minor']),
        ctrl.Rule(urgency['low'] & impact['low'], priority['trivial']),
        
        # Unknown factors with high comments → Higher priority
        ctrl.Rule(urgency['unknown'] & comment_count['high'], priority['major']),
        ctrl.Rule(impact['unknown'] & comment_count['high'], priority['major']),
        
        # Short summary with high urgency → Likely urgent
        ctrl.Rule(summary_words['short'] & urgency['high'], priority['critical']),
        
        # Long detailed summary with low urgency → Lower priority
        ctrl.Rule(summary_words['long'] & urgency['low'], priority['minor']),
    ]
    
    # Create control system
    priority_ctrl = ctrl.ControlSystem(rules)
    priority_sim = ctrl.ControlSystemSimulation(priority_ctrl)
    
    logger.info(f"  ✓ Created {len(rules)} fuzzy rules")
    logger.info("  ✓ Membership functions: Triangular")
    logger.info("  ✓ Inference method: Min-Max (Mamdani)")
    logger.info("  ✓ Defuzzification: Centroid")
    
    return priority_sim, (urgency, impact, comment_count, summary_words), priority


def predict_fuzzy(fuzzy_sim, features: pd.DataFrame) -> np.ndarray:
    """
    Make predictions using fuzzy system
    
    Args:
        fuzzy_sim: Fuzzy control system simulation
        features: Input features DataFrame
        
    Returns:
        Array of predicted priorities (0-4)
    """
    logger.info("\nMaking fuzzy predictions...")
    
    predictions = []
    
    for idx, row in features.iterrows():
        try:
            # Set fuzzy inputs (clip to valid ranges)
            fuzzy_sim.input['urgency'] = np.clip(row['URGENCY_ENCODED'], 0, 3)
            fuzzy_sim.input['impact'] = np.clip(row['IMPACT_ENCODED'], 0, 3)
            fuzzy_sim.input['comment_count'] = np.clip(row['COMMENT_COUNT'], 0, 100)
            fuzzy_sim.input['summary_words'] = np.clip(row['summary_word_count'], 0, 200)
            
            # Compute output
            fuzzy_sim.compute()
            
            # Get crisp output (centroid defuzzification)
            priority_output = fuzzy_sim.output['priority']
            
            # Round to nearest integer class (0-4)
            predicted_class = int(np.round(np.clip(priority_output, 0, 4)))
            predictions.append(predicted_class)
            
        except Exception as e:
            # Fallback to middle class if fuzzy inference fails
            logger.warning(f"Fuzzy inference failed for index {idx}: {e}. Using default class 2.")
            predictions.append(2)
    
    predictions = np.array(predictions)
    logger.info(f"  ✓ Generated {len(predictions)} predictions")
    
    return predictions


def main():
    """Main execution function"""
    logger.info("\n" + "="*60)
    logger.info("Experiment 1: Fuzzy Classifier")
    logger.info("="*60 + "\n")
    
    # Load configuration
    config = load_config()
    exp1_dir = Path(__file__).parent.parent / config['data']['exp1_dir']
    processed_dir = Path(__file__).parent.parent / config['data']['processed_dir']
    results_dir = Path(__file__).parent.parent / 'results' / 'experiment1'
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Load base data with text columns
    logger.info("Loading base data...")
    with open(processed_dir / 'base.pkl', 'rb') as f:
        base_data = pickle.load(f)
    
    text_columns = base_data['text_columns']
    
    # Load validation data to get indices
    with open(exp1_dir / 'val_tfidf.pkl', 'rb') as f:
        val_data = pickle.load(f)
    val_indices = val_data['indices']
    
    # Extract statistical features for validation set
    val_text = text_columns.loc[val_indices]
    stat_features = extract_statistical_features(val_text)
    
    # Get structured features (no TF-IDF)
    structured_cols = [
        'URGENCY_ENCODED', 'IMPACT_ENCODED', 'has_urgency', 'has_impact',
        'created_hour', 'created_day_of_week', 'created_month',
        'is_weekend', 'is_business_hours', 'COMMENT_COUNT', 'COMMENTOR_COUNT'
    ]
    
    # Combine with structured features from val data
    X_val_fuzzy = pd.concat([
        val_data['X'][structured_cols],
        stat_features
    ], axis=1)
    
    y_val = val_data['y']
    
    logger.info(f"✓ Fuzzy input features: {X_val_fuzzy.shape}")
    
    # Create fuzzy system
    fuzzy_sim, input_vars, output_var = create_fuzzy_system()
    
    # Make predictions
    y_pred = predict_fuzzy(fuzzy_sim, X_val_fuzzy)
    
    # Calculate metrics
    val_metrics = calculate_all_metrics(y_val, y_pred)
    print_metrics_summary(val_metrics, "Fuzzy Classifier - Validation")
    
    # Save metrics
    fuzzy_results = {
        'fuzzy_mamdani': {
            'validation_metrics': val_metrics,
            'system_type': 'Type-1 Mamdani',
            'membership_function': 'Triangular',
            'inference_method': 'Min-Max',
            'defuzzification': 'Centroid'
        }
    }
    
    save_metrics(fuzzy_results, results_dir / 'metrics_fuzzy.json')
    
    logger.info("\n✅ Experiment 1 Fuzzy classifier complete!\n")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()
