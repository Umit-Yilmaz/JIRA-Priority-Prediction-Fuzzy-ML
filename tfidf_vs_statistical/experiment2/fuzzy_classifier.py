"""
Experiment 2: Fuzzy Classifier
Same Type-1 Mamdani Fuzzy System as Experiment 1, applied to statistical features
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

logger = logging.getLogger(__name__)


def load_config() -> dict:
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def create_fuzzy_system() -> tuple:
    """
    Create Type-1 Mamdani Fuzzy System
    Same as Experiment 1
    """
    logger.info("\nCreating Type-1 Mamdani Fuzzy System...")
    
    # Input variables with triangular membership functions
    urgency = ctrl.Antecedent(np.arange(0, 4, 0.1), 'urgency')
    urgency['unknown'] = fuzz.trimf(urgency.universe, [0, 0, 1])
    urgency['low'] = fuzz.trimf(urgency.universe, [0, 1, 2])
    urgency['medium'] = fuzz.trimf(urgency.universe, [1, 2, 3])
    urgency['high'] = fuzz.trimf(urgency.universe, [2, 3, 3])
    
    impact = ctrl.Antecedent(np.arange(0, 4, 0.1), 'impact')
    impact['unknown'] = fuzz.trimf(impact.universe, [0, 0, 1])
    impact['low'] = fuzz.trimf(impact.universe, [0, 1, 2])
    impact['medium'] = fuzz.trimf(impact.universe, [1, 2, 3])
    impact['high'] = fuzz.trimf(impact.universe, [2, 3, 3])
    
    comment_count = ctrl.Antecedent(np.arange(0, 101, 1), 'comment_count')
    comment_count['low'] = fuzz.trimf(comment_count.universe, [0, 0, 10])
    comment_count['medium'] = fuzz.trimf(comment_count.universe, [5, 20, 40])
    comment_count['high'] = fuzz.trimf(comment_count.universe, [30, 100, 100])
    
    summary_words = ctrl.Antecedent(np.arange(0, 201, 1), 'summary_words')
    summary_words['short'] = fuzz.trimf(summary_words.universe, [0, 0, 10])
    summary_words['medium'] = fuzz.trimf(summary_words.universe, [5, 20, 40])
    summary_words['long'] = fuzz.trimf(summary_words.universe, [30, 200, 200])
    
    priority = ctrl.Consequent(np.arange(0, 5, 0.1), 'priority')
    priority['trivial'] = fuzz.trimf(priority.universe, [0, 0, 1])
    priority['minor'] = fuzz.trimf(priority.universe, [0, 1, 2])
    priority['major'] = fuzz.trimf(priority.universe, [1, 2, 3])
    priority['critical'] = fuzz.trimf(priority.universe, [2, 3, 4])
    priority['blocker'] = fuzz.trimf(priority.universe, [3, 4, 4])
    
    # Fuzzy rules
    rules = [
        ctrl.Rule(urgency['high'] & impact['high'], priority['blocker']),
        ctrl.Rule(urgency['high'] & impact['medium'], priority['critical']),
        ctrl.Rule(urgency['medium'] & impact['high'], priority['critical']),
        ctrl.Rule(urgency['medium'] & impact['medium'], priority['major']),
        ctrl.Rule(urgency['low'] & impact['high'], priority['major']),
        ctrl.Rule(urgency['high'] & impact['low'], priority['major']),
        ctrl.Rule(urgency['low'] & impact['medium'], priority['minor']),
        ctrl.Rule(urgency['medium'] & impact['low'], priority['minor']),
        ctrl.Rule(urgency['low'] & impact['low'], priority['trivial']),
        ctrl.Rule(urgency['unknown'] & comment_count['high'], priority['major']),
        ctrl.Rule(impact['unknown'] & comment_count['high'], priority['major']),
        ctrl.Rule(summary_words['short'] & urgency['high'], priority['critical']),
        ctrl.Rule(summary_words['long'] & urgency['low'], priority['minor']),
    ]
    
    priority_ctrl = ctrl.ControlSystem(rules)
    priority_sim = ctrl.ControlSystemSimulation(priority_ctrl)
    
    logger.info(f"  ✓ Created {len(rules)} fuzzy rules")
    logger.info("  ✓ Using same system as Experiment 1")
    
    return priority_sim, (urgency, impact, comment_count, summary_words), priority


def predict_fuzzy(fuzzy_sim, features: pd.DataFrame) -> np.ndarray:
    """Make predictions using fuzzy system"""
    logger.info("\nMaking fuzzy predictions...")
    
    predictions = []
    
    for idx, row in features.iterrows():
        try:
            fuzzy_sim.input['urgency'] = np.clip(row['URGENCY_ENCODED'], 0, 3)
            fuzzy_sim.input['impact'] = np.clip(row['IMPACT_ENCODED'], 0, 3)
            fuzzy_sim.input['comment_count'] = np.clip(row['COMMENT_COUNT'], 0, 100)
            fuzzy_sim.input['summary_words'] = np.clip(row['summary_word_count'], 0, 200)
            
            fuzzy_sim.compute()
            priority_output = fuzzy_sim.output['priority']
            predicted_class = int(np.round(np.clip(priority_output, 0, 4)))
            predictions.append(predicted_class)
            
        except Exception as e:
            logger.warning(f"Fuzzy inference failed for index {idx}: {e}. Using default class 2.")
            predictions.append(2)
    
    predictions = np.array(predictions)
    logger.info(f"  ✓ Generated {len(predictions)} predictions")
    
    return predictions


def main():
    """Main execution function"""
    logger.info("\n" + "="*60)
    logger.info("Experiment 2: Fuzzy Classifier")
    logger.info("="*60 + "\n")
    
    config = load_config()
    exp2_dir = Path(__file__).parent.parent / config['data']['exp2_dir']
    results_dir = Path(__file__).parent.parent / 'results' / 'experiment2'
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Load validation data
    logger.info("Loading validation data...")
    with open(exp2_dir / 'val_statfeat.pkl', 'rb') as f:
        val_data = pickle.load(f)
    
    X_val = val_data['X']
    y_val = val_data['y']
    
    logger.info(f"✓ Validation set: X={X_val.shape}, y={len(y_val)}")
    
    # Create fuzzy system
    fuzzy_sim, input_vars, output_var = create_fuzzy_system()
    
    # Make predictions
    y_pred = predict_fuzzy(fuzzy_sim, X_val)
    
    # Calculate metrics
    val_metrics = calculate_all_metrics(y_val, y_pred)
    print_metrics_summary(val_metrics, "Fuzzy Classifier - Validation (Experiment 2)")
    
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
    
    logger.info("\n✅ Experiment 2 Fuzzy classifier complete!\n")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()
