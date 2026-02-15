"""
Approach 5: ML + Fuzzy Features
Statistical Features (12) + Fuzzy Features (6) = 18 dimensions
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import sys
import json
import joblib
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Add src to path
sys.path.append(str(Path(__file__).parent))
from config import (
    TRAIN_CSV_PATH, VAL_CSV_PATH,
    APPROACH5_DIR, RANDOM_SEED,
    setup_logging
)
from utils import set_random_seed, plot_confusion_matrix

logger = setup_logging()
set_random_seed(RANDOM_SEED)


def extract_statistical_features(df: pd.DataFrame):
    """
    Extract 12 statistical features (same as Approach 4)
    """
    features = []
    
    # 1. One-hot encode URGENCY
    urgency_dummies = pd.get_dummies(df['URGENCY'], prefix='urgency', dtype=float)
    for cat in ['urgency_High', 'urgency_Low', 'urgency_Medium']:
        if cat not in urgency_dummies.columns:
            urgency_dummies[cat] = 0.0
    urgency_dummies = urgency_dummies[['urgency_Low', 'urgency_Medium', 'urgency_High']]
    features.append(urgency_dummies)
    
    # 2. One-hot encode IMPACT
    impact_dummies = pd.get_dummies(df['IMPACT'], prefix='impact', dtype=float)
    expected_impacts = [
        'impact_All Business Stop',
        'impact_Affects Most Users',
        'impact_Affects Some Users',
        'impact_No Critical Affect'
    ]
    for cat in expected_impacts:
        if cat not in impact_dummies.columns:
            impact_dummies[cat] = 0.0
    impact_dummies = impact_dummies[expected_impacts]
    features.append(impact_dummies)
    
    # 3. Statistical features
    stat_features = df[['word_count', 'sentence_count', 'text_complexity', 
                        'engagement_score']].copy()
    stat_features['description_length'] = df['DESCRIPTION'].fillna('').str.len()
    features.append(stat_features)
    
    X = pd.concat(features, axis=1)
    return X.values


def create_lightweight_fuzzy_system():
    """
    Create lightweight fuzzy system with 4 inputs, 1 output, 16 rules
    """
    logger.info("\n" + "=" * 80)
    logger.info("CREATING LIGHTWEIGHT FUZZY SYSTEM")
    logger.info("=" * 80)
    
    # Define fuzzy variables
    urgency = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'urgency')
    impact = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'impact')
    complexity = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'complexity')
    engagement = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'engagement')
    
    priority_score = ctrl.Consequent(np.arange(0, 4.01, 0.01), 'priority_score')
    
    # Membership functions (triangular with overlap)
    for var in [urgency, impact, complexity, engagement]:
        var['low'] = fuzz.trimf(var.universe, [0, 0, 0.5])
        var['medium'] = fuzz.trimf(var.universe, [0.2, 0.5, 0.8])
        var['high'] = fuzz.trimf(var.universe, [0.5, 1.0, 1.0])
    
    # Output membership functions
    priority_score['trivial'] = fuzz.trimf(priority_score.universe, [0, 0, 1.0])
    priority_score['minor'] = fuzz.trimf(priority_score.universe, [0.5, 1.5, 2.5])
    priority_score['major'] = fuzz.trimf(priority_score.universe, [1.5, 2.5, 3.5])
    priority_score['critical'] = fuzz.trimf(priority_score.universe, [2.5, 3.5, 4.0])
    priority_score['blocker'] = fuzz.trimf(priority_score.universe, [3.5, 4.0, 4.0])
    
    # 16 fuzzy rules (simplified)
    rules = [
        # High urgency + High impact
        ctrl.Rule(urgency['high'] & impact['high'], priority_score['blocker']),
        ctrl.Rule(urgency['high'] & impact['medium'], priority_score['critical']),
        ctrl.Rule(urgency['high'] & impact['low'], priority_score['major']),
        
        # Medium urgency + High impact
        ctrl.Rule(urgency['medium'] & impact['high'], priority_score['critical']),
        ctrl.Rule(urgency['medium'] & impact['medium'], priority_score['major']),
        ctrl.Rule(urgency['medium'] & impact['low'], priority_score['minor']),
        
        # Low urgency + High impact
        ctrl.Rule(urgency['low'] & impact['high'], priority_score['major']),
        ctrl.Rule(urgency['low'] & impact['medium'], priority_score['minor']),
        ctrl.Rule(urgency['low'] & impact['low'], priority_score['trivial']),
        
        # High complexity boosts priority
        ctrl.Rule(complexity['high'] & engagement['high'], priority_score['critical']),
        ctrl.Rule(complexity['high'] & engagement['medium'], priority_score['major']),
        
        # Low complexity reduces priority
        ctrl.Rule(complexity['low'] & engagement['low'], priority_score['trivial']),
        ctrl.Rule(complexity['low'] & engagement['medium'], priority_score['minor']),
        
        # Engagement-based rules
        ctrl.Rule(engagement['high'] & urgency['medium'], priority_score['major']),
        ctrl.Rule(engagement['high'] & urgency['high'], priority_score['critical']),
        ctrl.Rule(engagement['low'] & urgency['low'], priority_score['minor']),
    ]
    
    priority_ctrl = ctrl.ControlSystem(rules)
    priority_sim = ctrl.ControlSystemSimulation(priority_ctrl)
    
    logger.info(f"✓ Created fuzzy system with {len(rules)} rules")
    
    return priority_sim


def normalize_urgency(urgency_str):
    """Map urgency to [0, 1]"""
    mapping = {'Low': 0.2, 'Medium': 0.5, 'High': 0.8}
    return mapping.get(urgency_str, 0.5)


def normalize_impact(impact_str):
    """Map impact to [0, 1]"""
    mapping = {
        'No Critical Affect': 0.1,
        'Affects Some Users': 0.4,
        'Affects Most Users': 0.7,
        'All Business Stop': 0.95
    }
    return mapping.get(impact_str, 0.5)


def extract_fuzzy_features(df: pd.DataFrame, fuzzy_system):
    """
    Extract 6 fuzzy features using lightweight fuzzy system
    
    Returns:
        6-dimensional fuzzy feature matrix
    """
    logger.info("\nExtracting fuzzy features...")
    
    fuzzy_scores = []
    fuzzy_confidences = []
    urgency_fuzzy = []
    impact_fuzzy = []
    complexity_fuzzy = []
    engagement_fuzzy = []
    
    for idx, row in df.iterrows():
        # Normalize inputs
        urg_norm = normalize_urgency(row['URGENCY'])
        imp_norm = normalize_impact(row['IMPACT'])
        comp_norm = row['text_complexity']
        eng_norm = row['engagement_score']
        
        # Store normalized values
        urgency_fuzzy.append(urg_norm)
        impact_fuzzy.append(imp_norm)
        complexity_fuzzy.append(comp_norm)
        engagement_fuzzy.append(eng_norm)
        
        # Fuzzy inference
        try:
            fuzzy_system.input['urgency'] = urg_norm
            fuzzy_system.input['impact'] = imp_norm
            fuzzy_system.input['complexity'] = comp_norm
            fuzzy_system.input['engagement'] = eng_norm
            
            fuzzy_system.compute()
            score = fuzzy_system.output['priority_score']
            
            # Calculate confidence (membership degree)
            confidence = 1.0 - abs(score - round(score))  # Higher when close to integer
            
            fuzzy_scores.append(score)
            fuzzy_confidences.append(confidence)
            
        except Exception as e:
            # Fallback to default
            fuzzy_scores.append(2.0)  # Default to "major"
            fuzzy_confidences.append(0.5)
    
    # Combine 6 fuzzy features
    fuzzy_features = np.column_stack([
        urgency_fuzzy,
        impact_fuzzy,
        complexity_fuzzy,
        engagement_fuzzy,
        fuzzy_scores,
        fuzzy_confidences
    ])
    
    logger.info(f"  Fuzzy features shape: {fuzzy_features.shape}")
    
    return fuzzy_features


def main():
    """
    Train and evaluate ML + Fuzzy approach
    """
    logger.info("\n" + "=" * 80)
    logger.info("APPROACH 5: ML + FUZZY FEATURES")
    logger.info("=" * 80)
    
    # Load data
    logger.info("\nLoading datasets...")
    train_df = pd.read_csv(TRAIN_CSV_PATH)
    val_df = pd.read_csv(VAL_CSV_PATH)
    
    logger.info(f"  Train: {len(train_df):,} samples")
    logger.info(f"  Val:   {len(val_df):,} samples")
    
    # Extract statistical features (12 dims)
    logger.info("\nExtracting statistical features...")
    train_stat = extract_statistical_features(train_df)
    val_stat = extract_statistical_features(val_df)
    
    logger.info(f"  Train statistical: {train_stat.shape}")
    logger.info(f"  Val statistical: {val_stat.shape}")
    
    # Create fuzzy system
    fuzzy_system = create_lightweight_fuzzy_system()
    
    # Save fuzzy system
    joblib.dump(fuzzy_system, APPROACH5_DIR / "fuzzy_system.pkl")
    logger.info("✓ Fuzzy system saved")
    
    # Extract fuzzy features (6 dims)
    train_fuzzy = extract_fuzzy_features(train_df, fuzzy_system)
    val_fuzzy = extract_fuzzy_features(val_df, fuzzy_system)
    
    logger.info(f"  Train fuzzy: {train_fuzzy.shape}")
    logger.info(f"  Val fuzzy: {val_fuzzy.shape}")
    
    # Combine features (12 + 6 = 18 dims)
    logger.info("\nCombining statistical + fuzzy features...")
    train_combined = np.concatenate([train_stat, train_fuzzy], axis=1)
    val_combined = np.concatenate([val_stat, val_fuzzy], axis=1)
    
    logger.info(f"  Train combined: {train_combined.shape}")
    logger.info(f"  Val combined: {val_combined.shape}")
    
    train_y = train_df['PRIORITY_ENCODED'].values
    val_y = val_df['PRIORITY_ENCODED'].values
    
    # Run LazyPredict
    logger.info("\nRunning LazyPredict on combined features...")
    
    try:
        from lazypredict.Supervised import LazyClassifier
        
        clf = LazyClassifier(verbose=0, ignore_warnings=True)
        models, predictions = clf.fit(train_combined, val_combined, train_y, val_y)
        
        logger.info("\n✓ LazyPredict completed!")
        logger.info(f"\nTested {len(models)} models")
        
        # Display top 5
        logger.info("\n" + "=" * 80)
        logger.info("TOP 5 MODELS (Statistical + Fuzzy Features)")
        logger.info("=" * 80)
        
        top_models = models.sort_values('Accuracy', ascending=False).head(5)
        
        for idx, (model_name, row) in enumerate(top_models.iterrows(), 1):
            logger.info(f"\n{idx}. {model_name}")
            logger.info(f"   Accuracy: {row['Accuracy']:.4f}")
            logger.info(f"   F1 Score: {row.get('F1 Score', 'N/A')}")
        
        # Save LazyPredict results
        models.to_csv(APPROACH5_DIR / "lazypredict_results.csv")
        logger.info(f"\n✓ LazyPredict results saved")
        
        # Get best model
        best_model_name = models.sort_values('Accuracy', ascending=False).index[0]
        best_accuracy = models.loc[best_model_name, 'Accuracy']
        
        # Re-train best model for evaluation
        logger.info(f"\nTraining best model ({best_model_name}) for evaluation...")
        
        if best_model_name == 'SVC':
            from sklearn.svm import SVC
            best_clf = SVC(random_state=RANDOM_SEED)
        elif best_model_name == 'RandomForestClassifier':
            from sklearn.ensemble import RandomForestClassifier
            best_clf = RandomForestClassifier(random_state=RANDOM_SEED)
        elif best_model_name == 'LogisticRegression':
            from sklearn.linear_model import LogisticRegression
            best_clf = LogisticRegression(random_state=RANDOM_SEED, max_iter=1000)
        elif best_model_name == 'LGBMClassifier':
            from lightgbm import LGBMClassifier
            best_clf = LGBMClassifier(random_state=RANDOM_SEED, verbose=-1)
        else:
            from sklearn.linear_model import LogisticRegression
            best_clf = LogisticRegression(random_state=RANDOM_SEED, max_iter=1000)
        
        best_clf.fit(train_combined, train_y)
        val_predictions = best_clf.predict(val_combined)
        
        # Evaluation
        from sklearn.metrics import classification_report, accuracy_score, f1_score
        
        logger.info("\n" + "=" * 80)
        logger.info("APPROACH 5: ML + FUZZY - VALIDATION RESULTS")
        logger.info("=" * 80)
        
        accuracy = accuracy_score(val_y, val_predictions)
        f1_weighted = f1_score(val_y, val_predictions, average='weighted')
        f1_macro = f1_score(val_y, val_predictions, average='macro')
        
        logger.info(f"\nAccuracy:          {accuracy:.4f}")
        logger.info(f"F1-Macro:          {f1_macro:.4f}")
        logger.info(f"F1-Weighted:       {f1_weighted:.4f}")
        
        logger.info("\nClassification Report:")
        class_names = ['Trivial', 'Minor', 'Major', 'Critical', 'Blocker']
        logger.info("\n" + classification_report(val_y, val_predictions, target_names=class_names))
        
        # Confusion matrix
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(val_y, val_predictions)
        
        plot_confusion_matrix(
            cm,
            class_names=class_names,
            title="Approach 5: ML + Fuzzy Features",
            save_path=APPROACH5_DIR / "confusion_matrix.png"
        )
        
        # Save results
        results = {
            'approach': 'ML + Fuzzy Features',
            'best_model': best_model_name,
            'accuracy': float(accuracy),
            'f1_weighted': float(f1_weighted),
            'f1_macro': float(f1_macro),
            'num_models_tested': len(models),
            'num_features': train_combined.shape[1],
            'feature_breakdown': 'statistical(12) + fuzzy(6) = 18 features'
        }
        
        with open(APPROACH5_DIR / "results.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"\n✓ Results saved to {APPROACH5_DIR / 'results.json'}")
        logger.info("✓ Approach 5 (ML + Fuzzy) complete!")
        
        return results
        
    except Exception as e:
        logger.error(f"Error in LazyPredict: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    results = main()
