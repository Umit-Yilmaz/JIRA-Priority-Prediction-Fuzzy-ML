"""
Approach 4: Pure ML (Statistical Features Only)
No BERT, No CNN, No Fuzzy - Just hand-crafted statistical features + LazyPredict
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import sys
import json

# Add src to path
sys.path.append(str(Path(__file__).parent))
from config import (
    TRAIN_CSV_PATH, VAL_CSV_PATH,
    APPROACH4_DIR, RANDOM_SEED,
    setup_logging
)
from utils import set_random_seed, plot_confusion_matrix

logger = setup_logging()
set_random_seed(RANDOM_SEED)


def extract_statistical_features(df: pd.DataFrame, fit_mode=True):
    """
    Extract 12 statistical features (no BERT, no Fuzzy)
    
    Features:
    - URGENCY (one-hot): 3 features
    - IMPACT (one-hot): 4 features
    - word_count, sentence_count, text_complexity, engagement_score, description_length: 5 features
    
    Returns:
        12-dimensional feature matrix
    """
    logger.info("\nExtracting statistical features...")
    
    features = []
    
    # 1. One-hot encode URGENCY (Low/Medium/High)
    urgency_dummies = pd.get_dummies(df['URGENCY'], prefix='urgency', dtype=float)
    # Ensure all categories exist
    for cat in ['urgency_High', 'urgency_Low', 'urgency_Medium']:
        if cat not in urgency_dummies.columns:
            urgency_dummies[cat] = 0.0
    urgency_dummies = urgency_dummies[['urgency_Low', 'urgency_Medium', 'urgency_High']]
    features.append(urgency_dummies)
    
    # 2. One-hot encode IMPACT (4 levels)
    impact_dummies = pd.get_dummies(df['IMPACT'], prefix='impact', dtype=float)
    # Ensure all categories exist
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
    
    # 3. Statistical features (already computed in preprocessing)
    stat_features = df[['word_count', 'sentence_count', 'text_complexity', 
                        'engagement_score']].copy()
    
    # Add description length
    stat_features['description_length'] = df['DESCRIPTION'].fillna('').str.len()
    
    features.append(stat_features)
    
    # Combine all features
    X = pd.concat(features, axis=1)
    
    logger.info(f"  Feature shape: {X.shape}")
    logger.info(f"  Feature columns: {list(X.columns)}")
    
    return X.values


def main():
    """
    Train and evaluate Pure ML approach
    """
    logger.info("\n" + "=" * 80)
    logger.info("APPROACH 4: PURE ML (STATISTICAL FEATURES ONLY)")
    logger.info("=" * 80)
    
    # Load data
    logger.info("\nLoading datasets...")
    train_df = pd.read_csv(TRAIN_CSV_PATH)
    val_df = pd.read_csv(VAL_CSV_PATH)
    
    logger.info(f"  Train: {len(train_df):,} samples")
    logger.info(f"  Val:   {len(val_df):,} samples")
    
    # Extract statistical features
    train_features = extract_statistical_features(train_df, fit_mode=True)
    val_features = extract_statistical_features(val_df, fit_mode=False)
    
    train_y = train_df['PRIORITY_ENCODED'].values
    val_y = val_df['PRIORITY_ENCODED'].values
    
    logger.info(f"\n  Train features: {train_features.shape}")
    logger.info(f"  Val features: {val_features.shape}")
    
    # Run LazyPredict
    logger.info("\nRunning LazyPredict on statistical features...")
    
    try:
        from lazypredict.Supervised import LazyClassifier
        
        clf = LazyClassifier(verbose=0, ignore_warnings=True)
        models, predictions = clf.fit(train_features, val_features, train_y, val_y)
        
        logger.info("\n✓ LazyPredict completed!")
        logger.info(f"\nTested {len(models)} models")
        
        # Display top 5
        logger.info("\n" + "=" * 80)
        logger.info("TOP 5 MODELS (Statistical Features)")
        logger.info("=" * 80)
        
        top_models = models.sort_values('Accuracy', ascending=False).head(5)
        
        for idx, (model_name, row) in enumerate(top_models.iterrows(), 1):
            logger.info(f"\n{idx}. {model_name}")
            logger.info(f"   Accuracy: {row['Accuracy']:.4f}")
            logger.info(f"   F1 Score: {row.get('F1 Score', 'N/A')}")
        
        # Save LazyPredict results
        models.to_csv(APPROACH4_DIR / "lazypredict_results.csv")
        logger.info(f"\n✓ LazyPredict results saved")
        
        # Get best model
        best_model_name = models.sort_values('Accuracy', ascending=False).index[0]
        best_accuracy = models.loc[best_model_name, 'Accuracy']
        best_f1 = models.loc[best_model_name, 'F1 Score']
        
        # Get predictions from best model
        from sklearn.metrics import classification_report, confusion_matrix
        
        # Re-train best model to get predictions
        logger.info(f"\nTraining best model ({best_model_name}) for evaluation...")
        
        # Import the best model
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
            # Default to LogisticRegression
            from sklearn.linear_model import LogisticRegression
            best_clf = LogisticRegression(random_state=RANDOM_SEED, max_iter=1000)
        
        best_clf.fit(train_features, train_y)
        val_predictions = best_clf.predict(val_features)
        
        # Classification report
        logger.info("\n" + "=" * 80)
        logger.info("APPROACH 4: PURE ML - VALIDATION RESULTS")
        logger.info("=" * 80)
        
        from sklearn.metrics import accuracy_score, f1_score
        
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
            title="Approach 4: Pure ML (Statistical Features)",
            save_path=APPROACH4_DIR / "confusion_matrix.png"
        )
        
        # Save results
        results = {
            'approach': 'Pure ML (Statistical Features)',
            'best_model': best_model_name,
            'accuracy': float(accuracy),
            'f1_weighted': float(f1_weighted),
            'f1_macro': float(f1_macro),
            'num_models_tested': len(models),
            'num_features': train_features.shape[1],
            'feature_types': 'urgency(3) + impact(4) + statistical(5) = 12 features'
        }
        
        with open(APPROACH4_DIR / "results.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"\n✓ Results saved to {APPROACH4_DIR / 'results.json'}")
        logger.info("✓ Approach 4 (Pure ML) complete!")
        
        return results
        
    except Exception as e:
        logger.error(f"Error in LazyPredict: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    results = main()
