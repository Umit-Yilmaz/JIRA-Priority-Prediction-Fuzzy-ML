import argparse
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from imblearn.under_sampling import RandomUnderSampler
from scipy.sparse import hstack
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import load_data, preprocess_data
from fuzzy_logic import FuzzyFeatureGenerator

def save_results(experiment_name, y_true, y_pred, labels, output_dir='experiments'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # Metrics
    report = classification_report(y_true, y_pred, target_names=labels, output_dict=True)
    acc = accuracy_score(y_true, y_pred)
    
    print(f"Accuracy: {acc:.4f}")
    
    # Save metrics
    results = pd.DataFrame(report).transpose()
    results.to_csv(os.path.join(output_dir, f'{experiment_name}_results.csv'))
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels)
    plt.title(f'Confusion Matrix - {experiment_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(os.path.join(output_dir, f'{experiment_name}_confusion_matrix.png'))
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment_type', type=str, choices=['baseline', 'fuzzy'], default='baseline')
    args = parser.parse_args()
    
    print(f"Starting Experiment: {args.experiment_type}")
    
    # Load and Preprocess
    data_path = 'data/jira_data_INFUS.xls'
    if not os.path.exists(data_path):
        # Check parquet
        if os.path.exists(data_path.replace('.xls', '.parquet')):
             data_path = data_path.replace('.xls', '.parquet')
        else:
             print("Data file not found!")
             return

    df = load_data(data_path)
    df = preprocess_data(df)
    
    # Encode Target
    le = LabelEncoder()
    y = le.fit_transform(df['PRIORITY'])
    labels = le.classes_
    print(f"Classes: {labels}")
    
    # Split
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Text Features (TF-IDF)
    print("Vectorizing text...")
    tfidf = TfidfVectorizer(max_features=5000)
    X_train_tfidf = tfidf.fit_transform(X_train_raw['CLEAN_TEXT'])
    X_test_tfidf = tfidf.transform(X_test_raw['CLEAN_TEXT'])
    
    if args.experiment_type == 'fuzzy':
        print("Generating fuzzy features...")
        fuzzy = FuzzyFeatureGenerator()
        
        # Fit fuzzy sets on training data
        fuzzy.fit(X_train_raw, 'description_length')
        fuzzy.fit(X_train_raw, 'summary_length')
        
        # Transform
        def get_fuzzy_feats(data):
            f1 = fuzzy.transform(data, 'description_length')
            f2 = fuzzy.transform(data, 'summary_length')
            return pd.concat([f1, f2], axis=1).values
            
        X_train_fuzzy = get_fuzzy_feats(X_train_raw)
        X_test_fuzzy = get_fuzzy_feats(X_test_raw)
        
        # Combine
        X_train = hstack([X_train_tfidf, X_train_fuzzy])
        X_test = hstack([X_test_tfidf, X_test_fuzzy])
        print(f"Train Shape (Before Sampling): {X_train.shape}")
        
    else:
        # Baseline: only text
        X_train = X_train_tfidf
        X_test = X_test_tfidf
        print(f"Train Shape (Before Sampling): {X_train.shape}")

    # Undersampling
    print("Applying Random Undersampling...")
    rus = RandomUnderSampler(random_state=42)
    X_train_res, y_train_res = rus.fit_resample(X_train, y_train)
    print(f"Train Shape (After Sampling): {X_train_res.shape}")
    print(f"Class distribution after sampling: {pd.Series(y_train_res).value_counts().to_dict()}")

    # Train
    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train_res, y_train_res)
    
    # Evaluate
    print("Evaluating...")
    y_pred = rf.predict(X_test)
    
    save_results(args.experiment_type, y_test, y_pred, labels)
    
    # Save Model
    joblib.dump(rf, f'experiments/{args.experiment_type}_model.pkl')
    print("Done.")

if __name__ == "__main__":
    main()
