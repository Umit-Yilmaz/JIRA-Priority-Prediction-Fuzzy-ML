import argparse
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from imblearn.under_sampling import RandomUnderSampler
from lazypredict.Supervised import LazyClassifier
import matplotlib.pyplot as plt

from preprocessing import load_data, preprocess_data

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

def main():
    print("Starting LazyPredict Experiment (Fast Models)...")
    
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
    
    # Feature Extraction (Baseline Text Features)
    print("Vectorizing text...")
    tfidf = TfidfVectorizer(max_features=1000)
    X_tfidf = tfidf.fit_transform(df['CLEAN_TEXT'])
    
    # Split first
    X_train_raw, X_test_raw, y_train_raw, y_test = train_test_split(
        X_tfidf, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Undersample TRAIN data
    print("Applying Random Undersampling to Training Data...")
    rus = RandomUnderSampler(random_state=42)
    X_train_res, y_train_res = rus.fit_resample(X_train_raw, y_train_raw)
    
    print(f"Train Shape: {X_train_res.shape}")
    print(f"Test Shape: {X_test_raw.shape}")
    
    # LazyClassifier
    X_train_dense = X_train_res.toarray()
    X_test_dense = X_test_raw.toarray()
    
    print("Running LazyClassifier... (this may take a while)")
    
    # Fast classifiers
    classifiers = [
        LogisticRegression, SGDClassifier, LinearSVC, BernoulliNB, MultinomialNB,
        DecisionTreeClassifier, RandomForestClassifier, ExtraTreesClassifier,
        LGBMClassifier, XGBClassifier
    ]
    
    clf = LazyClassifier(verbose=0, ignore_warnings=True, custom_metric=None, classifiers=classifiers)
    models, predictions = clf.fit(X_train_dense, X_test_dense, y_train_res, y_test)
    
    print("\n--- LazyPredict Results ---")
    print(models)
    
    # Save results
    output_dir = 'experiments'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    models.to_csv(os.path.join(output_dir, 'lazypredict_results.csv'))
    
    # Top 3
    print("\n--- Top 3 Models ---")
    print(models.head(3))

if __name__ == "__main__":
    main()
