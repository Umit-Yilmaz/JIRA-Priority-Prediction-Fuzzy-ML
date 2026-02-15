import pandas as pd
import os
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split

# Ensure nltk resources are downloaded
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

def load_data(file_path):
    """
    Loads data from Excel or Parquet if cached.
    """
    parquet_path = file_path.replace('.xls', '.parquet')
    
    if os.path.exists(parquet_path):
        print(f"Loading cached data from {parquet_path}...")
        df = pd.read_parquet(parquet_path)
    else:
        print(f"Reading raw data from {file_path}...")
        try:
            df = pd.read_excel(file_path)
            print(f"Caching data to {parquet_path}...")
            df.to_parquet(parquet_path)
        except Exception as e:
            print(f"Error reading file: {e}")
            raise e
    return df

def clean_text(text):
    """
    Basic text cleaning.
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove special characters
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    
    return " ".join(words)

def preprocess_data(df):
    """
    Applies preprocessing steps.
    """
    print("Preprocessing data...")
    
    # Fill NA
    df['SUMMARY'] = df['SUMMARY'].fillna('')
    df['DESCRIPTION'] = df['DESCRIPTION'].fillna('')
    
    # Combine Summary and Description for text features
    df['TEXT'] = df['SUMMARY'] + " " + df['DESCRIPTION']
    
    # Clean Text
    print("Cleaning text...")
    df['CLEAN_TEXT'] = df['TEXT'].apply(clean_text)
    
    # Extract Numerical Features for Fuzzy Logic
    # We use original (uncleaned) length to capture "effort" or "verbosity"
    df['summary_length'] = df['SUMMARY'].apply(len)
    df['description_length'] = df['DESCRIPTION'].apply(len)
    
    # Strict Data Cleaning
    print("Applying strict data cleaning...")
    # Drop rows with missing Priority
    if 'PRIORITY' in df.columns:
        initial_len = len(df)
        df = df.dropna(subset=['PRIORITY'])
        print(f"Dropped {initial_len - len(df)} rows with missing 'PRIORITY'")
        
    # Drop rows with empty Description (after fillna, checks for empty string)
    initial_len = len(df)
    df = df[df['DESCRIPTION'].str.strip() != '']
    print(f"Dropped {initial_len - len(df)} rows with empty 'DESCRIPTION'")
    
    return df

if __name__ == "__main__":
    # Test run
    data_path = 'data/jira_data_INFUS.xls'
    if os.path.exists(data_path):
        df = load_data(data_path)
        df = preprocess_data(df)
        print("Preprocessing complete.")
        print(df[['summary_length', 'description_length', 'PRIORITY']].head())
    else:
        print(f"File not found: {data_path}")
