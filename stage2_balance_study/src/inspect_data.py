import pandas as pd
import os

file_path = 'data/jira_data_INFUS.xls'

try:
    print(f"Reading {file_path}...")
    # Try reading with pandas
    # Since it is .xls, we might need xlrd engine if default fails or warns
    df = pd.read_excel(file_path) # pandas usually auto-detects
    
    print("\n--- Data Info ---")
    print(df.info())
    
    print("\n--- First 5 Rows ---")
    print(df.head())
    
    print("\n--- Columns ---")
    print(df.columns.tolist())
    
    print("\n--- Missing Values ---")
    print(df.isnull().sum())

except Exception as e:
    print(f"Error reading file: {e}")
