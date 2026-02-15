"""
Configuration file for JIRA Priority Prediction Project
All hyperparameters, paths, and constants
"""

import os
from pathlib import Path

# ============================================================================
# PROJECT PATHS
# ============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = PROJECT_ROOT / "plots"
LOGS_DIR = PROJECT_ROOT / "logs"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

# Create directories if they don't exist
for dir_path in [RAW_DATA_DIR, INTERIM_DATA_DIR, PROCESSED_DATA_DIR, 
                 MODELS_DIR, PLOTS_DIR, LOGS_DIR, EXPERIMENTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Experiment approach directories
APPROACH1_DIR = EXPERIMENTS_DIR / "approach1_pure_fuzzy"
APPROACH2_DIR = EXPERIMENTS_DIR / "approach2_optimized_fuzzy"
APPROACH3_DIR = EXPERIMENTS_DIR / "approach3_hybrid_cnn"
APPROACH4_DIR = EXPERIMENTS_DIR / "approach4_pure_ml"
APPROACH5_DIR = EXPERIMENTS_DIR / "approach5_ml_fuzzy"

for dir_path in [APPROACH1_DIR, APPROACH2_DIR, APPROACH3_DIR, APPROACH4_DIR, APPROACH5_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ============================================================================
# DATA PATHS
# ============================================================================
# Check for data file in multiple locations
import os as _os
_excel_path = r"c:\Users\linux\Desktop\Infus\jira_data_INFUS.xls"
_csv_downloads = r"c:\Users\linux\Downloads\jira_data_INFUS.csv"

if _os.path.exists(_excel_path):
    RAW_EXCEL_PATH = _excel_path
elif _os.path.exists(_csv_downloads):
    RAW_EXCEL_PATH = _csv_downloads  # Will be handled as CSV
else:
    RAW_EXCEL_PATH = _excel_path  # Default, will error if not found

RAW_CSV_PATH = RAW_DATA_DIR / "jira_data.csv"
CLEANED_CSV_PATH = INTERIM_DATA_DIR / "jira_cleaned.csv"

TRAIN_CSV_PATH = PROCESSED_DATA_DIR / "train.csv"
VAL_CSV_PATH = PROCESSED_DATA_DIR / "val.csv"
TEST_CSV_PATH = PROCESSED_DATA_DIR / "test.csv"

# Embedding paths
TRAIN_EMBEDDINGS_PATH = PROCESSED_DATA_DIR / "train_embeddings.npy"
VAL_EMBEDDINGS_PATH = PROCESSED_DATA_DIR / "val_embeddings.npy"
TEST_EMBEDDINGS_PATH = PROCESSED_DATA_DIR / "test_embeddings.npy"

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================
# BERT Models
TURKISH_BERT_MODEL = "emrecan/bert-base-turkish-cased-mean-nli-stsb-tr"
MULTILINGUAL_BERT_MODEL = "paraphrase-multilingual-mpnet-base-v2"
PRIMARY_BERT_MODEL = TURKISH_BERT_MODEL  # Default choice

# Device configuration (auto-detect GPU)
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EMBEDDING_BATCH_SIZE = 32 if DEVICE == "cuda" else 16

# ============================================================================
# DATA PREPROCESSING
# ============================================================================
# Random seed for reproducibility
RANDOM_SEED = 42

# Train/Val/Test split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Priority class mapping
PRIORITY_MAPPING = {
    'Trivial': 0,
    'Minor': 1,
    'Major': 2,
    'Critical': 3,
    'Blocker': 4
}

# Class distribution (from EDA)
PRIORITY_DISTRIBUTION = {
    'Major': 0.626,
    'Minor': 0.257,
    'Critical': 0.052,
    'Trivial': 0.043,
    'Blocker': 0.019
}

# Undersampling target (reduce Major class)
UNDERSAMPLING_STRATEGY = {
    'Major': 0.40,  # Reduce from 62.6% to 40%
    'Minor': 1.0,   # Keep all
    'Critical': 1.0,
    'Trivial': 1.0,
    'Blocker': 1.0
}

# Text preprocessing
MAX_TEXT_LENGTH = 512  # BERT max tokens
TEXT_SEPARATOR = " [SEP] "

# ============================================================================
# FUZZY LOGIC CONFIGURATION
# ============================================================================
# Number of fuzzy rules
NUM_FUZZY_RULES = 30

# Fuzzy input variables
FUZZY_INPUTS = [
    'urgency_score',      # From BERT embeddings
    'impact_score',       # From BERT embeddings
    'urgency_categorical', # From URGENCY column
    'impact_categorical',  # From IMPACT column
    'text_complexity',    # Text statistics
    'engagement_score'    # Comment counts
]

# Fuzzy membership function types
MEMBERSHIP_FUNCTION_TYPE = "gaussian"  # or "triangular"

# Defuzzification method
DEFUZZIFICATION_METHOD = "centroid"  # Mamdani inference

# ============================================================================
# MACHINE LEARNING CONFIGURATION
# ============================================================================
# LazyPredict settings
LAZYPREDICT_VERBOSE = 0
LAZYPREDICT_IGNORE_WARNINGS = True
TOP_N_MODELS = 3  # Select top-3 models for tuning

# Cross-validation
CV_FOLDS = 5

# Hyperparameter tuning
GRID_SEARCH_CV = 3
GRID_SEARCH_SCORING = 'f1_weighted'

# ============================================================================
# EVALUATION METRICS
# ============================================================================
METRICS = [
    'accuracy',
    'f1_macro',
    'f1_weighted',
    'precision_macro',
    'recall_macro',
    'cohen_kappa'
]

# Critical classes (for Critical Miss Rate)
CRITICAL_CLASSES = ['Blocker', 'Critical']

# ============================================================================
# LOGGING
# ============================================================================
LOG_FILE = LOGS_DIR / "pipeline.log"
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# ============================================================================
# EXPERIMENT TRACKING
# ============================================================================
EXPERIMENT_NAME = "jira_priority_prediction"
EXPERIMENT_TIMESTAMP = None  # Will be set at runtime

# ============================================================================
# VISUALIZATION
# ============================================================================
PLOT_STYLE = "seaborn-v0_8-darkgrid"
FIGURE_DPI = 300
FIGURE_SIZE = (12, 8)

# Color palette for priority classes
PRIORITY_COLORS = {
    'Trivial': '#90EE90',   # Light green
    'Minor': '#FFD700',     # Gold
    'Major': '#FFA500',     # Orange
    'Critical': '#FF6347',  # Tomato
    'Blocker': '#DC143C'    # Crimson
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def get_experiment_dir():
    """Create and return experiment directory with timestamp"""
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = EXPERIMENTS_DIR / f"exp_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "logs").mkdir(exist_ok=True)
    (exp_dir / "models").mkdir(exist_ok=True)
    (exp_dir / "plots").mkdir(exist_ok=True)
    return exp_dir

def setup_logging():
    """Setup logging configuration"""
    import logging
    logging.basicConfig(
        level=LOG_LEVEL,
        format=LOG_FORMAT,
        handlers=[
            logging.FileHandler(LOG_FILE),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)
