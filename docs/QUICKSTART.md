# Quick Start Guide

This guide helps you get started quickly with JIRA priority prediction experiments.

## 🚀 30-Second Setup

```bash
# 1. Clone repository
git clone *from github* 
cd JIRA-Priority-Prediction-Fuzzy-ML

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place dataset (see docs/DATASET.md)
# ... obtain jira_data_INFUS.xls ...

# 4. Run recommended experiment (Approach Comparison - Approach 4)
cd approach_comparison
python src/train_approach4.py
```

**Result**: 71.48% accuracy in ~2 minutes! ⭐

## 📋 Prerequisites

- **Python**: 3.8 or higher
- **RAM**: 8 GB minimum, 16 GB recommended
- **Disk**: 2 GB free space
- **OS**: Windows, Linux, or macOS
- **GPU**: Optional (only for Approach Comparison - Approach 3 CNN)


## 📖 Detailed Walkthroughs

### Approach Comparison: Six Approaches Comparison

```bash
cd approach_comparison
mkdir -p data
# Copy jira_data_INFUS.xls to data/

# Recommended: Approach 4 (fastest, good accuracy)
python src/train_approach4.py

# For BERT baseline (slow but highest in Approach Comparison)
python src/data_loader.py
python src/preprocessing.py
python src/features.py  # WARNING: ~53 minutes
python src/train.py
```

**Outputs**: `experiments/approach4_pure_ml/results.json`

### Class Balance Study: Class Balance Study

```bash
cd stage2_balance_study
mkdir -p data
# Copy jira_data_INFUS.xls to data/

# Run balanced experiment
python src/preprocessing.py  # Creates undersampled balanced dataset
python src/train.py          # Trains baseline vs fuzzy
python src/train_lazy.py     # Evaluates with LazyPredict
```

**Key Finding**: Fuzzy features give accuracy

### TF-IDF vs Statistical: Production-Ready (TF-IDF vs Statistical)

```bash
cd tfidf_vs_statistical
# Copy jira_data_INFUS.xls to root of stage3

# Option 1: Run full pipeline (both experiments)
python run_pipeline.py  # ~30-40 minutes

# Option 2: Run Experiment 2 only (Statistical - Recommended)
python preprocessing/data_loader.py
python preprocessing/feature_engineer.py
python experiment2/stat_feature_extractor.py
python experiment2/smote_balancer.py
python experiment2/train_ml.py  
```

**Production Choice**: Experiment 2 (Statistical) 
## 🔧 Common Issues & Solutions

### Issue 1: ModuleNotFoundError
```bash
# Solution: Install dependencies
pip install -r requirements.txt

# Or install individually
pip install scikit-learn xgboost scikit-fuzzy
```

### Issue 2: FileNotFoundError (Dataset)
```bash
# Ensure dataset is in correct location:
# Approach Comparison: approach_comparison/data/jira_data_INFUS.xls
# Class Balance Study: stage2_balance_study/data/jira_data_INFUS.xls
# TF-IDF vs Statistical: tfidf_vs_statistical/jira_data_INFUS.xls

# Check file exists
ls -la approach_comparison/data/  # Linux/Mac
dir approach_comparison\data\     # Windows
```

### Issue 3: Out of Memory (BERT)
```bash
# BERT embeddings require ~8GB RAM
# Solution 1: Close other applications
# Solution 2: Use Approach 4 instead (no BERT)
# Solution 3: Reduce batch size in features.py
```

### Issue 4: LazyPredict Warnings
```bash
# LazyPredict may show sklearn warnings - these are safe to ignore
# Or suppress with:
import warnings
warnings.filterwarnings('ignore')
```

## 📊 Viewing Results

### JSON Results
```python
import json
with open('experiments/approach4_pure_ml/results.json') as f:
    results = json.load(f)
    print(f"Accuracy: {results['accuracy']:.2%}")
```

### CSV Results (LazyPredict)
```python
import pandas as pd
df = pd.read_csv('experiments/approach4_pure_ml/lazypredict_results.csv')
print(df.head(3))  # Top 3 models
```

### Confusion Matrix
Open `confusion_matrix.png` in any image viewer.

## 🧪 Running on Custom Data

1. Export your JIRA data to Excel
2. Rename file to `jira_data_INFUS.xls` OR update config files
3. Ensure columns match (see `docs/DATASET.md`)
4. Run experiments as normal

Example config update (`config.py` or `config.yaml`):
```python
# config.py (Approach Comparison)
DATA_PATH = "data/my_custom_data.xls"
PRIORITY_COL = "MyPriorityColumn"
```

## 📚 Next Steps

1. ✅ Run recommended experiment (Approach Comparison - Approach 4)
2. 📖 Read academic paper from INFUS 2026
3. 🔬 Explore other approaches in Approach Comparison
4. 🏭 Deploy TF-IDF vs Statistical - Experiment 2 for production
5. 📊 Customize fuzzy rules (see `docs/FUZZY_SYSTEMS.md`)

## 💬 Need Help?

- **Documentation**: See individual stage READMEs
- **Dataset**: `docs/DATASET.md`
- **Fuzzy Systems**: `docs/FUZZY_SYSTEMS.md`
- **Reproducibility**: `docs/REPRODUCIBILITY.md`
- **Issues**: Open a GitHub issue

---

**Happy Experimenting! 🚀**
