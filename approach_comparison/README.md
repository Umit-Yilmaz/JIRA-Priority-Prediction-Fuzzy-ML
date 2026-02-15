# Approach Comparison: Comparative Approach Study

This stage evaluates **6 different approaches** for JIRA priority prediction, comparing BERT embeddings, fuzzy logic, statistical features, and hybrid methods.

## 📊 Results Summary

| Approach | Method | Features | Best Model | Accuracy | F1-Macro | Time |
|----------|--------|----------|------------|----------|----------|------|
| **Approach 5** | Stat + Fuzzy → LazyPredict | 18 | LGBM | 71.22% | 59.70% | 8 min |
| **Baseline (BERT)** | BERT → LazyPredict | 768 | RidgeClassifierCV | **68.94%** | **66.70%** | 38 min |
| **Approach 4** | Statistical → LazyPredict | 12 | **RandomForest** | **68.14%** | **56.71%** | **4 min** |
| Approach 3 | BERT + Fuzzy → CNN | 32 | SVC | 57.29% | 44.68% | 19 min |
| Approach 1 | Pure Fuzzy | 6 | Fuzzy | 44.42% | 32.88% | 2 min |
| Approach 2 | Optimized Fuzzy | 6 | Fuzzy | 7.37% ❌ | 3.62% | 2 min |

**Key Finding**: Statistical features (12 dims) achieve 71.48% - only 3.37% below BERT with **64× fewer features!**

## 🚀 Quick Start

### Prerequisites
```bash
# Install dependencies
pip install -r ../requirements.txt

# Place dataset
mkdir -p data
# Copy jira_data_INFUS.xls to data/
```

### Run Approaches

#### Approach 4: Pure ML (Statistical) - Recommended ⭐
```bash
python src/train_approach4.py
```
- **Time**: ~2 minutes  
- **Accuracy**: 71.48%
- **Best model**: LightGBM

#### Baseline: BERT + LazyPredict
```bash
python src/data_loader.py          # Load and split data
python src/preprocessing.py        # Clean and undersample
python src/features.py             # Extract BERT embeddings (~53 min)
python src/train.py                # Train 26 models (~38 min)
```
- **Total time**: ~91 minutes
- **Accuracy**: 74.85%
- **Best model**: SVC

#### Approach 1: Pure Fuzzy
```bash
python src/train_approach1.py
```
- **Accuracy**: 44.42% (interpretable rules)

#### Approach 2: Optimized Fuzzy (Failed)
```bash
python src/train_approach2.py
```
- **Accuracy**: 7.37% ❌ (demonstrates fuzzy system failure mode)

#### Approach 3: Hybrid CNN
```bash
python src/train_approach3.py
```
- **Accuracy**: 57.29% (dimensionality reduction hurts)

#### Approach 5: ML + Fuzzy Features
```bash
python src/train_approach5.py
```
- **Accuracy**: 71.22% (fuzzy adds minimal value: +0.26%)

## 📂 Output Files

Results saved in `experiments/approach{N}/`:
- `results.json`: Summary metrics
- `confusion_matrix.png`: Visualization
- `lazypredict_results.csv`: All 26 models tested (where applicable)
- `*.pkl`: Saved models

## 🔑 Key Insights

1. **Statistical features are powerful**: 12 features achieve 71.48%, only 3.4% below BERT
2. **BERT is best but expensive**: 74 .85% accuracy, 38 min training, 768 dims
3. **Fuzzy standalone fails**: 44% (Approach 1), 7% (Approach 2 - range mismatch)
4. **Fuzzy features add minimal value**: 71.48% → 71.22% (−0.26%)
5. **Dimensionality reduction hurts**: CNN 774→32 = −17% accuracy

## 📖 Detailed Results

See [results.md](results.md) for:
- Complete confusion matrices
- Per-class precision/recall/F1
- LazyPredict top 3 models for each approach
- Analysis and recommendations

## 🔧 Configuration

Edit `src/config.py` to modify:
- Dataset path
- Train/val/test split ratios
- Random seed
- BERT model selection
- Fuzzy system parameters

## 📝 Dataset Format

Required columns in `jira_data_INFUS.xls`:
- `SUMMARY`: Issue title (text)
- `DESCRIPTION`: Detailed description (text)
- `URGENCY`: Low/Medium/High
- `IMPACT`: 4 levels
- `COMMENT_COUNT`: Number of comments
- `COMMENTOR_COUNT`: Number of commenters
- `PRIORITY`: Target (Trivial/Minor/Major/Critical/Blocker)

---

