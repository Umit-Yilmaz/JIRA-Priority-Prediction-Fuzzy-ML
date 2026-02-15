# Dataset Information

## Overview

This project uses an industrial JIRA dataset for priority prediction experiments.

### Dataset Statistics
- **Total records**: 64,999 raw issues
- **After cleaning**: 64,252 issues (747 with null PRIORITY removed)
- **Priority classes**: 5 (Trivial, Minor, Major, Critical, Blocker)
- **Source**: Industrial software project JIRA export

### Class Distribution (Imbalanced)
| Priority | Count | Percentage |
|----------|-------|------------|
| **Major** | ~40,000 | 62.6% (dominant) |
| **Minor** | ~16,500 | 25.7% |
| **Critical** | ~3,340 | 5.2% |
| **Trivial** | ~2,763 | 4.3% |
| **Blocker** | ~1,220 | 1.9% (rare) |

**Note**: Severe class imbalance! This is why SMOTE and balanced sampling are used.

## Dataset Features

### Text Fields
- **SUMMARY**: Issue title (short text, ~5-15 words)
- **DESCRIPTION**: Detailed description (long text, varies from empty to several paragraphs)

### Categorical Features
- **URGENCY**: {Low, Medium, High, Unknown}
- **IMPACT**: 4 levels {Low, Medium, High, Critical}
- **ISSUE_TYPE**: Bug, Task, Story, etc.
- **ISSUE_CATEGORY**: Functional area
- **ISSUE_SUB_CATEGORY**: Subcategory
- **COMPONENT**: Software component

### Numerical Features
- **COMMENT_COUNT**: Number of comments
- **COMMENTOR_COUNT**: Number of unique commenters
- **DATE features**: Created date, updated date (converted to features)

### Target Variable
- **PRIORITY**: {Trivial=0, Minor=1, Major=2, Critical=3, Blocker=4}

## Obtaining the Dataset

> [!WARNING]
> **The dataset is NOT included in this repository** due to size and privacy considerations.

### Option 1: Use Provided Dataset
Contact the dataset provider for access to `jira_data_INFUS.xls`.


### Option 2: Use Your Own JIRA Export
1. Export your JIRA project data as Excel (.xls or .xlsx)
2. Ensure it contains at minimum:
   - `SUMMARY` (text)
   - `DESCRIPTION` (text)
   - `PRIORITY` (5 classes recommended)
3. Optionally  include: `URGENCY`, `IMPACT`, `COMMENT_COUNT`
4. Update `config.yaml` or `config.py` with your column names

### Dataset Placement

After obtaining the dataset:

```bash
# Approach Comparison
cp jira_data_INFUS.xls JIRA-Priority-Prediction-Fuzzy-ML/approach_comparison/data/

# Class Balance Study
cp jira_data_INFUS.xls JIRA-Priority-Prediction-Fuzzy-ML/stage2_balance_study/data/

# TF-IDF vs Statistical (root of stage3)
cp jira_data_INFUS.xls JIRA-Priority-Prediction-Fuzzy-ML/tfidf_vs_statistical/
```

**Note**: The `data/` folders will be created automatically when you run the scripts. They are gitignored.

## Data Preprocessing

### Approach Comparison & 2
- Random undersampling to ~977 samples per class (balanced)
- Text cleaning: lowercase, special character removal
- TF-IDF vectorization (max_features=5000)

### TF-IDF vs Statistical (Infus V2)
- Full dataset used (64,252 issues)
- Stratified 70/15/15 split
- SMOTE applied separately to each experiment
- TF-IDF: 500 features × 2 fields = 1000
- Statistical: 17 hand-crafted features

## Correlations with Priority

| Feature | Correlation | Strength |
|---------|-------------|----------|
| **URGENCY** | 0.68 | Strong |
| **IMPACT** | 0.64 | Strong |
| COMMENT_COUNT | 0.06 | Weak |

**Insight**: URGENCY and IMPACT are the strongest predictors, which is why they're heavily weighted in fuzzy systems and statistical models.

## Privacy & Ethics

- Dataset contains no personal identifiable information (PII)
- Issue descriptions sanitized for proprietary content
- Used solely for academic research purposes

## Citation

If using this dataset in publications:
```bibtex
@dataset{jira_infus_2026,
  title={Industrial JIRA Priority Prediction Dataset},
  author={[Umit-Yılmaz]},
  year={2026},
  note={64,252 issues, 5 priority classes}
}
```

---

For questions about dataset access, see main [README.md](../README.md) for contact information.
