# JIRA Priority Prediction: Fuzzy Logic + Machine Learning

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

> **Comprehensive experimental study comparing fuzzy logic integration with classical machine learning for automated JIRA issue priority prediction.**

📄 **Academic Paper**: [Fuzzy_Logic_JIRA_Priority_Prediction_Paper.md](Fuzzy_Logic_JIRA_Priority_Prediction_Paper.md)

---

## 🎯 Overview

This repository contains the complete codebase for a comprehensive three-stage experimental study on JIRA priority prediction:

- **Approach Comparison**: Six comparative approaches (BERT, Pure Fuzzy, Hybrid CNN, Statistical Features)
- **Class Balance Study**: Class balance impact analysis with fuzzy feature augmentation
- **TF-IDF vs Statistical**: TF-IDF vs. Statistical features with Type-1 Mamdani fuzzy systems

### Key Results Summary

| Approach | Method | Features | Dims | Best Model | Accuracy | F1-Weighted | F1-Macro | Training Time |
|----------|--------|----------|------|------------|----------|-------------|----------|---------------|
| **Baseline** | BERT → LazyPredict | BERT embeddings | 768 | **SVC** | **74.85%** | **72.04%** | 61.51% | 38 min |
| **Approach 4** ⭐ | Statistical → LazyPredict | Urgency + Impact + Stats | 12 | **LGBM** | **71.48%** | **71.59%** | 59.59% | 2 min |
| **Approach 5** | Stat + Fuzzy → LazyPredict | Statistical + Fuzzy | 18 | **LGBM** | **71.22%** | **71.33%** | 59.70% | 8 min |
| Approach 3 | BERT + Fuzzy → CNN → LazyPredict | Compressed features | 32 | SVC | 57.29% | 54.91% | 44.68% | 19 min |
| Approach 1 | Pure Fuzzy | Categorical + Stats → Fuzzy | 6 | Fuzzy | 44.42% | 50.05% | 32.88% | 2 min |
| Approach 2 | Optimized Fuzzy | BERT → Semantic → Fuzzy | 6 | Fuzzy | 7.37% | 5.44% | 3.62% | 2 min |


---

## 📁 Repository Structure

```
JIRA-Priority-Prediction-Fuzzy-ML/
├── README.md                                    # This file
├── Fuzzy_Logic_JIRA_Priority_Prediction_Paper.md  # Academic paper
├── requirements.txt                             # Consolidated dependencies
├── .gitignore                                  # Excludes datasets, caches
├── LICENSE                                     # MIT License
│
├── approach_comparison/                   # Approach Comparison: 6 Approaches
│   ├── README.md                               # Approach Comparison specific docs
│   ├── results.md                              # Detailed results
│   ├── src/
│   │   ├── config.py                           # Configuration
│   │   ├── data_loader.py                      # Data loading
│   │   ├── preprocessing.py                    # Text cleaning, undersampling
│   │   ├── features.py                         # BERT embeddings
│   │   ├── model_fuzzy.py                      # Fuzzy logic system
│   │   ├── evaluate.py                         # Evaluation metrics
│   │   ├── utils.py                            # Helper functions
│   │   ├── train.py                            # Baseline: BERT + LazyPredict
│   │   ├── train_approach1.py                  # Pure Fuzzy (44.42%)
│   │   ├── train_approach2.py                  # Optimized Fuzzy (7.37% - failed)
│   │   ├── train_approach3.py                  # Hybrid CNN (57.29%)
│   │   ├── train_approach4.py                  # Pure ML (71.48%) ⭐
│   │   └── train_approach5.py                  # ML + Fuzzy (71.22%)
│   └── data/                                   # [Placeholder - gitignored]
│
├── stage2_balance_study/                       # Class Balance Study: Class Balance
│   ├── README.md
│   ├── deney_raporu.md                         # Turkish experiment report
│   ├── src/
│   │   ├── preprocessing.py                    # Undersampling
│   │   ├── fuzzy_logic.py                      # Fuzzy feature generator
│   │   ├── train.py                            # Baseline vs Fuzzy
│   │   ├── train_lazy.py                       # LazyPredict evaluation
│   │   └── inspect_data.py                     # Data inspection
│   └── data/                                   # [Placeholder - gitignored]
│
├── tfidf_vs_statistical/                   # TF-IDF vs Statistical: Main Experiments
│   ├── README.md
│   ├── config.yaml                             # Experimental configuration
│   ├── run_pipeline.py                         # Master pipeline
│   ├── preprocessing/
│   │   ├── data_loader.py                      # 70/15/15 stratified split
│   │   └── feature_engineer.py                 # Ordinal encoding, OHE
│   ├── experiment1/                            # TF-IDF Features
│   │   ├── text_processor.py                   # TF-IDF extraction (500+500)
│   │   ├── smote_balancer.py                   # SMOTE balancing
│   │   ├── train_ml.py                         # RF & XGBoost
│   │   └── fuzzy_classifier.py                 # Type-1 Mamdani (41.2%)
│   ├── experiment2/                            # Statistical Features
│   │   ├── stat_feature_extractor.py           # 17 hand-crafted features
│   │   ├── smote_balancer.py                   # SMOTE balancing
│   │   ├── train_ml.py                         # RF & XGBoost
│   │   └── fuzzy_classifier.py                 # Type-1 Mamdani (41.2%)
│   ├── ablation/
│   │   └── urgency_impact_ablation.py          # Feature importance
│   ├── utils/
│   │   ├── text_utils.py                       # Text processing
│   │   ├── metrics.py                          # Evaluation
│   │   └── visualizations.py                   # Plotting
│   ├── data/                                   # [Placeholder - gitignored]
│   ├── models/                                 # [Placeholder - gitignored]
│   └── results/                                # [Placeholder - gitignored]
│
├── docs/                                       # Documentation
│   ├── DATASET.md                              # Dataset info
│   ├── QUICKSTART.md                           # Quick start guide
│   ├── REPRODUCIBILITY.md                      # Reproduction steps
│   └── FUZZY_SYSTEMS.md                        # Fuzzy logic details
│
└── utils/                                      # Shared utilities
    └── common_metrics.py                       # Common evaluation
```

---

## 🚀 Quick Start

### 1. Clone Repository

```bash
git clone *from GitHub*
cd JIRA-Priority-Prediction-Fuzzy-ML
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**Python Version**: 3.8 or higher

### 3. Obtain Dataset

> [!IMPORTANT]
> **Dataset is NOT included in this repository.**

The experiments use a JIRA dataset (`jira_data_INFUS.xls`, 64,252 issues, 5 priority classes).

**To obtain the dataset:**
- Contact dataset provider (see `docs/DATASET.md`)
- Or use your own JIRA export with columns: `SUMMARY`, `DESCRIPTION`, `URGENCY`, `IMPACT`, `PRIORITY`, etc.

**Place dataset:**
- Approach Comparison: `approach_comparison/data/jira_data_INFUS.xls`
- Class Balance Study: `stage2_balance_study/data/jira_data_INFUS.xls`
- TF-IDF vs Statistical: `tfidf_vs_statistical/jira_data_INFUS.xls` (root of stage3)

### 4. Run Experiments

#### Approach Comparison: Comparative Study (6 Approaches)

```bash
cd approach_comparison

# Approach 4: Pure ML (Recommended) - 71.48% accuracy, 2 min
python src/train_approach4.py

# Baseline: BERT + LazyPredict - 74.85% accuracy, 38 min
python src/data_loader.py
python src/preprocessing.py
python src/features.py  # Extracts BERT embeddings
python src/train.py

# Other approaches (see approach_comparison/README.md)
python src/train_approach1.py  # Pure Fuzzy: 44.42%
python src/train_approach3.py  # Hybrid CNN: 57.29%
python src/train_approach5.py  # ML + Fuzzy: 71.22%
```

#### Class Balance Study: Class Balance Study

```bash
cd stage2_balance_study

# Run balanced experiment with fuzzy features
python src/preprocessing.py  # Creates balanced dataset
python src/train.py          # Baseline vs Fuzzy comparison
python src/train_lazy.py     # LazyPredict evaluation
```

#### TF-IDF vs Statistical: TF-IDF vs Statistical (Main Experiments)

```bash
cd tfidf_vs_statistical

# Run complete pipeline (both experiments + fuzzy + ablation)
python run_pipeline.py

# Or run individually:
# Preprocessing
python preprocessing/data_loader.py
python preprocessing/feature_engineer.py

# Experiment 1: TF-IDF
python experiment1/text_processor.py
python experiment1/smote_balancer.py
python experiment1/train_ml.py          # XGBoost: 85.01%
python experiment1/fuzzy_classifier.py  # Fuzzy: 41.2%

# Experiment 2: Statistical
python experiment2/stat_feature_extractor.py
python experiment2/smote_balancer.py
python experiment2/train_ml.py          # XGBoost: 84.78%
python experiment2/fuzzy_classifier.py  # Fuzzy: 41.2%

# Ablation study
python ablation/urgency_impact_ablation.py
```


---

## 🔬 Research Contributions

1. **First systematic comparison** of TF-IDF vs. statistical features with fuzzy logic integration for JIRA priority prediction
2. **Large-scale evaluation** on 64,252 real-world JIRA issues with rigorous class balance analysis
3. **Type-1 Mamdani fuzzy systems** evaluated across multiple experimental configurations
4. **Practical deployment recommendations** balancing accuracy, interpretability, and computational cost

### Research Questions Answered

**RQ1**: TF-IDF vs Statistical Features?  
✅ **Statistical features (17 dims) achieve 84.78% - only 0.23% below TF-IDF with 98× fewer features**

**RQ2**: Fuzzy vs Gradient Boosting?  
✅ **XGBoost vastly superior (85.01% vs 41.2%). Fuzzy best for interpretability + feature engineering**

**RQ3**: Fuzzy Features in Balanced vs Imbalanced Data?  
✅ **Imbalanced: +0.08% (negligible). Balanced: +3.1% (meaningful in low-data scenarios)**

**RQ4**: Optimal Feature Engineering Strategy?  
✅ **Production: Statistical (17) + XGBoost for best ROI. Research: TF-IDF + XGBoost for max accuracy**

---


## 📚 Documentation

- **[DATASET.md](docs/DATASET.md)**: Dataset description and download instructions
- **[QUICKSTART.md](docs/QUICKSTART.md)**: Quick start guide for each stage
- **[REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)**: Detailed reproduction steps
- **[FUZZY_SYSTEMS.md](docs/FUZZY_SYSTEMS.md)**: Fuzzy logic system details (rules, membership functions)

---

## 🔧 Configuration

### TF-IDF vs Statistical Configuration (`tfidf_vs_statistical/config.yaml`)
```yaml
# Key parameters
random_seed: 42
split:
  train_ratio: 0.70
  val_ratio: 0.15
  test_ratio: 0.15

tfidf:
  max_features: 500  # Per field (SUMMARY + DESCRIPTION)
  ngram_range: [1, 2]
  
fuzzy:
  type: "Type-1 Mamdani"
  membership_function: "triangular"
  defuzzification_method: "centroid"
```

Modify `config.yaml` or `config.py` (Approach Comparison) to customize hyperparameters.

---

## 📄 Citation

If you use this code or findings in your research, please cite:

```bibtex
@article{jira_priority_fuzzy_2026,
  title={Integrating Fuzzy Logic with Machine Learning for JIRA Issue Priority Prediction: A Comprehensive Experimental Study},
  author={Author Name},
  journal={Conference/Journal Name},
  year={2026},
  note={https://github.com/Umit-Yilmaz/JIRA-Priority-Prediction-Fuzzy-ML}
}
```

**Academic Paper**: [Fuzzy_Logic_JIRA_Priority_Prediction_Paper.md](Fuzzy_Logic_JIRA_Priority_Prediction_Paper.md)

---

## 🛠️ Dependencies

See `requirements.txt` for full list. Key libraries:
- **Machine Learning**: scikit-learn, XGBoost, LightGBM, LazyPredict
- **Fuzzy Logic**: scikit-fuzzy
- **NLP**: sentence-transformers (BERT), transformers, NLTK
- **Data Processing**: pandas, numpy, imbalanced-learn (SMOTE)
- **Visualization**: matplotlib, seaborn

---

## 📝 License

MIT License - See [LICENSE](LICENSE) for details.

---

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 🙏 Acknowledgments

- **Dataset Provider**: Experteam for providing the industrial JIRA dataset
- **Open Source**: scikit-learn, XGBoost, scikit-fuzzy communities
- **Inspiration**: Issue tracking and automated triaging research

---

## 📧 Contact

For questions or collaborations:
- **GitHub Issues**: [Open an issue](https://github.com/Umit-Yilmaz/JIRA-Priority-Prediction-Fuzzy-ML/issues)

---

**⭐ Star this repository if you find it useful!**
