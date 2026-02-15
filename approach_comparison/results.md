# JIRA Priority Prediction - Experimental Results

## 📊 Complete Results Summary

All 6 approaches tested on JIRA priority prediction task with 5 classes (Trivial, Minor, Major, Critical, Blocker).

### 🏆 Overall Comparison Table

| Approach | Method | Features | Dims | Best Model | Accuracy | F1-Weighted | F1-Macro | Training Time |
|----------|--------|----------|------|------------|----------|-------------|----------|---------------|
| **Approach 5** | Stat + Fuzzy → LazyPredict | Statistical + Fuzzy features | 18 | **LGBM** | **71.22%** | **71.33%** | 59.70% | 8 min |
| **Baseline** | BERT → LazyPredict | BERT embeddings | 768 | **RidgeClassifierCV** | **68.94%** | **66.70%** | 58.12% | 38 min |
| **Approach 4** | Statistical → LazyPredict | Urgency + Impact + Text stats | 12 | **LGBM** | **71.48%** | **71.59%** | 59.59% | 2 min |
| Approach 3 | BERT + Fuzzy → CNN → LazyPredict | Compressed features | 32 | SVC | 57.29% | 54.91% | 44.68% | 19 min |
| Approach 1 | Pure Fuzzy | Categorical + Statistical → Fuzzy | 6 | Fuzzy | 44.42% | 50.05% | 32.88% | 2 min |
| Approach 2 | Optimized Fuzzy | BERT → Semantic → Fuzzy | 6 | Fuzzy | 7.37% | 5.44% | 3.62% | 2 min |

---

## 📋 Detailed Approach Descriptions

### Baseline: BERT + LazyPredict

**Pipeline**:
```
JIRA Text → Turkish BERT (frozen) → 768-dim embeddings → LazyPredict (26 models) → SVC
```


### Approach 1: Pure Fuzzy System

**Pipeline**:
```
JIRA Data → Extract 6 features → Fuzzy Inference (30 rules) → Priority
```

**Features** (6 inputs):
1. Urgency categorical (Low/Medium/High)
2. Impact categorical (4 levels)
3. Text complexity (avg word length)
4. Engagement score (comment count)
5. Word count
6. Sentence count

**Fuzzy System**:
- 30 rules (e.g., "IF urgency=high AND impact=high THEN priority=blocker")
- Triangular membership functions with overlap
- Defuzzification range: [0, 4]
- Centroid defuzzification


**Strengths**:
- ✅ Fast and lightweight
- ✅ Interpretable rules
- ✅ No ML training needed

**Weaknesses**:
- ❌ Misses extreme classes
- ❌ Manual rule design

---

### Approach 2: Optimized Fuzzy System

**Pipeline**:
```
JIRA Text → BERT → Semantic Extractors (Ridge) → Fuzzy Inference → Priority
```

**Features**:
- BERT embeddings (768) → Ridge regressors → Urgency/Impact scores
- Text complexity, engagement, word count, sentence count

**Fuzzy System**:
- 31 rules
- Expanded defuzzification range: [0, 4.5]
- Overlapping triangular membership functions
- Stronger L2 regularization (alpha=10.0)

**Results**:
- Accuracy: 7.37% ❌ **CATASTROPHIC FAILURE**
- F1-Weighted: 5.44%
- Problem: 95.5% predictions are Critical/Blocker

**Why it failed**:
- ❌ Weak semantic extractors (R² < 0.25)
- ❌ Expanded range [0, 4.5] pushed outputs too high
- ❌ Rules biased toward high priorities

**Lesson**: Defuzzification range must match rule design

---

### Approach 3: Hybrid CNN

**Pipeline**:
```
JIRA Text → BERT (768) + Fuzzy (6) → Concatenate (774) → CNN Autoencoder (32) → LazyPredict → SVC
```

**Architecture**:
- Input: 774 dims (BERT 768 + Fuzzy 6)
- CNN Encoder (PyTorch):
  - Conv1D(128) + BatchNorm + ReLU
  - Conv1D(64) + BatchNorm + ReLU
  - Global Max Pooling
  - Dense(32) - Compressed features
- Training: 10 epochs, MSE loss, Adam optimizer

**Top 3 Models**:
1. **SVC**: 57.29% accuracy, 54.91% F1
2. LGBMClassifier: 56.90% accuracy, 55.14% F1
3. RandomForestClassifier: 55.68% accuracy, 53.81% F1

**SVC Performance**: 57.29% accuracy, 54.91% F1
**LGBM Performance**: 56.90% accuracy, 55.14% F1

**Strengths**:
- ✅ Combines semantic + domain knowledge
- ✅ CNN learns feature interactions

**Weaknesses**:
- ❌ Information loss (774 → 32 = 95.9% reduction)
- ❌ 17% accuracy drop vs pure BERT
- ❌ Complex pipeline

---

### Approach 4: Pure ML (Statistical Features) ⭐

**Pipeline**:
```
JIRA Data → Extract 12 statistical features → LazyPredict (26 models) → LGBM
```

**Features** (12 dimensions):
1. **Urgency** (one-hot): Low, Medium, High (3 features)
2. **Impact** (one-hot): 4 levels (4 features)
3. **Statistical**: 
   - word_count
   - sentence_count
   - text_complexity (avg word length)
   - engagement_score (comment count, normalized)
   - description_length (character count)

**Top 3 Models**:
1. **LGBMClassifier**: 71.48% accuracy, 71.59% F1
2. SVC: 71.13% accuracy, 70.78% F1
3. XGBClassifier: 70.48% accuracy, 70.61% F1

**SVC Performance**: 71.13% accuracy, 70.78% F1
**LGBM Performance**: 71.48% accuracy, 71.59% F1

**Classification Report (LGBM)**:
```
              precision    recall  f1-score   support
     Trivial       0.98      0.72      0.83       275
       Minor       0.61      0.78      0.68      2450
       Major       0.82      0.71      0.76      4718
    Critical       0.47      0.57      0.51       501
     Blocker       0.42      0.13      0.19       183
    accuracy                           0.71      8127
```

**Strengths**:
- ✅ **Only 3.4% below BERT** (74.85% vs 71.48%)
- ✅ Fast inference (no BERT)
- ✅ Lightweight (12 features)
- ✅ Interpretable
- ✅ Easy to deploy

**Weaknesses**:
- ❌ Slightly lower accuracy than BERT
- ❌ Poor Blocker recall (13%)

---

### Approach 5: ML + Fuzzy Features

**Pipeline**:
```
JIRA Data → Extract 12 statistical + 6 fuzzy features → LazyPredict (26 models) → LGBM
```

**Features** (18 dimensions):
- **Statistical** (12): Same as Approach 4
- **Fuzzy** (6):
  - urgency_fuzzy (normalized urgency)
  - impact_fuzzy (normalized impact)
  - complexity_fuzzy (normalized text complexity)
  - engagement_fuzzy (normalized engagement)
  - fuzzy_score (output from fuzzy inference)
  - fuzzy_confidence (membership degree)

**Fuzzy System**:
- 16 rules
- Triangular membership functions
- Defuzzification range: [0, 4]

**Top 3 Models**:
1. **LGBMClassifier**: 71.22% accuracy, 71.33% F1
2. BernoulliNB: 70.59% accuracy, 69.43% F1
3. SVC: 70.58% accuracy, 70.25% F1

**SVC Performance**: 70.58% accuracy, 70.25% F1
**LGBM Performance**: 71.22% accuracy, 71.33% F1

**Strengths**:
- ✅ Combines statistical + domain knowledge
- ✅ Still fast and lightweight

**Weaknesses**:
- ❌ Fuzzy features added minimal value (71.48% → 71.22%)
- ❌ SVC got worse (71.13% → 70.58%)
- ❌ More complex than Approach 4

**Conclusion**: Fuzzy features are redundant when urgency/impact already included

---

## 🔍 Key Insights

### 1. Statistical Features Are Surprisingly Powerful
- Only 12 features achieve 71.5% accuracy
- **Urgency + Impact** are the strongest predictors
- Text statistics add marginal value

### 2. BERT vs Statistical Features
| Metric | BERT (SVC) | Statistical (LGBM) | Gap |
|--------|------------|---------------------|-----|
| Accuracy | 74.85% | 71.48% | **3.37%** |
| F1-Weighted | 72.04% | 71.59% | **0.45%** |

### 3. Fuzzy Logic Findings
- **Pure Fuzzy**: 44.42% - interpretable but limited
- **Optimized Fuzzy**: 7.37% - catastrophic failure (range mismatch)
- **Fuzzy Features**: Minimal benefit (71.48% → 71.22%)

### 4. Dimensionality Reduction Hurts
- CNN compression: 774 → 32 dims = **17% accuracy loss**
- Information loss > feature learning benefit

### 5. Model-Feature Matching
| Model | Best Features | Accuracy |
|-------|---------------|----------|
| SVC | BERT (768) | 74.85% |
| LGBM | Statistical (12) | 71.48% |
| SVC | Statistical (12) | 71.13% |
| LGBM | BERT (768) | 68.82% |





## 📁 Experiment Artifacts

```
experiments/
├── approach1_pure_fuzzy/
│   ├── fuzzy_system.pkl
│   ├── results.json
│   └── confusion_matrix.png
├── approach2_optimized_fuzzy/
│   ├── fuzzy_system.pkl
│   ├── urgency_extractor.pkl
│   ├── impact_extractor.pkl
│   ├── results.json
│   └── confusion_matrix.png
├── approach3_hybrid_cnn/
│   ├── cnn_encoder.pth
│   ├── lazypredict_results.csv
│   └── results.json
├── approach4_pure_ml/
│   ├── lazypredict_results.csv
│   ├── results.json
│   └── confusion_matrix.png
└── approach5_ml_fuzzy/
    ├── fuzzy_system.pkl
    ├── lazypredict_results.csv
    ├── results.json
    └── confusion_matrix.png
```

