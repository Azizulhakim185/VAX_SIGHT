# VaxSight: An Explainable Deep Learning Framework for Assessing Vaccine Effectiveness and Post Vaccination Health Risks

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-red)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **An Interpretable Deep Learning Framework for Predicting Post-Vaccination Adverse Event Severity using Real-World VAERS Data**

---

## 📋 Overview

**VaxSight** is an explainable AI framework designed to predict the severity of vaccine-related adverse events and assess post-vaccination health risks. Leveraging over **340,000 real-world reports** from the CDC/FDA Vaccine Adverse Event Reporting System (VAERS), VaxSight integrates demographic, clinical, and unstructured symptom data into a unified predictive pipeline.

The framework compares vaccinated and unvaccinated populations, performs age-wise risk stratification, and incorporates **SHAP-based explainability** to ensure clinical transparency for healthcare decision-making.

**Key Results:** FT-Transformer achieves **86.98% accuracy** and **87.98% recall**, outperforming traditional boosting methods and demonstrating superior capability in identifying severe clinical cases.

---

## 🏗️ Framework Architecture

```
┌─────────────┐     ┌──────────────────┐     ┌─────────────┐     ┌─────────────────┐
│   VAERS     │────▶│  Data            │────▶│  Severity   │────▶│  Model Training │
│  Dataset    │     │  Preprocessing   │     │  Labeling   │     │  & Evaluation   │
│ (2020-2025) │     │                  │     │ Low/Med/High│     │                 │
└─────────────┘     └──────────────────┘     └─────────────┘     └─────────────────┘
                                                                          │
┌─────────────────────────────────────────────────────────────────────────┘
│
┌─────────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌─────────────┐  ┌──────────┐
│Random Forest│  │ XGBoost  │  │ LightGBM │  │ CatBoost │  │  TabNet     │  │FT-Trans. │
└─────────────┘  └──────────┘  └──────────┘  └──────────┘  └─────────────┘  └──────────┘
        │              │              │              │              │              │
        └──────────────┴──────────────┴──────────────┴──────────────┴──────────────┘
                                          │
                                   ┌──────────────┐
                                   │ Explainable  │
                                   │ AI (SHAP)    │
                                   └──────────────┘
```

---

## ✨ Key Features

- **Multi-Class Severity Prediction**: Classifies adverse events into **Low**, **Medium**, and **High** severity based on clinical outcomes (hospitalization, life-threatening conditions, disability, death).
- **Multimodal Feature Engineering**: Integrates structured demographics (age, sex), clinical indicators, vaccine metadata, and unstructured symptom text via **TF-IDF vectorization**.
- **State-of-the-Art Models**: Implements and compares 6 architectures:
  - Random Forest (350 estimators)
  - XGBoost (histogram-based)
  - LightGBM (GPU-accelerated)
  - CatBoost (ordered boosting)
  - TabNet (sequential attention)
  - **FT-Transformer** (3 transformer blocks, 8-head attention) — *Best Performance*
- **Class Imbalance Handling**: Two-stage balancing with PySpark stratified sampling + **SMOTE**.
- **Clinical Explainability**: Global SHAP analysis to identify key risk drivers (age, symptom onset days, vaccine manufacturer, symptom keywords).
- **Risk Stratification**: Age-wise and dose-wise analysis for vulnerable population identification.

---

## 📊 Dataset

| Attribute | Details |
|-----------|---------|
| **Source** | VAERS (Vaccine Adverse Event Reporting System) — CDC/FDA |
| **Period** | 2020 – 2025 |
| **Records** | 2,132,431 (raw) → Balanced subset via SMOTE |
| **Features** | 1,019 (structured + TF-IDF + keyword indicators) |
| **Target** | Severity Index (0=Low, 1=Medium, 2=High) |

**Severity Labeling Strategy:**
- **High**: Death (`DIED`), Life-threatening (`L_THREAT`), Permanent disability (`DISABLE`)
- **Medium**: Hospitalization (`HOSPITAL`) without critical outcomes
- **Low**: Non-critical cases

---

## 🚀 Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/vaxsight.git
cd vaxsight

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Requirements

```txt
torch>=1.12.0
pytorch-tabnet>=4.0
xgboost>=1.6.0
lightgbm>=3.3.0
catboost>=1.0.0
scikit-learn>=1.1.0
imbalanced-learn>=0.9.0
shap>=0.41.0
pandas>=1.4.0
numpy>=1.21.0
matplotlib>=3.5.0
seaborn>=0.11.0
pyspark>=3.3.0
```

---

## 📁 Repository Structure

```
vaxsight/
├── data/
│   ├── raw/                    # Original VAERS CSV files
│   └── processed/              # Cleaned and feature-engineered datasets
├── notebooks/
│   ├── 01_preprocessing.ipynb  # Data cleaning, TF-IDF, SMOTE
│   ├── 02_eda.ipynb            # Exploratory data analysis
│   ├── 03_model_training.ipynb # Training all 6 models
│   └── 04_shap_analysis.ipynb  # Explainability and feature importance
├── src/
│   ├── preprocessing.py        # Data pipeline
│   ├── models.py               # Model definitions (TabNet, FT-Transformer)
│   ├── train.py                # Training scripts
│   └── explainability.py       # SHAP visualization utilities
├── configs/
│   └── ft_transformer.yaml     # Hyperparameters for best model
├── results/
│   ├── confusion_matrices/
│   ├── roc_curves/
│   └── shap_plots/
├── requirements.txt
└── README.md
```

---

## 🏋️ Usage

### 1. Data Preprocessing

```python
from src.preprocessing import VaxSightPreprocessor

# Initialize preprocessor
prep = VaxSightPreprocessor(
    text_columns=['SYMPTOM1', 'SYMPTOM2', 'SYMPTOM3', 'SYMPTOM4', 'SYMPTOM5', 'HISTORY'],
    tfidf_max_features=1000,
    smote_strategy='auto'
)

# Process raw VAERS data
X_train, X_test, y_train, y_test = prep.fit_transform('data/raw/VAERS_2020_2025.csv')
```

### 2. Train FT-Transformer (Best Model)

```python
from src.models import FTTransformer

# Initialize model
model = FTTransformer(
    n_features=527,          # Reduced feature subset for transformers
    n_tokens=8,
    n_blocks=3,
    attention_heads=8,
    dropout=0.1,
    learning_rate=1e-4,
    weight_decay=1e-5
)

# Train with early stopping
history = model.fit(
    X_train, y_train,
    X_val=X_test, y_val=y_test,
    epochs=100,
    batch_size=128,
    patience=15
)

# Evaluate
accuracy, precision, recall, f1 = model.evaluate(X_test, y_test)
print(f"Accuracy: {accuracy:.2f}% | Recall: {recall:.2f}%")
```

### 3. SHAP Explainability

```python
from src.explainability import generate_shap_summary

# Generate global SHAP summary plot
generate_shap_summary(
    model=model,
    X_background=X_test,
    feature_names=feature_names,
    target_class='High',
    save_path='results/shap_high_severity.png'
)
```

---

## 📈 Results

### Model Performance Comparison

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) |
|:-----:|:------------:|:-------------:|:----------:|:------------:|
| Random Forest | 78.93 | 79.00 | 78.67 | 78.67 |
| XGBoost | 77.78 | 77.67 | 77.67 | 77.68 |
| CatBoost | 78.05 | 78.00 | 78.00 | 78.00 |
| LightGBM | 84.17 | 84.00 | 84.33 | 84.33 |
| **TabNet** | **86.56** | **86.50** | **86.50** | **86.50** |
| **FT-Transformer** | **86.98** | **87.23** | **87.98** | **87.60** |

### Key Findings

- **FT-Transformer** achieves the highest recall (87.98%), critical for identifying severe cases in clinical settings.
- **ROC-AUC** (CatBoost): Low=0.95, Medium=0.92, High=0.90
- **Risk Stratification**: Older adults (65–85 years) show predicted severity probabilities approaching 0.99.
- **Dose Analysis**: The 5th vaccine dose exhibits the lowest mean risk score, suggesting improved effectiveness at later stages.
- **Feature Importance**: `AGE_YRS`, `NUMDAYS` (symptom onset), `VAX_MANU_idx`, and TF-IDF symptom keywords are the strongest predictors.

---

## 🔍 Explainability (SHAP)

VaxSight employs **SHAP (SHapley Additive exPlanations)** for global interpretability:

- **Top Predictors**: Age, days to symptom onset, vaccine manufacturer, dose index, and symptom text features.
- **Clinical Insight**: Text-based TF-IDF features rank among the top contributors, confirming that unstructured symptom narratives contain critical severity signals.
- **Transparency**: Every prediction can be decomposed into feature contributions, enabling clinicians to understand *why* a case is flagged as high-risk.

---

## 🎯 Future Work

- [ ] Integrate **Bangladesh-specific vaccination data** for localized risk assessment.
- [ ] Explore **multimodal architectures** combining clinical time-series and imaging data.
- [ ] Deploy real-time inference API for healthcare provider decision support.
- [ ] Extend to **hybrid transformer architectures** and self-supervised pre-training on VAERS.

---

## 📖 Citation

If you use VaxSight in your research, please cite:

```bibtex
@article{tasnim2026vaxsight,
  title={VaxSight: An Explainable Deep Learning Framework for Assessing Vaccine Effectiveness and Post Vaccination Health Risks},
  author={Tasnim, Namira and Shuborna, Tahsin and Shuvo, Azizul Hakim and Reno, Saha},
  year={2026},
  institution={Ahsanullah University of Science and Technology (AUST), Dhaka, Bangladesh}
}
```

---

## 👥 Authors

- **Namira Tasnim** — Department of CSE, AUST (tas.nam.03@gmail.com)
- **Tahsin Shuborna** — Department of CSE, AUST (shujaanat06@gmail.com)
- **Azizul Hakim Shuvo** — Department of CSE, AUST (azizulhakimshuvo185@gmail.com)
- **Saha Reno** *(Corresponding Author)* — Department of CSE, AUST (reno.saha39@gmail.com)

---

## 🤝 Contributing

Contributions are welcome! Please open an issue or submit a pull request for bug fixes, feature additions, or documentation improvements.

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

> **Disclaimer**: VaxSight is a research framework intended for academic and public health research. It is not a certified medical device and should not replace professional clinical judgment.
