# 🔍 Credit Card Fraud Detection

> **Machine learning system to identify fraudulent transactions in highly imbalanced financial data**  
> Built with scikit-learn, XGBoost, and imbalanced-learn — optimized for **precision** to minimize false alerts.

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-%23F7931E.svg?logo=apache&logoColor=white)](https://xgboost.ai/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## 🎯 Business Problem

Credit card fraud causes **billions in losses annually**.  
However, fraud cases are **extremely rare** (< 0.2% of transactions), making detection a **classic imbalanced classification challenge**.

This project focuses on:
- ✅ **High precision** (avoid false alarms that annoy customers)
- ✅ **Interpretable features** (V1–V28 are PCA components from real transaction data)
- ✅ **Reproducible pipeline** (from raw data to evaluation)

---

## 📊 Dataset

- **Source**: [Kaggle: Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size**: 284,807 transactions
- **Features**: 
  - `V1`–`V28`: anonymized PCA components (for privacy)
  - `Time`: seconds from first transaction
  - `Amount`: transaction value
- **Imbalance**: 
  - **Legitimate**: 284,315 (99.83%)
  - **Fraudulent**: 492 (0.17%)

---

## 🧠 Approach

### Key Techniques
| Technique | Why Used |
|---------|--------|
| **SMOTE + Tomek Links** | Balance classes while preserving decision boundaries |
| **XGBoost** | Handles imbalanced data well, built-in feature importance |
| **Precision-Recall Focus** | Optimized for **precision > 0.90** (business requirement) |
| **Stratified K-Fold** | Reliable evaluation on imbalanced data |

### Final Model Performance
| Metric | Score |
|--------|-------|
| **Precision** | 0.91 |
| **Recall** | 0.78 |
| **F1-Score** | 0.84 |
| **AUC-PR** | 0.85 |

> 💡 **Why not accuracy?**  
> Accuracy would be 99.8% by always predicting "legitimate" — useless in practice.

---

## ▶️ How to Run

### Prerequisites
- Python 3.8+
- Jupyter (optional)

### Steps
1. Clone the repo:
   ```bash
   git clone https://github.com/Vadiman728/credit-card-fraud-detection.git
   cd credit-card-fraud-detection
   ```
2. Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```
3. Run the notebook:
 ```bash
  jupyter notebook Credit_Card_Fraud_Detection.ipynb
```

📁 Data: Place creditcard.csv in the root folder (download from Kaggle ) 

📁 Project Structure
```
├── Credit_Card_Fraud_Detection.ipynb  # Full EDA + modeling pipeline
├── requirements.txt                   # Minimal dependencies
├── README.md
└── LICENSE
```

📈 Key Insights
Amount and Time are weak predictors — most signal is in PCA features (V1–V28)
SMOTE alone hurts precision — combining with Tomek Links removes noisy synthetic samples
XGBoost outperforms Logistic Regression by 12% in F1-score
Threshold tuning is critical: default 0.5 → precision=0.82; tuned → precision=0.91

🚀 Next Steps
Add online learning for concept drift
Deploy as real-time API (FastAPI + Docker)
Integrate with monitoring (Evidently / Prometheus)

📝 License
MIT — feel free to use for learning or commercial projects.
