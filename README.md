# Credit Card Fraud Detection using Tabular Neural Networks

**Author:** Shivanshu Asthana  
**Course:** M.Tech (1st Semester) — Machine Learning Project  

## Overview
An end-to-end Deep Learning pipeline built in PyTorch to detect fraudulent credit card transactions on the **Sparkov Simulated Transactions** dataset (`1,296,675` training rows and `555,719` unseen test rows).

## Architecture & Feature Engineering
* **Domain Feature Engineering:**
  * **Spatial:** Haversine distance (`haversine_km`) between cardholder coordinates and merchant location.
  * **Temporal:** Cyclical sine/cosine encoding of transaction hour (`hour_sin`, `hour_cos`), day of week, and weekend flag.
  * **Behavioral/Demographic:** Customer age at transaction time, log-transformed transaction amount (`log_amt`), and log-transformed city population (`log_city_pop`).
* **Model (`FraudTabularNN`):**
  * Learned **Entity Embeddings** for high-cardinality categorical features (`category`, `gender`, `state`) concatenated with standardized continuous features.
  * 3-layer MLP (`128 -> 64 -> 32 -> 1`) with `BatchNorm1d`, `SiLU` activations, and `Dropout` regularization.
* **Imbalance Handling:** Weighted Binary Cross-Entropy (`BCEWithLogitsLoss(pos_weight=15.0)`) paired with validation-set F1 threshold optimization (`threshold = 0.9051`).

## Unseen Test Set Results (`fraudTest.csv`)
| Metric | Score |
| :--- | :---: |
| **PR-AUC** | **0.8410** |
| **ROC-AUC** | **0.9965** |
| **Fraud Precision** | **0.82** |
| **Fraud Recall** | **0.75** |
| **Fraud F1-Score** | **0.79** |

![Evaluation Results](results/evaluation_results.png)

## Repository Structure
```text
├── data/
│   ├── fraudTrain.csv          # Tracked via Git LFS
│   └── fraudTest.csv           # Tracked via Git LFS
├── models/
│   └── best_fraud_nn.pt        # Best validation PR-AUC PyTorch checkpoint
├── results/
│   └── evaluation_results.png  # Confusion Matrix & Precision-Recall Curve
└── README.md
