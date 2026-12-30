# LifeLine AI — Model Card & Evaluation Report

> **Medical Disclaimer:** All models below are trained on public/synthetic tabular datasets for educational screening demonstrations only. They are **not** certified medical devices and must not be used to diagnose or treat any condition.

Generated: `2026-12-29 07:41 UTC`  
Environment: Python `3.11.9`, scikit-learn `1.4.2`, XGBoost `3.2.0`, LightGBM `4.6.0`

## Summary of Selected Models (Held-Out 20% Stratified Test Set)

| Disease | Selected Model | Artifact Format | Explainability | ROC-AUC | PR-AUC | F1 | Recall | Precision | Accuracy | Brier |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Alzheimer's | `xgboost` | `xgboost_json` | Exact TreeSHAP (XGBoost native pred_contribs) | 0.8000 | 0.7228 | 0.6922 | 0.7340 | 0.6549 | 0.7301 | 0.1768 |
| Diabetes | `xgboost` | `xgboost_json` | Exact TreeSHAP (XGBoost native pred_contribs) | 0.8090 | 0.7891 | 0.7418 | 0.7610 | 0.7236 | 0.7356 | 0.1780 |
| Cancer | `xgboost` | `xgboost_json` | Exact TreeSHAP (XGBoost native pred_contribs) | 0.9663 | 0.9614 | 0.9352 | 0.9099 | 0.9619 | 0.9533 | 0.0531 |

## Alzheimer's

- **Dataset:** `alzheimers_data.csv` (74,283 rows; positive rate `41.3%`; zero-sentinels imputed: `0`)
- **Note:** Public multi-country tabular Alzheimer's risk dataset (74,283 rows). Compact 4-feature subset selected to match the web screening form.
- **Confusion Matrix (test set, threshold=0.5):** TN=6338, FP=2376, FN=1634, TP=4509

### 5-Fold Stratified CV Comparison (Training Set Only)

| Candidate | ROC-AUC (mean ± std) | PR-AUC | F1 | Recall | Precision | Accuracy | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `logistic_regression` | 0.7835 ± 0.0016 | 0.7007 | 0.6330 | 0.6043 | 0.6647 | 0.7104 | 0.1859 |
| `random_forest` | 0.7923 ± 0.0024 | 0.7160 | 0.6841 | 0.7211 | 0.6508 | 0.7247 | 0.1801 |
| `xgboost` **(selected)** | 0.7933 ± 0.0023 | 0.7176 | 0.6865 | 0.7265 | 0.6507 | 0.7257 | 0.1798 |
| `lightgbm` | 0.7926 ± 0.0024 | 0.7168 | 0.6838 | 0.7198 | 0.6512 | 0.7248 | 0.1802 |

### Normalized Feature Importance

- **Age (years):** `50.9%`
- **APOE-e4 Genetic Risk:** `32.1%`
- **Family History of Alzheimer's:** `15.9%`
- **Cognitive Test Score:** `1.1%`

## Diabetes

- **Dataset:** `PIMA_diabetes_dataset_synthv2.0.csv` (50,000 rows; positive rate `49.9%`; zero-sentinels imputed: `29`)
- **Note:** Synthetic PIMA Diabetes v2.0 dataset (50,000 rows). Physiologically impossible 0 values in Glucose/BMI are treated as missing and median-imputed strictly on training folds. Not clinical patient data.
- **Confusion Matrix (test set, threshold=0.5):** TN=3557, FP=1451, FN=1193, TP=3799

### 5-Fold Stratified CV Comparison (Training Set Only)

| Candidate | ROC-AUC (mean ± std) | PR-AUC | F1 | Recall | Precision | Accuracy | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `logistic_regression` | 0.7660 ± 0.0044 | 0.7401 | 0.6954 | 0.6927 | 0.6983 | 0.6971 | 0.1973 |
| `random_forest` | 0.8024 ± 0.0049 | 0.7791 | 0.7388 | 0.7601 | 0.7187 | 0.7317 | 0.1808 |
| `xgboost` **(selected)** | 0.8071 ± 0.0042 | 0.7861 | 0.7406 | 0.7625 | 0.7201 | 0.7334 | 0.1786 |
| `lightgbm` | 0.8063 ± 0.0043 | 0.7844 | 0.7400 | 0.7612 | 0.7201 | 0.7330 | 0.1790 |

### Normalized Feature Importance

- **Fasting Glucose (mg/dL):** `46.0%`
- **Age (years):** `33.7%`
- **Body Mass Index (BMI):** `15.2%`
- **Family History (DPF):** `5.2%`

## Cancer

- **Dataset:** `The_Cancer_data_1500_V2.csv` (1,500 rows; positive rate `37.1%`; zero-sentinels imputed: `0`)
- **Note:** Public tabular cancer risk dataset (1,500 rows, 8 lifestyle and history features). Intended for educational risk-screening demos only.
- **Confusion Matrix (test set, threshold=0.5):** TN=185, FP=4, FN=10, TP=101

### 5-Fold Stratified CV Comparison (Training Set Only)

| Candidate | ROC-AUC (mean ± std) | PR-AUC | F1 | Recall | Precision | Accuracy | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `logistic_regression` | 0.9170 ± 0.0098 | 0.8814 | 0.7945 | 0.7579 | 0.8352 | 0.8542 | 0.1063 |
| `random_forest` | 0.9447 ± 0.0068 | 0.9282 | 0.8707 | 0.8318 | 0.9152 | 0.9083 | 0.0966 |
| `xgboost` **(selected)** | 0.9496 ± 0.0051 | 0.9369 | 0.8899 | 0.8632 | 0.9190 | 0.9208 | 0.0720 |
| `lightgbm` | 0.9454 ± 0.0071 | 0.9302 | 0.8760 | 0.8429 | 0.9149 | 0.9117 | 0.0757 |

### Normalized Feature Importance

- **Personal Cancer History:** `27.5%`
- **Genetic Risk Level:** `19.4%`
- **Gender:** `13.8%`
- **Smoking Status:** `11.7%`
- **Alcohol Intake (units/week):** `7.5%`
- **Age (years):** `7.2%`
- **Body Mass Index (BMI):** `7.0%`
- **Physical Activity (hrs/week):** `5.9%`
