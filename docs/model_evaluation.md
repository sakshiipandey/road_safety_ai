# ROADGUARD AI (Version 1.0) — Model Evaluation Summary

> **Benchmark Dataset Note:** All supervised metrics below were measured on the 20% stratified hold-out split (`n = 300`) and 5-fold StratifiedKFold CV (`n = 1,200`) of `data/processed/synthetic_dev_road_segments.csv` (`is_synthetic_development_data = true`).

| Algorithm | CV F1-Macro (Mean +/- Std) | Test Accuracy | Test Precision (Macro) | Test Recall (Macro) | Test F1-Macro | Test ROC-AUC (OVR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** *(Selected)* | **0.7873 +/- 0.0207** | **0.8333** | **0.8117** | **0.8489** | **0.8247** | **0.9566** |
| XGBoost | 0.7468 +/- 0.0512 | 0.7533 | 0.7700 | 0.6852 | 0.7138 | 0.9153 |
| Random Forest | 0.7253 +/- 0.0628 | 0.7633 | 0.7532 | 0.7255 | 0.7376 | 0.8943 |
| Gradient Boosting | 0.7248 +/- 0.0543 | 0.7267 | 0.7294 | 0.6433 | 0.6692 | 0.8837 |

## Key Engineering Controls Verified
- Exact feature deduplication executed **prior** to splitting.
- Missingness on `road_width_m` (12%), `gradient_pct` (14%), and `visibility_m` (8%) imputed cleanly inside each CV fold.
- Predictions and inputs are logged to `logs/prediction_monitoring.jsonl` with `verified_ground_truth: null` so unverified feedback never corrupts training labels.
