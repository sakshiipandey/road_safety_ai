# ROADGUARD AI 2.0 — Model Evaluation Report

> **Dataset Provenance:** All supervised metrics below were measured on the 20% stratified hold-out split and 5-fold cross-validation of clearly labelled synthetic development benchmarks (`synthetic_dev_road_segments.csv`, `n=1,500`; `synthetic_dev_severity.csv`, `n=1,600`). They validate pipeline engineering and calibration—**not** real-world crash prediction rates.

## 1. Predictive Road Risk Model (`rg-ml-v2.0-logisticregression`)
- **Validation Strategy:** Feature deduplication prior to splitting; 5-fold `StratifiedKFold` CV (`n=1,200`), 5-fold `StratifiedGroupKFold` Spatial/Corridor CV (`corridor_cluster`), and 20% stratified hold-out test (`n=300`).
- **LightGBM Status in Runtime:** Not installed locally (`lightgbm_installed: false`); `HistGradientBoostingClassifier` executed as native histogram boosting benchmark alongside `XGBoost`, `RandomForest`, and `LogisticRegression`.

| Algorithm | Stratified CV F1-Macro | Spatial Group CV F1-Macro | Test Accuracy | Test F1-Macro | Test ROC-AUC (OVR) | Test PR-AUC (Macro) | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression** *(Selected)* | **0.7873 +/- 0.0207** | **0.8011** | **0.8500** | **0.8413** | **0.9569** | **0.9178** | **0.0780** |
| RandomForest | 0.7261 +/- 0.0628 | 0.7332 | 0.7467 | 0.7355 | 0.8922 | 0.8137 | 0.1290 |
| HistGradientBoosting | 0.7355 +/- 0.0462 | 0.7375 | 0.7467 | 0.7011 | 0.9112 | 0.8295 | 0.1111 |
| XGBoost | 0.7469 +/- 0.0452 | 0.7516 | 0.7333 | 0.6858 | 0.9108 | 0.8294 | 0.1099 |

## 2. Accident Severity Prediction Model (`rg-sev-v2.0-logisticregression`)
- **Classes:** `Minor`, `Serious`, `Fatal` (`n=1,600`, hold-out `n=320`).
- **Selected Model:** `LogisticRegression` (Test Accuracy `0.8531`, Test F1-Macro `0.8479`, ROC-AUC `0.9626`, PR-AUC `0.9315`, Brier `0.0732`; calibrated sigmoid variant achieved Accuracy `0.8656`, F1-Macro `0.8587`, ROC-AUC `0.9645`, PR-AUC `0.9360`, Brier `0.0905`).
- **Tree Benchmarks:** `XGBoost` (F1-Macro `0.7931`, ROC-AUC `0.9451`), `HistGradientBoosting` (F1-Macro `0.7864`, ROC-AUC `0.9431`), `RandomForest` (F1-Macro `0.7835`, ROC-AUC `0.9243`).
