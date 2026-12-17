# ROADGUARD AI (Version 1.0) — AI, Geospatial & Risk Methodology

## 1. Hybrid Multi-Factor Risk Assessment
- **Rule-Based Heuristic Index (0–100):** Aggregates four transparent domain blocks—Infrastructure (surface condition, curvature, lighting, signage, intersection density, width, gradient), Environment (weather, rainfall, visibility), Traffic/Speed Context (posted speed, speed-curvature alignment mismatch, historical incidents), and Location/Hazards.
- **Supervised ML Pipeline:** Compares Logistic Regression, Random Forest, Gradient Boosting, and XGBoost using 5-fold `StratifiedKFold` cross-validation and an 80/20 stratified hold-out test split after deduplication.

## 2. Geospatial Geometry Extraction
- **Curvature Index:** Combines cumulative bearing-change rate (deg/km), maximum turn angle, and polyline sinuosity (`path_length / chord_length`).
- **Intersection Density:** Constructs a `networkx` spatial graph to count degree >= 3 junctions within a corridor radius.

## 3. Explainable AI & Transparency
- **Global:** Hold-out `permutation_importance` (F1-macro drop) + native estimator weights.
- **Local:** Uses `shap` when installed, or deterministic neutral-baseline perturbation attribution, paired with missing-input lists and completeness %.

## 4. Multi-Criteria Prioritization Formula
`Priority = 0.35 * Risk + 0.20 * Evidence + 0.20 * InfraDeficit + 0.15 * QuickWinFeasibility + 0.10 * DataConfidence`
