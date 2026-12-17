# ROADGUARD AI 2.0 — Scientific Limitations & Future Scope

## Current Limitations
1. **Synthetic Benchmarks vs Empirical Crash Logs:** Both `synthetic_dev_road_segments.csv` and `synthetic_dev_severity.csv`, as well as seeded `accident_records` (`synthetic_corridor_demo`), are synthetic/demonstration datasets used to validate ML engineering, DBSCAN clustering, and calibration pipelines. They do **not** represent statistically calibrated real-world collision probabilities.
2. **Computer Vision Model Weights:** `ultralytics` and custom road-hazard YOLO weights (`ml/models/roadguard_yolo.pt`) are not bundled in the repository; unless trained weights are supplied, the CV lab runs a clearly labelled Non-AI heuristic region-proposal workflow requiring human confirmation.
3. **Optional Runtime Packages:** In environments without `lightgbm`, `shap`, `cv2`, `geopandas`, or `osmnx`, ROADGUARD AI 2.0 executes verified built-in `scikit-learn`/`xgboost`/`scipy`/`networkx`/`pydeck` implementations.
4. **OpenStreetMap & Open-Meteo Coverage:** OSM lacks live traffic density and verified engineering pavement condition; Open-Meteo gridded reanalysis may miss localized microclimates.
5. **Non-Causal Simulator & Non-Binding Routing:** Intervention simulation reflects model sensitivity under stated assumptions, and SafeRoute AI cannot guarantee route safety.

## Future Scope
- Partner with State PWD / MoRTH / Police IRAD-iRAD repositories for geographically and temporally matched segment-level crash calibration.
- Train and quantize a multi-class YOLO hazard detector (`roadguard_yolo.onnx`) on licensed public pothole/signage benchmarks (e.g., RDD2022).
- Integrate district IoT weather stations and live ambulance/EMS dispatch feeds for dynamic severity & routing updates.
