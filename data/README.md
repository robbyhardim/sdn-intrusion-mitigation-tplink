# Datasets Placement Guide

Due to repository file-size limits, raw public dataset CSVs are not committed here. Place them in this `data/` directory to re-run training or InSDN evaluation:

1. **CIC-IDS2017 (`data/cicids2017/*.csv`)** — `MachineLearningCVE` CSV files (`Monday-WorkingHours`, `Tuesday-WorkingHours`, `Wednesday-workingHours`, `Thursday-WorkingHours-*`, `Friday-WorkingHours-*`) used by `src/train_anti_overfitting.py` and `src/verify_rev6_data.py`.
2. **InSDN (`data/InSDN_Normal_and_Attack_Combined.csv`)** — Combined `Normal_data.csv` + `OVS.csv` file (`205,167` rows) used by `src/evaluate_insdn_zeroshot.py` and `src/verify_rev7_details.py`.
