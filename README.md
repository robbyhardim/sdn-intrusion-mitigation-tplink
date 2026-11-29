# Closed-Loop Intrusion Mitigation for TP-Link Omada SDN

Repository for the feasibility study: *"Design and Latency Modeling of Automated Closed-Loop Intrusion Mitigation for TP-Link Omada SDN Using Random Forest and REST API: A Feasibility Study"*.

## Repository Structure

- `src/` — Detection pipeline (`sniffer.py`, `features.py`, `inference.py`, `mitigator.py`, `main.py`), anti-overfitting training (`train_anti_overfitting.py`), 10-seed mixed-traffic simulation (`run_simulation_hardened.py`), zero-shot & split-calibrated InSDN evaluation (`evaluate_insdn_zeroshot.py`, `verify_rev6_data.py`, `verify_rev7_details.py`), and baseline scripts.
- `models/` — Pre-trained scikit-learn Random Forest models (`rf_model_robust_reg.joblib`, `rf_model_robust_reg_cal.joblib`, `rf_model_robust.joblib`, and ablation models).
- `logs/anti_overfitting_logs/` — Experimental JSON/CSV/log artifacts backing all tables and figures in the manuscript.
- `figures/` — Bilingual (EN/ID) 300-DPI architecture, latency, and evaluation figures.
- `data/` — Dataset placement instructions (raw public CSVs are excluded from git due to file size).

## Quick Reproduction

```bash
pip install -r requirements.txt

# 1. Run 10-seed hardened mixed-traffic simulation (uses models/ & writes to logs/)
python src/run_simulation_hardened.py

# 2. (Optional, requires InSDN_Normal_and_Attack_Combined.csv in data/)
python src/evaluate_insdn_zeroshot.py
python src/verify_rev7_details.py

# 3. (Optional, requires CIC-IDS2017 CSVs in data/cicids2017/)
python src/train_anti_overfitting.py
```

All scripts resolve `models/`, `logs/`, `data/`, and `figures/` via relative paths anchored to the repository root.
