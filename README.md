# Closed-Loop Intrusion Mitigation for TP-Link Omada SDN

Repository for the feasibility study: *"Design and Latency Modeling of Automated Closed-Loop Intrusion Mitigation for TP-Link Omada SDN Using Random Forest and REST API: A Feasibility Study"*.

## Repository Structure

- `src/` — Detection pipeline (`sniffer.py`, `features.py`, `inference.py`, `mitigator.py`, `main.py`), anti-overfitting training (`train_anti_overfitting.py`), 10-seed mixed-traffic simulation (`run_simulation_hardened.py`), zero-shot & split-calibrated InSDN evaluation (`evaluate_insdn_zeroshot.py`, `verify_rev6_data.py`, `verify_rev7_details.py`), PoC revision experiments (`run_poc_stage1_revision.py`: `(W, K)` grid on `Regularized_RF_Robust`, `t_ext` micro-benchmark, log-normal MRT sensitivity, `theta*` validation, overlapping-rate harness, and InSDN per-class F1), and baseline scripts.
- `models/` — Pre-trained scikit-learn Random Forest models (`rf_model_robust_reg.joblib`, `rf_model_robust_reg_cal.joblib`, `rf_model_robust.joblib`, and ablation models).
- `logs/anti_overfitting_logs/` — Experimental JSON/CSV/log artifacts (`poc_stage1_results.json` and baseline logs) backing all tables and figures in the manuscript.
- `figures/` — Bilingual (EN/ID) 300-DPI architecture, latency (`timeline_diagram.png/.svg`, `mrt_breakdown.png`), and evaluation figures.
- `data/` — Dataset placement instructions (raw public CSVs are excluded from git due to file size).

## Quick Reproduction

```bash
pip install -r requirements.txt

# 1. Run 10-seed hardened mixed-traffic simulation (uses models/ & writes to logs/)
python src/run_simulation_hardened.py

# 2. Run PoC revision experiments (W/K grid, t_ext benchmark, log-normal MRT, overlapping harness, InSDN per-class F1)
python src/run_poc_stage1_revision.py

# 3. (Optional, requires InSDN_Normal_and_Attack_Combined.csv in data/)
python src/evaluate_insdn_zeroshot.py
python src/verify_rev7_details.py

# 4. (Optional, requires CIC-IDS2017 CSVs in data/cicids2017/)
python src/train_anti_overfitting.py
```

All scripts resolve `models/`, `logs/`, `data/`, and `figures/` via relative paths anchored to the repository root.
