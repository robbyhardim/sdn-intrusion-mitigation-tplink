import os, sys, json
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)
sys.path.insert(0, BASE_DIR)
from features import ROBUST_FEATURES, clean

INSDN_CSV = os.path.join(REPO_ROOT, "data", "InSDN_Normal_and_Attack_Combined.csv")
MODEL_PATH = os.path.join(REPO_ROOT, "models", "rf_model_robust_reg.joblib")

INSDN_TO_CIC2017_ROBUST_MAP = {
    "Tot Fwd Pkts": "Total Fwd Packets",
    "Tot Bwd Pkts": "Total Backward Packets",
    "TotLen Fwd Pkts": "Total Length of Fwd Packets",
    "TotLen Bwd Pkts": "Total Length of Bwd Packets",
    "Fwd Pkt Len Max": "Fwd Packet Length Max",
    "Fwd Pkt Len Min": "Fwd Packet Length Min",
    "Fwd Pkt Len Mean": "Fwd Packet Length Mean",
    "Fwd Pkt Len Std": "Fwd Packet Length Std",
    "Bwd Pkt Len Max": "Bwd Packet Length Max",
    "Bwd Pkt Len Min": "Bwd Packet Length Min",
    "Bwd Pkt Len Mean": "Bwd Packet Length Mean",
    "Bwd Pkt Len Std": "Bwd Packet Length Std",
    "Pkt Len Min": "Min Packet Length",
    "Pkt Len Max": "Max Packet Length",
    "Pkt Len Mean": "Packet Length Mean",
    "Pkt Len Std": "Packet Length Std",
    "Pkt Len Var": "Packet Length Variance",
    "Down/Up Ratio": "Down/Up Ratio",
}
INSDN_LABEL_MAP = {"Normal": "benign", "Probe": "portscan", "BFA": "bruteforce"}

usecols = list(INSDN_TO_CIC2017_ROBUST_MAP.keys()) + ["Label", "Src IP", "Timestamp"]
df = pd.read_csv(INSDN_CSV, usecols=lambda c: c.strip() in set(usecols), low_memory=False)
df.columns = df.columns.str.strip()
df["Label"] = df["Label"].astype(str).str.strip()
df = df[df["Label"].isin(INSDN_LABEL_MAP)].copy()
df["truth"] = df["Label"].map(INSDN_LABEL_MAP)
df = df.rename(columns=INSDN_TO_CIC2017_ROBUST_MAP)
df[ROBUST_FEATURES] = clean(df[ROBUST_FEATURES])

ts_parsed = pd.to_datetime(df["Timestamp"], dayfirst=True, errors="coerce")
if ts_parsed.isna().mean() > 0.5:
    ts_parsed = pd.to_datetime(df["Timestamp"], errors="coerce")
df["win_id"] = (ts_parsed.astype("int64") // 10**9) // 2

model = joblib.load(MODEL_PATH)["model"]
classes = list(model.classes_)
probs = model.predict_proba(df[ROBUST_FEATURES])
pred_cls = np.array([classes[i] for i in probs.argmax(axis=1)])
confs = probs.max(axis=1)

df_tmp = pd.DataFrame({
    "src_ip": df["Src IP"].values,
    "win_id": df["win_id"].values,
    "is_atk_true": (df["truth"].values != "benign"),
    "is_probe_true": (df["truth"].values == "portscan"),
    "is_bfa_true": (df["truth"].values == "bruteforce"),
    "pred_non_benign": (pred_cls != "benign") & (confs >= 0.50),
    "pred_scan": (pred_cls == "portscan") & (confs >= 0.50),
    "pred_brute": (pred_cls == "bruteforce") & (confs >= 0.50),
})

grp = df_tmp.groupby(["src_ip", "win_id"], sort=False).agg(
    n_true_atk=("is_atk_true", "sum"),
    n_true_probe=("is_probe_true", "sum"),
    n_true_bfa=("is_bfa_true", "sum"),
    n_pred_atk=("pred_non_benign", "sum"),
    n_pred_scan=("pred_scan", "sum"),
    n_pred_brute=("pred_brute", "sum"),
).reset_index().sort_values(["win_id", "src_ip"]).reset_index(drop=True)

atk_wins = grp[grp["n_true_atk"] >= 5]
ben_wins = grp[grp["n_true_atk"] == 0]

atk_cal, atk_test = atk_wins.iloc[:22], atk_wins.iloc[22:]
ben_cal, ben_test = ben_wins.iloc[:3037], ben_wins.iloc[3037:]

print(f"CAL attack split: total={len(atk_cal)}, Probe={(atk_cal['n_true_probe']>=5).sum()}, BFA={(atk_cal['n_true_bfa']>=5).sum()}")
print(f"TEST attack split: total={len(atk_test)}, Probe={(atk_test['n_true_probe']>=5).sum()}, BFA={(atk_test['n_true_bfa']>=5).sum()}")

for name, aw, bw in [("FULL", atk_wins, ben_wins), ("CAL", atk_cal, ben_cal), ("TEST", atk_test, ben_test)]:
    pred_a = (aw["n_pred_brute"] >= 5) | (aw["n_pred_scan"] >= 30)
    pred_b = (bw["n_pred_brute"] >= 5) | (bw["n_pred_scan"] >= 30)
    tp = int(pred_a.sum())
    fp = int(pred_b.sum())
    rec = tp / len(aw) * 100
    fpr = fp / len(bw) * 100
    prec = tp / (tp + fp) * 100 if (tp + fp) else 0
    print(f"Class-specific (K_brute=5 OR K_scan=30) [{name:4s}]: TP={tp}/{len(aw)} ({rec:.2f}%), FP={fp}/{len(bw)} (FPR={fpr:.2f}%), Prec={prec:.2f}%")
