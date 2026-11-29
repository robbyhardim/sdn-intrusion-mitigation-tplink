import os, sys, json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, classification_report

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)
sys.path.insert(0, BASE_DIR)
from features import ROBUST_FEATURES, clean
from train_anti_overfitting import load_grouped, apply_jitter

INSDN_DIR = os.path.join(REPO_ROOT, "data")
INSDN_CSV = os.path.join(INSDN_DIR, "InSDN_Normal_and_Attack_Combined.csv")
MODEL_PATH = os.path.join(REPO_ROOT, "models", "rf_model_robust_reg.joblib")
LOG_DIR = os.path.join(REPO_ROOT, "logs", "anti_overfitting_logs")

out_report = {}

print("=" * 72)
print("1. R6 CHECK: INSDN DIRECTORY & COMBINED CSV LABEL COMPOSITION")
print("=" * 72)
insdn_files = os.listdir(INSDN_DIR)
print("Files in InSDN directory:", insdn_files)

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

usecols = list(INSDN_TO_CIC2017_ROBUST_MAP.keys()) + ["Label", "Src IP", "Timestamp"]
df_all = pd.read_csv(INSDN_CSV, usecols=lambda c: c.strip() in set(usecols), low_memory=False)
df_all.columns = df_all.columns.str.strip()
df_all["Label"] = df_all["Label"].astype(str).str.strip()
all_label_counts = df_all["Label"].value_counts().to_dict()
print(f"Total rows in InSDN_Normal_and_Attack_Combined.csv: {len(df_all)}")
print("All Label counts in Combined CSV:", all_label_counts)
out_report["R6_insdn_total_rows"] = len(df_all)
out_report["R6_insdn_all_labels"] = all_label_counts

print("\n" + "=" * 72)
print("2. R1 CHECK: INSDN PER-CLASS WINDOW RECALL & 50:50 CALIBRATION-TEST SPLIT")
print("=" * 72)
INSDN_LABEL_MAP = {"Normal": "benign", "Probe": "portscan", "BFA": "bruteforce"}
df = df_all[df_all["Label"].isin(INSDN_LABEL_MAP)].copy()
df["truth"] = df["Label"].map(INSDN_LABEL_MAP)
df = df.rename(columns=INSDN_TO_CIC2017_ROBUST_MAP)
df[ROBUST_FEATURES] = clean(df[ROBUST_FEATURES])

ts_parsed = pd.to_datetime(df["Timestamp"], dayfirst=True, errors="coerce")
if ts_parsed.isna().mean() > 0.5:
    ts_parsed = pd.to_datetime(df["Timestamp"], errors="coerce")
df["win_id"] = (ts_parsed.astype("int64") // 10**9) // 2

mbundle = joblib.load(MODEL_PATH)
model = mbundle["model"]
classes = list(model.classes_)
probs = model.predict_proba(df[ROBUST_FEATURES])
pred_cls = np.array([classes[i] for i in probs.argmax(axis=1)])
confs = probs.max(axis=1)

df_tmp = pd.DataFrame({
    "src_ip": df["Src IP"].values,
    "win_id": df["win_id"].values,
    "truth": df["truth"].values,
    "is_atk_true": (df["truth"].values != "benign"),
    "is_probe_true": (df["truth"].values == "portscan"),
    "is_bfa_true": (df["truth"].values == "bruteforce"),
    "pred_non_benign": (pred_cls != "benign") & (confs >= 0.50),
    "pred_scan": (pred_cls == "portscan") & (confs >= 0.50),
    "pred_brute": (pred_cls == "bruteforce") & (confs >= 0.50),
})

grp = df_tmp.groupby(["src_ip", "win_id"], sort=False).agg(
    n_flows=("truth", "size"),
    n_true_atk=("is_atk_true", "sum"),
    n_true_probe=("is_probe_true", "sum"),
    n_true_bfa=("is_bfa_true", "sum"),
    n_pred_atk=("pred_non_benign", "sum"),
    n_pred_scan=("pred_scan", "sum"),
    n_pred_brute=("pred_brute", "sum"),
).reset_index()

# Sort chronologically by win_id, then src_ip
grp = grp.sort_values(["win_id", "src_ip"]).reset_index(drop=True)

atk_wins = grp[grp["n_true_atk"] >= 5]
trans_wins = grp[(grp["n_true_atk"] >= 1) & (grp["n_true_atk"] < 5)]
ben_wins = grp[grp["n_true_atk"] == 0]

n_probe_wins = int((atk_wins["n_true_probe"] >= 5).sum())
n_bfa_wins = int((atk_wins["n_true_bfa"] >= 5).sum())
print(f"Active attack windows (n_true_atk>=5): {len(atk_wins)} (Probe windows={n_probe_wins}, BFA windows={n_bfa_wins})")
print("Attack windows detail (n_true_probe, n_true_bfa, n_pred_atk, n_pred_scan, n_pred_brute):")
for idx, r in atk_wins.iterrows():
    if r["n_true_bfa"] > 0 or r["n_pred_atk"] < 60:
        print(f"  win={r['win_id']} ip={r['src_ip']} | true_probe={r['n_true_probe']} true_bfa={r['n_true_bfa']} | pred_atk={r['n_pred_atk']} (scan={r['n_pred_scan']}, brute={r['n_pred_brute']})")
print("Transition windows (1..4 attack flows):")
print(trans_wins[["src_ip", "win_id", "n_flows", "n_true_probe", "n_true_bfa", "n_pred_atk"]])

print("\nPer-class Recall across K on full InSDN (theta=0.50):")
r1_full_k = {}
for K in [5, 10, 20, 30, 50]:
    tp_all = int((atk_wins["n_pred_atk"] >= K).sum())
    tp_probe = int(((atk_wins["n_true_probe"] >= 5) & (atk_wins["n_pred_atk"] >= K)).sum())
    tp_bfa = int(((atk_wins["n_true_bfa"] >= 5) & (atk_wins["n_pred_atk"] >= K)).sum())
    fp_ben = int((ben_wins["n_pred_atk"] >= K).sum())
    rec_all = tp_all / len(atk_wins) * 100.0
    rec_probe = (tp_probe / n_probe_wins * 100.0) if n_probe_wins else 0.0
    rec_bfa = (tp_bfa / n_bfa_wins * 100.0) if n_bfa_wins else 0.0
    fpr = fp_ben / len(ben_wins) * 100.0
    prec = tp_all / (tp_all + fp_ben) * 100.0 if (tp_all + fp_ben) else 0.0
    f1 = 2 * prec * rec_all / (prec + rec_all) if (prec + rec_all) else 0.0
    print(f"  K={K:2d} | TP={tp_all:2d}/{len(atk_wins)} (Probe={tp_probe}/{n_probe_wins} [{rec_probe:.1f}%], BFA={tp_bfa}/{n_bfa_wins} [{rec_bfa:.1f}%]) | FP={fp_ben:3d} (FPR={fpr:.2f}%) | Prec={prec:.2f}% | F1={f1:.2f}%")
    r1_full_k[str(K)] = {
        "tp_all": tp_all, "tp_probe": tp_probe, "tp_bfa": tp_bfa, "fp": fp_ben,
        "rec_all": round(rec_all, 2), "rec_probe": round(rec_probe, 2), "rec_bfa": round(rec_bfa, 2),
        "fpr": round(fpr, 2), "prec": round(prec, 2), "f1": round(f1, 2)
    }

# Split 50:50 stratified by window class (first 50% of attack windows + first 50% of benign windows chronologically as Calibration, second 50% as Held-Out Test)
atk_cal, atk_test = atk_wins.iloc[:len(atk_wins)//2], atk_wins.iloc[len(atk_wins)//2:]
ben_cal, ben_test = ben_wins.iloc[:len(ben_wins)//2], ben_wins.iloc[len(ben_wins)//2:]
print(f"\nChronological 50:50 Split -> Calibration: {len(atk_cal)} atk + {len(ben_cal)} ben | Held-Out Test: {len(atk_test)} atk + {len(ben_test)} ben")
r1_split = {}
for K in [5, 10, 20, 30, 50]:
    # Cal
    tp_c = int((atk_cal["n_pred_atk"] >= K).sum())
    fp_c = int((ben_cal["n_pred_atk"] >= K).sum())
    rec_c = tp_c / len(atk_cal) * 100.0
    fpr_c = fp_c / len(ben_cal) * 100.0
    prec_c = tp_c / (tp_c + fp_c) * 100.0 if (tp_c + fp_c) else 0.0
    f1_c = 2 * prec_c * rec_c / (prec_c + rec_c) if (prec_c + rec_c) else 0.0
    # Test
    tp_t = int((atk_test["n_pred_atk"] >= K).sum())
    fp_t = int((ben_test["n_pred_atk"] >= K).sum())
    rec_t = tp_t / len(atk_test) * 100.0
    fpr_t = fp_t / len(ben_test) * 100.0
    prec_t = tp_t / (tp_t + fp_t) * 100.0 if (tp_t + fp_t) else 0.0
    f1_t = 2 * prec_t * rec_t / (prec_t + rec_t) if (prec_t + rec_t) else 0.0
    print(f"  K={K:2d} | [CAL] TP={tp_c:2d}/{len(atk_cal)} FP={fp_c:3d} Rec={rec_c:6.2f}% FPR={fpr_c:5.2f}% Prec={prec_c:6.2f}% F1={f1_c:6.2f}% || [TEST] TP={tp_t:2d}/{len(atk_test)} FP={fp_t:3d} Rec={rec_t:6.2f}% FPR={fpr_t:5.2f}% Prec={prec_t:6.2f}% F1={f1_t:6.2f}%")
    r1_split[str(K)] = {
        "cal": {"tp": tp_c, "fn": len(atk_cal)-tp_c, "fp": fp_c, "tn": len(ben_cal)-fp_c, "rec": round(rec_c, 2), "fpr": round(fpr_c, 2), "prec": round(prec_c, 2), "f1": round(f1_c, 2)},
        "test": {"tp": tp_t, "fn": len(atk_test)-tp_t, "fp": fp_t, "tn": len(ben_test)-fp_t, "rec": round(rec_t, 2), "fpr": round(fpr_t, 2), "prec": round(prec_t, 2), "f1": round(f1_t, 2)},
    }

out_report["R1_n_probe_wins"] = n_probe_wins
out_report["R1_n_bfa_wins"] = n_bfa_wins
out_report["R1_full_k"] = r1_full_k
out_report["R1_split_50_50"] = r1_split

print("\n" + "=" * 72)
print("3. R4 ABLATION: PRUNING ONLY vs JITTER ONLY vs COMBINED ON GROUP SPLIT")
print("=" * 72)
df_cic = load_grouped(max_benign=200000, block_size=500, seed=42)
X = df_cic[ROBUST_FEATURES]
y = df_cic["label"]
groups = df_cic["group_id"]
sgkf = StratifiedGroupKFold(n_splits=4)
tr_idx, te_idx = next(sgkf.split(X, y, groups))
Xtr, Xte = X.iloc[tr_idx].reset_index(drop=True), X.iloc[te_idx].reset_index(drop=True)
ytr, yte = y.iloc[tr_idx].reset_index(drop=True), y.iloc[te_idx].reset_index(drop=True)
Xtr_jit = apply_jitter(Xtr, std_frac=0.03, seed=42)

configs = [
    ("Unregularized_NoJitter", dict(n_estimators=100, max_depth=None, min_samples_leaf=1, random_state=42, class_weight="balanced", n_jobs=-1), Xtr),
    ("JitterOnly_Unpruned", dict(n_estimators=100, max_depth=None, min_samples_leaf=1, random_state=42, class_weight="balanced", n_jobs=-1), Xtr_jit),
    ("PruningOnly_NoJitter", dict(n_estimators=100, max_depth=8, min_samples_leaf=5, min_samples_split=10, max_features="sqrt", random_state=42, class_weight="balanced", n_jobs=-1), Xtr),
    ("Combined_Pruning_Plus_Jitter", dict(n_estimators=100, max_depth=8, min_samples_leaf=5, min_samples_split=10, max_features="sqrt", random_state=42, class_weight="balanced", n_jobs=-1), Xtr_jit),
]

r4_ablation = {}
for cname, params, X_fit in configs:
    clf = RandomForestClassifier(**params)
    clf.fit(X_fit, ytr)
    p_tr = clf.predict(Xtr)
    p_te = clf.predict(Xte)
    f1_tr = f1_score(ytr, p_tr, average="macro") * 100.0
    f1_te = f1_score(yte, p_te, average="macro") * 100.0
    rep_te = classification_report(yte, p_te, output_dict=True, zero_division=0)
    gap = f1_tr - f1_te
    print(f"  {cname:30s} | Train={f1_tr:6.2f}% | Test={f1_te:6.2f}% | Gap={gap:+6.2f}% | Benign={rep_te['benign']['f1-score']*100:.2f}% Brute={rep_te['bruteforce']['f1-score']*100:.2f}% Scan={rep_te['portscan']['f1-score']*100:.2f}%")
    r4_ablation[cname] = {
        "train_macro_f1": round(f1_tr, 2),
        "test_macro_f1": round(f1_te, 2),
        "gap": round(gap, 2),
        "test_f1_benign": round(rep_te["benign"]["f1-score"] * 100, 2),
        "test_f1_bruteforce": round(rep_te["bruteforce"]["f1-score"] * 100, 2),
        "test_f1_portscan": round(rep_te["portscan"]["f1-score"] * 100, 2),
    }

out_report["R4_ablation"] = r4_ablation
with open(os.path.join(LOG_DIR, "rev6_verification.json"), "w", encoding="utf-8") as f:
    json.dump(out_report, f, indent=2)
print("\nSaved rev6_verification.json successfully!")
