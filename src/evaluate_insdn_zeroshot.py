"""Fase 3: Gerbang Validasi Zero-Shot pada Dataset Eksternal InSDN.
Menguji model yang dilatih murni pada CIC-IDS2017 (tanpa retraining pada InSDN):
1. Original Robust RF (rf_model_robust.joblib)
2. Regularized Robust RF (rf_model_robust_reg.joblib)
3. Regularized + Calibrated Robust RF (rf_model_robust_reg_cal.joblib)
Evaluasi pada level flow dan level host-window (Src IP + jendela 2 detik, K >= 5, theta = 0.50).
"""
import os, json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from features import ROBUST_FEATURES, clean

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)
MODELS_DIR = os.path.join(REPO_ROOT, "models")
INSDN_CSV = os.path.join(REPO_ROOT, "data", "InSDN_Normal_and_Attack_Combined.csv")
LOG_DIR = os.path.join(REPO_ROOT, "logs", "anti_overfitting_logs")
os.makedirs(LOG_DIR, exist_ok=True)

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
INSDN_LABEL_MAP = {
    "Normal": "benign",
    "Probe": "portscan",
    "BFA": "bruteforce",
}

def main():
    print("=" * 72)
    print("FASE 3: VALIDASI ZERO-SHOT PADA DATASET INSDN (TANPA RETRAINING)")
    print("=" * 72)
    usecols = list(INSDN_TO_CIC2017_ROBUST_MAP.keys()) + ["Label", "Src IP", "Timestamp"]
    df = pd.read_csv(INSDN_CSV, usecols=lambda c: c.strip() in set(usecols), low_memory=False)
    df.columns = df.columns.str.strip()
    df["Label"] = df["Label"].astype(str).str.strip()
    df = df[df["Label"].isin(INSDN_LABEL_MAP)].copy()
    df["truth"] = df["Label"].map(INSDN_LABEL_MAP)
    df = df.rename(columns=INSDN_TO_CIC2017_ROBUST_MAP)
    df[ROBUST_FEATURES] = clean(df[ROBUST_FEATURES])

    # Parse Timestamp into 2-second buckets for host-window evaluation
    ts_parsed = pd.to_datetime(df["Timestamp"], dayfirst=True, errors="coerce")
    if ts_parsed.isna().mean() > 0.5:
        ts_parsed = pd.to_datetime(df["Timestamp"], errors="coerce")
    df["win_id"] = (ts_parsed.astype("int64") // 10**9) // 2

    print(f"Filtered InSDN rows: {len(df)} | Class counts: {df['truth'].value_counts().to_dict()}")
    print(f"Unique (Src IP, 2s-window) groups: {df.groupby(['Src IP', 'win_id']).ngroups}")

    models = {
        "Original_RF_Robust": joblib.load(os.path.join(MODELS_DIR, "rf_model_robust.joblib")),
        "Regularized_RF_Robust": joblib.load(os.path.join(MODELS_DIR, "rf_model_robust_reg.joblib")),
        "Reg_Calibrated_RF_Robust": joblib.load(os.path.join(MODELS_DIR, "rf_model_robust_reg_cal.joblib")),
    }

    X = df[ROBUST_FEATURES]
    y_true_flow = df["truth"].values
    yt_bin_flow = (y_true_flow != "benign").astype(int)

    summary = {}
    csv_rows = []

    for mname, mbundle in models.items():
        model = mbundle["model"]
        classes = list(model.classes_)
        probs = model.predict_proba(X)
        pred_cls = np.array([classes[i] for i in probs.argmax(axis=1)])
        confs = probs.max(axis=1)

        # 1. Flow-level metrics
        flow_f1_mac = f1_score(y_true_flow, pred_cls, labels=["benign", "bruteforce", "portscan"], average="macro", zero_division=0) * 100.0
        flow_rep = classification_report(y_true_flow, pred_cls, labels=["benign", "bruteforce", "portscan"], output_dict=True, zero_division=0)
        yp_bin_flow = (pred_cls != "benign").astype(int)
        flow_bin_prec = precision_score(yt_bin_flow, yp_bin_flow, zero_division=0) * 100.0
        flow_bin_rec = recall_score(yt_bin_flow, yp_bin_flow, zero_division=0) * 100.0
        flow_bin_f1 = f1_score(yt_bin_flow, yp_bin_flow, zero_division=0) * 100.0
        flow_fpr = float(((yt_bin_flow == 0) & (yp_bin_flow == 1)).sum()) / float((yt_bin_flow == 0).sum()) * 100.0

        print(f"\n--- {mname} ---")
        print(
            f"  [Flow-Level] Macro-F1={flow_f1_mac:.2f}% | Binary Attack Prec={flow_bin_prec:.2f}%, Rec={flow_bin_rec:.2f}%, F1={flow_bin_f1:.2f}%, FPR={flow_fpr:.2f}%\n"
            f"    Per-class Recall: benign={flow_rep['benign']['recall']*100:.2f}%, portscan={flow_rep['portscan']['recall']*100:.2f}%, bruteforce={flow_rep['bruteforce']['recall']*100:.2f}%"
        )

        # 2. Host-window level metrics (Src IP + 2s window, K >= 5, theta = 0.50)
        df_tmp = pd.DataFrame({
            "src_ip": df["Src IP"].values,
            "win_id": df["win_id"].values,
            "truth": y_true_flow,
            "pred": pred_cls,
            "conf": confs,
        })
        df_tmp["is_atk_pred"] = (df_tmp["pred"] != "benign") & (df_tmp["conf"] >= 0.50)

        # Ground truth per (src_ip, win_id): attack if >= 5 true attack flows in that 2s window, else benign
        df_tmp["is_atk_true"] = df_tmp["truth"] != "benign"
        grp = df_tmp.groupby(["src_ip", "win_id"], sort=False).agg(
            n_flows=("truth", "size"),
            n_true_atk=("is_atk_true", "sum"),
            n_pred_atk=("is_atk_pred", "sum"),
        )
        # Evaluate on active windows (benign windows with 0 true attack flows, attack windows with >= 5 true attack flows)
        ben_wins = grp[grp["n_true_atk"] == 0]
        atk_wins = grp[grp["n_true_atk"] >= 5]
        host_fp = int((ben_wins["n_pred_atk"] >= 5).sum())
        host_tn = int((ben_wins["n_pred_atk"] < 5).sum())
        host_tp = int((atk_wins["n_pred_atk"] >= 5).sum())
        host_fn = int((atk_wins["n_pred_atk"] < 5).sum())
        host_fpr = host_fp / max(1, (host_fp + host_tn)) * 100.0
        host_rec = host_tp / max(1, (host_tp + host_fn)) * 100.0
        host_prec = host_tp / max(1, (host_tp + host_fp)) * 100.0
        host_f1 = 2 * host_prec * host_rec / max(1e-9, host_prec + host_rec)

        print(
            f"  [Host-Window (W=2s, K>=5, theta=0.50)] Active Atk Windows={len(atk_wins)}, Benign Windows={len(ben_wins)}\n"
            f"    TP={host_tp}, FN={host_fn}, FP={host_fp}, TN={host_tn} | Prec={host_prec:.2f}%, Rec={host_rec:.2f}%, F1={host_f1:.2f}%, FPR={host_fpr:.2f}%"
        )

        row_dict = {
            "model": mname,
            "flow_f1_macro": round(flow_f1_mac, 2),
            "flow_bin_prec": round(flow_bin_prec, 2),
            "flow_bin_rec": round(flow_bin_rec, 2),
            "flow_bin_f1": round(flow_bin_f1, 2),
            "flow_fpr": round(flow_fpr, 2),
            "flow_rec_benign": round(flow_rep["benign"]["recall"] * 100.0, 2),
            "flow_rec_portscan": round(flow_rep["portscan"]["recall"] * 100.0, 2),
            "flow_rec_bruteforce": round(flow_rep["bruteforce"]["recall"] * 100.0, 2),
            "host_atk_windows": int(len(atk_wins)),
            "host_ben_windows": int(len(ben_wins)),
            "host_tp": host_tp,
            "host_fn": host_fn,
            "host_fp": host_fp,
            "host_tn": host_tn,
            "host_prec": round(host_prec, 2),
            "host_rec": round(host_rec, 2),
            "host_f1": round(host_f1, 2),
            "host_fpr": round(host_fpr, 2),
        }
        summary[mname] = row_dict
        csv_rows.append(row_dict)

    pd.DataFrame(csv_rows).to_csv(os.path.join(LOG_DIR, "fase3_insdn_zeroshot.csv"), index=False)
    with open(os.path.join(LOG_DIR, "fase3_insdn_zeroshot.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Fase 3 logs to {LOG_DIR}")

if __name__ == "__main__":
    main()
