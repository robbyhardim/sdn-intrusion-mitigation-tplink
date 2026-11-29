"""Fase 1: Pelatihan Ulang Model Random Forest Anti-Overfitting (Profil Robust 18 Fitur).
Menerapkan:
1. Tree Regularization (max_depth, min_samples_leaf, min_samples_split, max_features)
2. Block/Session Group Split (StratifiedGroupKFold) + Laporan Train vs Test Gap
3. Feature Jitter Regularization (+/- 3% Gaussian noise saat fit)
4. Kalibrasi Probabilitas (CalibratedClassifierCV isotonic)
"""
import glob, os, time, json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold, RandomizedSearchCV
from sklearn.metrics import classification_report, f1_score, confusion_matrix
from features import ROBUST_FEATURES, clean

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)
_CANDIDATE_DATA_DIRS = [
    os.path.join(REPO_ROOT, "data", "cicids2017"),
    os.path.join(REPO_ROOT, "data"),
]
DATA_DIR = next((d for d in _CANDIDATE_DATA_DIRS if os.path.isdir(d)), _CANDIDATE_DATA_DIRS[0])
MODELS_DIR = os.path.join(REPO_ROOT, "models")
LOG_DIR = os.path.join(REPO_ROOT, "logs", "anti_overfitting_logs")
os.makedirs(LOG_DIR, exist_ok=True)

MAP = {"BENIGN": "benign", "PortScan": "portscan", "FTP-Patator": "bruteforce", "SSH-Patator": "bruteforce"}
FILES = [
    "Monday-WorkingHours", "Tuesday-WorkingHours", "Friday-WorkingHours-Afternoon-PortScan",
    "Wednesday-workingHours", "Thursday-WorkingHours-Morning-WebAttacks",
    "Thursday-WorkingHours-Afternoon-Infilteration", "Friday-WorkingHours-Morning"
]

CONTINUOUS_LEN_COLS = [
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Min Packet Length", "Max Packet Length", "Packet Length Mean", "Packet Length Std", "Packet Length Variance"
]

def load_grouped(max_benign=200000, block_size=500, seed=42):
    parts = []
    feat_set = set(ROBUST_FEATURES)
    group_offset = 0
    for f_idx, name in enumerate(FILES):
        path = glob.glob(os.path.join(DATA_DIR, name + "*.csv"))[0]
        df = pd.read_csv(path, encoding="latin1", usecols=lambda c: c.strip() in (feat_set | {"Label"}))
        df.columns = df.columns.str.strip()
        df = df[df["Label"].isin(MAP)].copy()
        df["label"] = df["Label"].map(MAP)
        # Assign temporal/burst block group BEFORE sampling or deduplication
        df["group_id"] = group_offset + (np.arange(len(df)) // block_size)
        group_offset = int(df["group_id"].max()) + 1
        if (df["label"] == "benign").all() and len(df) > 50000:
            # Sample whole blocks to preserve block integrity
            unique_grps = df["group_id"].unique()
            rng = np.random.RandomState(seed + f_idx)
            chosen_grps = rng.choice(unique_grps, size=min(len(unique_grps), 100), replace=False)
            df = df[df["group_id"].isin(chosen_grps)].copy()
        parts.append(df[ROBUST_FEATURES + ["label", "group_id"]])
        print(f"Loaded {name}: {len(df)} rows, {df['group_id'].nunique()} blocks")
    df = pd.concat(parts, ignore_index=True)
    df[ROBUST_FEATURES] = clean(df[ROBUST_FEATURES])
    n0 = len(df)
    # Deduplicate on feature+label keeping first occurrence (and its group_id)
    df = df.drop_duplicates(subset=ROBUST_FEATURES + ["label"]).reset_index(drop=True)
    print(f"Duplicates dropped: {n0} -> {len(df)} (dropped {n0 - len(df)})")
    ben = df[df.label == "benign"]
    if len(ben) > max_benign:
        ben = ben.sample(max_benign, random_state=seed)
    out = pd.concat([ben, df[df.label != "benign"]], ignore_index=True)
    return out

def apply_jitter(X_df, std_frac=0.03, seed=42):
    rng = np.random.RandomState(seed)
    Xj = X_df.copy()
    for col in CONTINUOUS_LEN_COLS:
        if col in Xj.columns:
            noise = rng.normal(1.0, std_frac, size=len(Xj))
            Xj[col] = np.clip(Xj[col].values * noise, 0.0, None)
    return Xj

def main():
    t_start = time.time()
    print("=" * 72)
    print("FASE 1: PELATIHAN ULANG ANTI-OVERFITTING (ROBUST 18 FITUR)")
    print("=" * 72)
    df = load_grouped(max_benign=200000, block_size=500, seed=42)
    print("Class counts after dedup:", df["label"].value_counts().to_dict())
    print("Unique block groups:", df["group_id"].nunique())

    X = df[ROBUST_FEATURES]
    y = df["label"]
    groups = df["group_id"]

    # Outer split via StratifiedGroupKFold (4 folds -> ~75% train, ~25% test with zero block leakage)
    sgkf_outer = StratifiedGroupKFold(n_splits=4)
    train_idx, test_idx = next(sgkf_outer.split(X, y, groups))
    Xtr, Xte = X.iloc[train_idx].reset_index(drop=True), X.iloc[test_idx].reset_index(drop=True)
    ytr, yte = y.iloc[train_idx].reset_index(drop=True), y.iloc[test_idx].reset_index(drop=True)
    gtr, gte = groups.iloc[train_idx].reset_index(drop=True), groups.iloc[test_idx].reset_index(drop=True)

    overlap = set(gtr).intersection(set(gte))
    print(f"Outer Group Split: Train={len(Xtr)} ({ytr.value_counts().to_dict()}), Test={len(Xte)} ({yte.value_counts().to_dict()}), Group overlap={len(overlap)}")

    # Apply +/- 3% Gaussian feature jitter ONLY on training features
    Xtr_jit = apply_jitter(Xtr, std_frac=0.03, seed=42)

    # Regularized hyperparameter grid
    param_dist = {
        "n_estimators": [100, 200],
        "max_depth": [8, 12, 16],
        "min_samples_leaf": [5, 10, 20],
        "min_samples_split": [10, 20],
        "max_features": ["sqrt", 0.5],
    }

    # Subsample up to 80,000 rows for RandomizedSearchCV preserving groups
    rng = np.random.RandomState(1)
    if len(Xtr_jit) > 80000:
        sub_idx = rng.choice(len(Xtr_jit), size=80000, replace=False)
    else:
        sub_idx = np.arange(len(Xtr_jit))

    search = RandomizedSearchCV(
        RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
        param_dist,
        n_iter=10,
        cv=StratifiedGroupKFold(n_splits=3),
        scoring="f1_macro",
        n_jobs=1,
        random_state=42,
    )
    search.fit(Xtr_jit.iloc[sub_idx], ytr.iloc[sub_idx], groups=gtr.iloc[sub_idx])
    print("Best regularized params:", search.best_params_, f"| Group-CV F1-macro: {search.best_score_*100:.2f}%")

    # Fit final regularized model on full jittered training split
    best_reg = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1, **search.best_params_)
    best_reg.fit(Xtr_jit, ytr)

    pred_tr = best_reg.predict(Xtr)
    pred_te = best_reg.predict(Xte)
    f1_tr = f1_score(ytr, pred_tr, average="macro") * 100
    f1_te = f1_score(yte, pred_te, average="macro") * 100
    gap_reg = f1_tr - f1_te

    print(f"\n[Regularized RF] Train Macro-F1: {f1_tr:.2f}% | Test Macro-F1: {f1_te:.2f}% | Train-Test Gap: {gap_reg:+.2f}%")
    print("Test Classification Report (Regularized RF):")
    print(classification_report(yte, pred_te, digits=4))

    # Compare with Original Unregularized RF evaluated on the SAME group-split test set
    m_orig = joblib.load(os.path.join(MODELS_DIR, "rf_model_robust.joblib"))
    rf_orig = m_orig["model"]
    # Also train an unregularized RF strictly on Xtr (no jitter) for fair Train-Test Gap comparison
    rf_unreg_fair = RandomForestClassifier(n_estimators=100, max_depth=None, min_samples_leaf=1, class_weight="balanced", random_state=42, n_jobs=-1)
    rf_unreg_fair.fit(Xtr, ytr)
    f1_tr_unreg = f1_score(ytr, rf_unreg_fair.predict(Xtr), average="macro") * 100
    f1_te_unreg = f1_score(yte, rf_unreg_fair.predict(Xte), average="macro") * 100
    gap_unreg = f1_tr_unreg - f1_te_unreg
    print(f"[Unregularized RF on same Group Split] Train Macro-F1: {f1_tr_unreg:.2f}% | Test Macro-F1: {f1_te_unreg:.2f}% | Train-Test Gap: {gap_unreg:+.2f}%")

    # Probability Calibration (Isotonic, 3-fold)
    cal_model = CalibratedClassifierCV(
        RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1, **search.best_params_),
        method="isotonic",
        cv=3,
    )
    cal_model.fit(Xtr_jit, ytr)
    pred_tr_cal = cal_model.predict(Xtr)
    pred_te_cal = cal_model.predict(Xte)
    f1_tr_cal = f1_score(ytr, pred_tr_cal, average="macro") * 100
    f1_te_cal = f1_score(yte, pred_te_cal, average="macro") * 100
    gap_cal = f1_tr_cal - f1_te_cal
    print(f"\n[Regularized + Isotonic Calibrated RF] Train Macro-F1: {f1_tr_cal:.2f}% | Test Macro-F1: {f1_te_cal:.2f}% | Train-Test Gap: {gap_cal:+.2f}%")
    print("Test Classification Report (Regularized + Calibrated RF):")
    print(classification_report(yte, pred_te_cal, digits=4))

    # Save models
    reg_path = os.path.join(MODELS_DIR, "rf_model_robust_reg.joblib")
    cal_path = os.path.join(MODELS_DIR, "rf_model_robust_reg_cal.joblib")
    joblib.dump({"model": best_reg, "features": ROBUST_FEATURES, "params": search.best_params_}, reg_path)
    joblib.dump({"model": cal_model, "features": ROBUST_FEATURES, "params": search.best_params_}, cal_path)
    print(f"Saved: {reg_path}")
    print(f"Saved: {cal_path}")

    # Save JSON summary log
    summary = {
        "best_params": search.best_params_,
        "cv_f1_macro": round(search.best_score_ * 100, 2),
        "unregularized_group_split": {"train_f1": round(f1_tr_unreg, 2), "test_f1": round(f1_te_unreg, 2), "gap": round(gap_unreg, 2)},
        "regularized_rf": {"train_f1": round(f1_tr, 2), "test_f1": round(f1_te, 2), "gap": round(gap_reg, 2)},
        "regularized_calibrated_rf": {"train_f1": round(f1_tr_cal, 2), "test_f1": round(f1_te_cal, 2), "gap": round(gap_cal, 2)},
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    with open(os.path.join(LOG_DIR, "fase1_training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Fase 1 completed in {summary['elapsed_sec']} s.")

if __name__ == "__main__":
    main()
