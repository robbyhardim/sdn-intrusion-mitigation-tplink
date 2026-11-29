"""Pelatihan Random Forest dari CSV CIC-IDS2017 (MachineLearningCVE) di folder data_public.
Kelas: benign, portscan (Fri-PortScan), bruteforce (FTP-Patator + SSH-Patator, Tue).
Jalankan: python train.py [--max-benign 200000]
"""
import argparse, glob, os, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from features import FEATURES, ROBUST_FEATURES, clean

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_public")
MAP = {"BENIGN": "benign", "PortScan": "portscan", "FTP-Patator": "bruteforce", "SSH-Patator": "bruteforce"}
# Berkas yang dipakai: benign dari semua hari, serangan hanya yang relevan.
FILES = ["Monday-WorkingHours", "Tuesday-WorkingHours", "Friday-WorkingHours-Afternoon-PortScan",
         "Wednesday-workingHours", "Thursday-WorkingHours-Morning-WebAttacks",
         "Thursday-WorkingHours-Afternoon-Infilteration", "Friday-WorkingHours-Morning"]

def load(max_benign, features_list, seed=42):
    parts = []
    feat_set = set(features_list)
    for name in FILES:
        path = glob.glob(os.path.join(DIR, name + "*.csv"))[0]
        # Hanya baca kolom yang relevan untuk menghemat memori (hindari OOM)
        df = pd.read_csv(path, encoding="latin1", usecols=lambda c: c.strip() in (feat_set | {"Label"}))
        df.columns = df.columns.str.strip()
        df = df[df["Label"].isin(MAP)]               # buang DoS, web attack, bot, dll.
        df["label"] = df["Label"].map(MAP)
        # Jika file hanya berisi benign dan ukurannya besar, sample dulu untuk menghemat RAM
        if (df["label"] == "benign").all() and len(df) > 50000:
            df = df.sample(50000, random_state=seed)
        parts.append(df[features_list + ["label"]])
        print(name, len(df), df.label.value_counts().to_dict())
    df = pd.concat(parts, ignore_index=True)
    df[features_list] = clean(df[features_list])
    n0 = len(df); df = df.drop_duplicates(); print(f"Duplikat dibuang: {n0-len(df)}")
    ben = df[df.label == "benign"]
    if len(ben) > max_benign: ben = ben.sample(max_benign, random_state=seed)
    return pd.concat([ben, df[df.label != "benign"]], ignore_index=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--max-benign", type=int, default=200000)
    ap.add_argument("--profile", choices=["full", "robust"], default="full")
    a = ap.parse_args()
    selected_features = ROBUST_FEATURES if a.profile == "robust" else FEATURES
    model_path = "rf_model.joblib" if a.profile == "full" else "rf_model_robust.joblib"
    df = load(a.max_benign, selected_features)
    print(df.label.value_counts())
    X, y = df[selected_features], df.label
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    sub = Xtr.sample(min(80000, len(Xtr)), random_state=1)
    search = RandomizedSearchCV(
        RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
        {"n_estimators": [100, 200], "max_depth": [None, 15, 25], "min_samples_leaf": [1, 2, 4]},
        n_iter=6, cv=StratifiedKFold(3, shuffle=True, random_state=42), scoring="f1_macro",
        n_jobs=1, random_state=42)
    search.fit(sub, ytr.loc[sub.index])
    print("Best params:", search.best_params_, "CV F1-macro:", round(search.best_score_, 4))
    best = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1, **search.best_params_)
    best.fit(Xtr, ytr)
    pred = best.predict(Xte)
    print(pd.DataFrame(confusion_matrix(yte, pred, labels=best.classes_), index=best.classes_, columns=best.classes_))
    print(classification_report(yte, pred, digits=4))
    print(pd.Series(best.feature_importances_, index=selected_features).sort_values(ascending=False).head(15))
    joblib.dump({"model": best, "features": selected_features}, model_path); print("Saved", model_path)
