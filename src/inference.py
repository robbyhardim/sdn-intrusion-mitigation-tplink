import joblib
import pandas as pd
from config import MODEL_PATH, PROB_THRESHOLD, MIN_ATTACK_FLOWS, WHITELIST
from features import clean

_bundle = joblib.load(MODEL_PATH)
clf, FEATS = _bundle["model"], _bundle["features"]

def predict_flows(flows: pd.DataFrame) -> pd.DataFrame:
    """Prediksi per flow."""
    X = clean(flows[FEATS].copy())
    proba = clf.predict_proba(X)
    out = flows.copy()
    out["pred"] = clf.classes_[proba.argmax(1)]
    out["conf"] = proba.max(1)
    return out

def decide_per_source(flow_pred: pd.DataFrame) -> pd.DataFrame:
    """Agregasi ke level (src_ip) per window: IP dianggap penyerang bila jumlah flow serangan
    dengan conf >= threshold minimal MIN_ATTACK_FLOWS. Kelas = mayoritas kelas serangan."""
    rows = []
    for ip, g in flow_pred.groupby("src_ip"):
        atk = g[(g.pred != "benign") & (g.conf >= PROB_THRESHOLD)]
        if len(atk) >= MIN_ATTACK_FLOWS and ip not in WHITELIST:
            rows.append({"src_ip": ip, "pred": atk.pred.value_counts().idxmax(),
                         "conf": atk.conf.mean(), "n_attack_flows": len(atk), "n_flows": len(g)})
        else:
            rows.append({"src_ip": ip, "pred": "benign", "conf": g.conf.mean(),
                         "n_attack_flows": len(atk), "n_flows": len(g)})
    return pd.DataFrame(rows)
