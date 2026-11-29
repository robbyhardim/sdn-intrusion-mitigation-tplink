"""Evaluasi live test: confusion matrix + statistik Mitigation Response Time.

Input:
  predictions.csv : window_time(epoch), src_ip, pred            (semua prediksi, termasuk benign)
  attacks.csv     : src_ip, attack_type, t_start, t_end         (ground truth dari skrip penyerang)
  mitigation.csv  : run_id, src_ip, t0, t1, t2, t3, t4, t5, t6  (t6 boleh kosong)
"""
import pandas as pd, numpy as np
from sklearn.metrics import confusion_matrix, classification_report

def label_truth(pred, atk):
    pred = pred.copy(); pred["truth"] = "benign"
    for _, a in atk.iterrows():
        m = (pred.src_ip == a.src_ip) & pred.window_time.between(a.t_start, a.t_end)
        pred.loc[m, "truth"] = a.attack_type
    return pred

def evaluate_cls(pred_csv="predictions.csv", atk_csv="attacks.csv"):
    df = label_truth(pd.read_csv(pred_csv), pd.read_csv(atk_csv))
    labels = sorted(set(df.truth) | set(df.pred))
    cm = confusion_matrix(df.truth, df.pred, labels=labels)
    print("Labels:", labels); print(pd.DataFrame(cm, index=labels, columns=labels))
    print(classification_report(df.truth, df.pred, labels=labels, digits=4))
    b = df.truth == "benign"
    fpr = ((df.pred != "benign") & b).sum() / max(b.sum(), 1)
    print(f"FPR (benign flagged as attack): {fpr:.4f}")

def evaluate_mrt(csv="mitigation.csv"):
    d = pd.read_csv(csv)
    d["detect"]    = d.t3 - d.t0      # waktu deteksi
    d["inference"] = d.t3 - d.t2
    d["api"]       = d.t5 - d.t4      # latensi API
    d["MRT"]       = d.t5 - d.t0      # serangan -> IP sukses diblok
    if "t6" in d: d["MRT_effective"] = d.t6 - d.t0
    cols = [c for c in ["detect","inference","api","MRT","MRT_effective"] if c in d]
    s = d[cols].agg(["count","mean","median","std","min","max"]).T
    s["p95"] = [np.nanpercentile(d[c], 95) for c in cols]
    print(s.round(3))

if __name__ == "__main__":
    evaluate_cls(); evaluate_mrt()
