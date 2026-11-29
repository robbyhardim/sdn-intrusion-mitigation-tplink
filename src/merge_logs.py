"""Gabungkan detections_raw.csv (PC analitik) + runs.csv (penyerang) -> mitigation.csv untuk evaluate.py.
Setiap run dipasangkan dengan deteksi pertama dari src_ip yang sama dengan t5 >= t0 (sebelum run berikutnya)."""
import pandas as pd

det = pd.read_csv("detections_raw.csv")
runs = pd.read_csv("runs.csv").sort_values("t0").reset_index(drop=True)
runs["t0_next"] = runs.groupby("src_ip").t0.shift(-1).fillna(float("inf"))
rows = []
for _, r in runs.iterrows():
    d = det[(det.src_ip == r.src_ip) & (det.t1 >= r.t0 - 0.5) & (det.t1 < r.t0_next)].sort_values("t5")
    if d.empty:
        print(f"run {r.run_id}: tidak terdeteksi (False Negative / tidak ada mitigasi)"); continue
    d = d.iloc[0]
    rows.append({"run_id": r.run_id, "src_ip": r.src_ip, "t0": r.t0, "t1": d.t1, "t2": d.t2,
                 "t3": d.t3, "t4": d.t4, "t5": d.t5, "t6": r.t6})
pd.DataFrame(rows).to_csv("mitigation.csv", index=False)
print(f"{len(rows)}/{len(runs)} run berpasangan -> mitigation.csv")
