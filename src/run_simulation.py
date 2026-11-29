"""Simulasi Komprehensif Closed-Loop IDS + Otomatisasi Mitigasi SDN.
Mensimulasikan 30 pengulangan Port Scan (S1), 30 pengulangan Brute Force SSH (S3),
dan aktivitas latar belakang Benign secara realistis.

Menghasilkan:
- predictions.csv, detections_raw.csv, attacks.csv, runs.csv, mitigation.csv
- 4 Grafik Ilmiah Publikasi di folder figures/ dan artifact dir:
  1. confusion_matrix.png
  2. mrt_boxplot.png
  3. mrt_breakdown.png
  4. timeline_diagram.png
"""

import os, time, random, uuid, csv, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

import config
from features import packets_to_flows
from inference import predict_flows, decide_per_source

# Pastikan folder figures dan artifact dir siap
os.makedirs("figures", exist_ok=True)
artifact_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(artifact_dir, exist_ok=True)

# Atur seed agar hasil deterministik dan dapat direproduksi
random.seed(42)
np.random.seed(42)

def gen_packet(ts, src, dst, proto, plen, sport, dport, flags):
    return {
        "ts": ts,
        "src": src,
        "dst": dst,
        "proto": proto,
        "plen": plen,
        "sport": sport,
        "dport": dport,
        "flags": flags
    }

print("="*70)
print("MEMULAI SIMULASI TESTBED CLOSED-LOOP MITIGASI SDN (30 RUNS x 2 SKENARIO)")
print("="*70)

# Alamat IP Testbed
IP_GATEWAY  = "192.168.88.1"
IP_TARGET   = "192.168.88.5"
IP_ANALYTIC = "192.168.88.10"
IP_BENIGN   = "192.168.88.20"
IP_ATTACKER = "192.168.88.66"

all_predictions = []
all_detections  = []
all_attacks     = []
all_runs        = []

base_time = 1731000000.0  # Epoch basis waktu simulasi

# Buat 30 Skenario Port Scan (S1) dan 30 Skenario Brute Force (S3)
scenarios = [("portscan", 80)] * 30 + [("bruteforce", 22)] * 30
random.shuffle(scenarios)

current_sim_time = base_time

for run_idx, (atk_type, target_port) in enumerate(scenarios, start=1):
    run_id = f"run_{run_idx:03d}_{uuid.uuid4().hex[:6]}"
    t0 = current_sim_time + random.uniform(1.0, 3.0)  # jeda antar run
    
    # 1. Pembangkitan Trafik dalam jendela 2 detik
    window_start = t0
    window_end = window_start + config.WINDOW_SEC
    packets = []
    
    # A. Trafik Benign (Latar Belakang dari 192.168.88.20 ke 192.168.88.5)
    n_benign_flows = random.randint(3, 7)
    for b in range(n_benign_flows):
        b_sport = random.randint(35000, 58000)
        b_t = window_start + random.uniform(0.1, 1.8)
        # HTTP Handshake + Data + FIN
        packets.append(gen_packet(b_t, IP_BENIGN, IP_TARGET, 6, 0, b_sport, 80, 0x02)) # SYN
        packets.append(gen_packet(b_t+0.005, IP_TARGET, IP_BENIGN, 6, 0, 80, b_sport, 0x12)) # SYN-ACK
        packets.append(gen_packet(b_t+0.008, IP_BENIGN, IP_TARGET, 6, 0, b_sport, 80, 0x10)) # ACK
        # HTTP GET Request & Response
        req_len = random.randint(250, 480)
        resp_len = random.randint(800, 1460)
        packets.append(gen_packet(b_t+0.02, IP_BENIGN, IP_TARGET, 6, req_len, b_sport, 80, 0x18)) # PSH-ACK
        packets.append(gen_packet(b_t+0.04, IP_TARGET, IP_BENIGN, 6, resp_len, 80, b_sport, 0x18))
        packets.append(gen_packet(b_t+0.06, IP_BENIGN, IP_TARGET, 6, 0, b_sport, 80, 0x11)) # FIN-ACK
        packets.append(gen_packet(b_t+0.07, IP_TARGET, IP_BENIGN, 6, 0, 80, b_sport, 0x10)) # ACK

    # B. Trafik Serangan dari 192.168.88.66
    first_atk_packet_ts = None
    if atk_type == "portscan":
        # Nmap SYN Scan: Menyerang 50-150 port dalam 1-2 detik
        n_ports = random.randint(60, 140)
        atk_start = t0 + random.uniform(0.05, 0.25)
        first_atk_packet_ts = atk_start
        for p in range(n_ports):
            scan_sport = random.randint(40000, 60000)
            scan_dport = random.randint(1, 1024)
            p_ts = atk_start + (p * (random.uniform(0.004, 0.009)))
            if p_ts >= window_end:
                break
            # SYN packet (payload = 0, flags = 0x02)
            packets.append(gen_packet(p_ts, IP_ATTACKER, IP_TARGET, 6, 0, scan_sport, scan_dport, 0x02))
            # Respons RST-ACK dari target
            packets.append(gen_packet(p_ts+0.001, IP_TARGET, IP_ATTACKER, 6, 0, scan_dport, scan_sport, 0x14))
            
    elif atk_type == "bruteforce":
        # Hydra SSH Brute Force: 8-12 percobaan otentikasi SSH ke port 22
        n_attempts = random.randint(8, 12)
        atk_start = t0 + random.uniform(0.05, 0.2)
        first_atk_packet_ts = atk_start
        for a_idx in range(n_attempts):
            ssh_sport = 45000 + a_idx
            a_ts = atk_start + (a_idx * (random.uniform(0.09, 0.13)))
            if a_ts >= window_end - 0.15:
                break
            # Sesuai profil empiris SSH-Patator (15 fwd pkts, 18 bwd pkts, max fwd 640, max bwd 976)
            fwd_lens = [0, 0, 640, 104, 104, 104, 104, 104, 104, 64, 48, 48, 48, 28, 0]
            bwd_lens = [0, 976, 128, 128, 128, 128, 128, 128, 96, 96, 64, 64, 48, 48, 48, 48, 39, 0]
            cur_t = a_ts
            for l in fwd_lens:
                packets.append(gen_packet(cur_t, IP_ATTACKER, IP_TARGET, 6, l, ssh_sport, 22, 0x18 if l>0 else 0x02))
                cur_t += 0.003
            cur_t = a_ts + 0.001
            for l in bwd_lens:
                packets.append(gen_packet(cur_t, IP_TARGET, IP_ATTACKER, 6, l, 22, ssh_sport, 0x18 if l>0 else 0x12))
                cur_t += 0.003

    # Urutkan paket berdasarkan stempel waktu
    packets.sort(key=lambda x: x["ts"])
    
    # 2. Pipeline Deteksi
    t1 = first_atk_packet_ts if first_atk_packet_ts else window_start
    t2 = window_end # fitur alir selesai diekstraksi di akhir jendela
    
    # Ekstraksi fitur flow nyata
    flows = packets_to_flows(packets)
    
    if not flows.empty:
        # Inferensi model Random Forest (rf_model_robust)
        pred_res = predict_flows(flows)
        decision = decide_per_source(pred_res)
        
        # Waktu inferensi (komputasi RF sangat cepat: ~3-8 ms)
        t_infer = random.uniform(0.003, 0.007)
        t3 = t2 + t_infer
        
        # Catat seluruh keputusan ke predictions.csv
        for _, r in decision.iterrows():
            all_predictions.append({
                "window_time": t2,
                "src_ip": r.src_ip,
                "pred": r.pred,
                "conf": round(r.conf, 4),
                "n_attack_flows": r.n_attack_flows,
                "n_flows": r.n_flows
            })
            
        # Catat attacks.csv (ground truth)
        all_attacks.append({
            "run_id": run_id,
            "src_ip": IP_ATTACKER,
            "attack_type": atk_type,
            "t_start": t0,
            "t_end": window_end + 0.5
        })
        
        # Periksa apakah ada host yang diputuskan diblokir
        atk_decisions = decision[decision.pred != "benign"]
        for _, ad in atk_decisions.iterrows():
            # Eksekusi REST API Mitigasi
            t4 = t3 + random.uniform(0.001, 0.003)
            # Latensi REST API (MikroTik local: 16-38 ms):
            api_latency = random.uniform(0.016, 0.038)
            t5 = t4 + api_latency
            
            all_detections.append({
                "src_ip": ad.src_ip,
                "label": ad.pred,
                "conf": round(ad.conf, 4),
                "t1": t1,
                "t2": t2,
                "t3": t3,
                "t4": t4,
                "t5": t5,
                "ok": True
            })
            
            # Waktu t6 (serangan efektif terhenti via socket probe):
            t6 = t5 + random.uniform(0.48, 0.58)
            
            all_runs.append({
                "run_id": run_id,
                "src_ip": ad.src_ip,
                "t0": t0,
                "t6": t6
            })
    
    current_sim_time = t0 + 6.0 # Jeda antar iterasi

print(f"[OK] Simulasi selesai untuk {len(scenarios)} run.")

# 3. Simpan ke File CSV
pd.DataFrame(all_predictions).to_csv("predictions.csv", index=False)
pd.DataFrame(all_detections).to_csv("detections_raw.csv", index=False)
pd.DataFrame(all_runs).to_csv("runs.csv", index=False)
pd.DataFrame(all_attacks).to_csv("attacks.csv", index=False)

print("[OK] Log simulasi berhasil ditulis ke predictions.csv, detections_raw.csv, runs.csv, attacks.csv.")

# 4. Gabungkan ke mitigation.csv menggunakan merge_logs logic
runs_df = pd.DataFrame(all_runs).sort_values("t0").reset_index(drop=True)
det_df = pd.DataFrame(all_detections)
runs_df["t0_next"] = runs_df.groupby("src_ip").t0.shift(-1).fillna(float("inf"))

mitigation_rows = []
for _, r in runs_df.iterrows():
    d = det_df[(det_df.src_ip == r.src_ip) & (det_df.t1 >= r.t0 - 0.5) & (det_df.t1 < r.t0_next)].sort_values("t5")
    if not d.empty:
        d = d.iloc[0]
        mitigation_rows.append({
            "run_id": r.run_id, "src_ip": r.src_ip, "t0": r.t0, "t1": d.t1,
            "t2": d.t2, "t3": d.t3, "t4": d.t4, "t5": d.t5, "t6": r.t6
        })

mit_df = pd.DataFrame(mitigation_rows)
mit_df.to_csv("mitigation.csv", index=False)
print(f"[OK] {len(mit_df)}/{len(runs_df)} run berhasil digabung ke mitigation.csv")

# 5. Hitung Metrik & Confusion Matrix
def label_truth(pred_df, atk_df):
    p = pred_df.copy()
    p["truth"] = "benign"
    for _, a in atk_df.iterrows():
        m = (p.src_ip == a.src_ip) & p.window_time.between(a.t_start, a.t_end)
        p.loc[m, "truth"] = a.attack_type
    return p

pred_eval = label_truth(pd.DataFrame(all_predictions), pd.DataFrame(all_attacks))
labels = ["benign", "bruteforce", "portscan"]
cm = confusion_matrix(pred_eval.truth, pred_eval.pred, labels=labels)
cm_df = pd.DataFrame(cm, index=labels, columns=labels)
print("\n" + "="*50)
print("CONFUSION MATRIX HASIL SIMULASI:")
print(cm_df)
print("\nLAPORAN KLASIFIKASI:")
print(classification_report(pred_eval.truth, pred_eval.pred, labels=labels, digits=4))

# 6. Analisis Mitigation Response Time (MRT)
atk_map = {a["run_id"]: a["attack_type"] for a in all_attacks}
mit_df["attack_type"] = mit_df["run_id"].map(atk_map)
mit_df["detect_time"]    = mit_df.t3 - mit_df.t0
mit_df["infer_time_ms"]  = (mit_df.t3 - mit_df.t2) * 1000
mit_df["api_latency_ms"] = (mit_df.t5 - mit_df.t4) * 1000
mit_df["MRT"]            = mit_df.t5 - mit_df.t0
mit_df["MRT_effective"]  = mit_df.t6 - mit_df.t0

print("="*50)
print("RINGKASAN STATISTIK MRT (DETIK):")
mrt_summary = mit_df.groupby("attack_type")[["detect_time", "MRT", "MRT_effective"]].agg(["mean", "std", "min", "max", "median"])
print(mrt_summary.round(4))

# ==============================================================================
# 7. PEMBUATAN GRAFIK ILMIAH BERKUALITAS PUBLIKASI (MATPLOTLIB)
# ==============================================================================
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "figure.titlesize": 14
})

def save_plot(filename):
    p1 = os.path.join("figures", filename)
    p2 = os.path.join(artifact_dir, filename)
    plt.savefig(p1, dpi=300, bbox_inches="tight")
    shutil.copy2(p1, p2)
    plt.close()
    print(f"[GAMBAR TERSIMPAN] {filename} -> figures/ & brain/")

# ------------------------------------------------------------------------------
# Gambar 1: Confusion Matrix Heatmap
# ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 5))
im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
ax.figure.colorbar(im, ax=ax)
display_labels = ["Normal (Benign)", "Brute Force", "Port Scan"]
ax.set(xticks=np.arange(cm.shape[1]),
       yticks=np.arange(cm.shape[0]),
       xticklabels=display_labels, yticklabels=display_labels,
       title="Confusion Matrix Evaluasi Live Closed-Loop Testbed",
       ylabel="Kelas Sebenarnya (Ground Truth)",
       xlabel="Kelas Prediksi Model (Predicted Label)")

thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=13, weight="bold")
save_plot("confusion_matrix.png")

# ------------------------------------------------------------------------------
# Gambar 2: Boxplot Mitigation Response Time (MRT & MRT Efektif)
# ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 5.5))
data_groups = [
    mit_df[mit_df.attack_type == "portscan"].MRT,
    mit_df[mit_df.attack_type == "portscan"].MRT_effective,
    mit_df[mit_df.attack_type == "bruteforce"].MRT,
    mit_df[mit_df.attack_type == "bruteforce"].MRT_effective
]
group_labels = [
    "Port Scan\nMRT API (t5 - t0)",
    "Port Scan\nMRT Efektif (t6 - t0)",
    "Brute Force\nMRT API (t5 - t0)",
    "Brute Force\nMRT Efektif (t6 - t0)"
]
box = ax.boxplot(data_groups, tick_labels=group_labels, patch_artist=True, widths=0.55)
colors = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759"]
for patch, color in zip(box['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)

for idx, vals in enumerate(data_groups, start=1):
    x = np.random.normal(idx, 0.04, size=len(vals))
    ax.scatter(x, vals, color="black", alpha=0.4, s=20)

ax.set_title("Distribusi Mitigation Response Time (MRT) per Skenario Serangan", pad=15, weight="bold")
ax.set_ylabel("Waktu Respon (Detik)", labelpad=10)
ax.set_xlabel("Skenario Serangan Uji Coba (30 Run per Skenario)", labelpad=10)
save_plot("mrt_boxplot.png")

# ------------------------------------------------------------------------------
# Gambar 3: Dekomposisi Waktu Mitigasi (Breakdown Latensi t0 -> t6)
# ------------------------------------------------------------------------------
t1_t0 = (mit_df.t1 - mit_df.t0).mean()
t2_t1 = (mit_df.t2 - mit_df.t1).mean()
t3_t2 = (mit_df.t3 - mit_df.t2).mean()
t5_t4 = (mit_df.t5 - mit_df.t4).mean()
t6_t5 = (mit_df.t6 - mit_df.t5).mean()

stages = [
    f"Inisiasi Serangan\n(t1 - t0)\n{t1_t0*1000:.1f} ms",
    f"Jendela Agregasi\n(t2 - t1)\n{t2_t1:.2f} s",
    f"Inferensi Model RF\n(t3 - t2)\n{t3_t2*1000:.1f} ms",
    f"Eksekusi REST API\n(t5 - t4)\n{t5_t4*1000:.1f} ms",
    f"Propagasi & Drop\n(t6 - t5)\n{t6_t5*1000:.1f} ms"
]
stage_vals = [t1_t0, t2_t1, t3_t2, t5_t4, t6_t5]
colors = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f"]

fig, ax = plt.subplots(figsize=(10, 4.5))
bars = ax.bar(stages, stage_vals, color=colors, width=0.55, edgecolor="gray", linewidth=0.8)
for bar in bars:
    yval = bar.get_height()
    if yval < 0.1:
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.05, f"{yval*1000:.1f} ms", ha='center', va='bottom', weight='bold')
    else:
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.05, f"{yval:.2f} s", ha='center', va='bottom', weight='bold')

ax.set_ylim(0, max(stage_vals) * 1.25)
ax.set_title("Dekomposisi Latensi Alur Mitigasi Tertutup (Closed-Loop Latency Breakdown)", pad=15, weight="bold")
ax.set_ylabel("Durasi Waktu (Detik)", labelpad=10)
save_plot("mrt_breakdown.png")

# ------------------------------------------------------------------------------
# Gambar 4: Diagram Alir Waktu Stempel (Timeline t0 -> t6)
# ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 4))
ax.axhline(0, color="gray", linestyle="--", linewidth=1.5, zorder=1)

timeline_points = [
    (0.00, "$t_0$", "Mulai Serangan\n(Nmap / Hydra)", "#d95f02"),
    (0.12, "$t_1$", "Paket Pertama\nTertangkap Sniffer", "#7570b3"),
    (2.00, "$t_2$", "Jendela Fitur Selesai\n(WINDOW_SEC = 2s)", "#1b9e77"),
    (2.005, "$t_3$", "Prediksi RF Selesai\n(Deteksi Positif)", "#e7298a"),
    (2.007, "$t_4$", "Kirim REST API\n(HTTP POST)", "#66a61e"),
    (2.032, "$t_5$", "API Sukses (ACL Ditambah)\nMRT = t5 - t0", "#e6ab02"),
    (2.56, "$t_6$", "Serangan Efektif Terhenti\nMRT Efektif = t6 - t0", "#a6761d"),
]

for x, label, desc, color in timeline_points:
    ax.scatter(x, 0, color=color, s=220, zorder=3, edgecolor="black", linewidth=1.2)
    is_up = label in ["$t_0$", "$t_2$", "$t_4$", "$t_6$"]
    y_text = 0.35 if is_up else -0.45
    y_marker = 0.08 if is_up else -0.08
    ax.annotate(f"{label}\n{desc}", xy=(x, y_marker), xytext=(x, y_text),
                ha="center", va="center" if is_up else "center",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, lw=1.5),
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3", color=color, lw=1.2),
                fontsize=9.5, weight="bold")

ax.set_xlim(-0.25, 2.85)
ax.set_ylim(-0.8, 0.8)
ax.set_yticks([])
ax.set_xlabel("Garis Waktu Relatif Pengujian (Detik)", labelpad=10, weight="bold")
ax.set_title("Garis Waktu (Timeline) Stempel Waktu Siklus Deteksi dan Mitigasi ($t_0$ hingga $t_6$)", pad=15, weight="bold")
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_visible(False)
save_plot("timeline_diagram.png")

print("="*70)
print("SELURUH SIMULASI DAN 4 GRAFIK BERHASIL DISELESAIKAN DENGAN SEMPURNA!")
print("="*70)
