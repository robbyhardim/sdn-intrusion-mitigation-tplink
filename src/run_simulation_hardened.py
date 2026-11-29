"""Fase 2: Simulation Harness Diperketat (Hard Negatives S0b/S0c + Variasi S2 + Multi-Seed 10x).
Membandingkan secara adil pada 10 seed:
1. Original Robust RF (rf_model_robust.joblib)
2. Regularized Robust RF (rf_model_robust_reg.joblib)
3. Regularized + Calibrated Robust RF (rf_model_robust_reg_cal.joblib)
4. Gabungan Heuristik Sederhana (unique_dst_ports >= 5 ATAU port_22_flows >= 5)
"""
import os, random, json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from features import packets_to_flows, clean

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)
MODELS_DIR = os.path.join(REPO_ROOT, "models")
LOG_DIR = os.path.join(REPO_ROOT, "logs", "anti_overfitting_logs")
FIG_DIR = os.path.join(BASE_DIR, "..", "Figures")
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

IP_TARGET   = "192.168.88.5"
IP_BENIGN   = "192.168.88.20"
IP_ATTACKER = "192.168.88.66"
WINDOW_SEC  = 2.0
PROB_THRESHOLD = 0.50
MIN_ATTACK_FLOWS = 5

SEEDS = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]

def gen_packet(ts, src, dst, proto, plen, sport, dport, flags):
    return {"ts": ts, "src": src, "dst": dst, "proto": proto, "plen": plen, "sport": sport, "dport": dport, "flags": flags}

def generate_windows_for_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    scenarios = [("portscan", 80)] * 30 + [("bruteforce", 22)] * 30
    random.shuffle(scenarios)
    current_sim_time = 1731000000.0
    windows = []

    for run_idx, (atk_type, _) in enumerate(scenarios, start=1):
        t0 = current_sim_time + random.uniform(1.0, 3.0)
        window_start, window_end = t0, t0 + WINDOW_SEC
        packets = []

        # S0a: Benign HTTP (port 80)
        n_http = random.randint(2, 4)
        for _ in range(n_http):
            b_sport = random.randint(35000, 50000)
            b_t = window_start + random.uniform(0.05, 1.7)
            req_len = random.randint(250, 480)
            resp_len = random.randint(800, 1460)
            packets.extend([
                gen_packet(b_t, IP_BENIGN, IP_TARGET, 6, 0, b_sport, 80, 0x02),
                gen_packet(b_t+0.005, IP_TARGET, IP_BENIGN, 6, 0, 80, b_sport, 0x12),
                gen_packet(b_t+0.008, IP_BENIGN, IP_TARGET, 6, 0, b_sport, 80, 0x10),
                gen_packet(b_t+0.02, IP_BENIGN, IP_TARGET, 6, req_len, b_sport, 80, 0x18),
                gen_packet(b_t+0.04, IP_TARGET, IP_BENIGN, 6, resp_len, 80, b_sport, 0x18),
                gen_packet(b_t+0.06, IP_BENIGN, IP_TARGET, 6, 0, b_sport, 80, 0x11),
                gen_packet(b_t+0.07, IP_TARGET, IP_BENIGN, 6, 0, 80, b_sport, 0x10),
            ])

        # S0b: Hard Negative — Benign SSH / SFTP sessions to port 22
        # 20% of normal windows have an active SFTP/SSH burst (5-6 sessions), 80% have 1-3 sessions
        n_benign_ssh = random.randint(5, 6) if random.random() < 0.20 else random.randint(1, 3)
        for s_idx in range(n_benign_ssh):
            b_sport = random.randint(50001, 56000)
            b_t = window_start + random.uniform(0.05, 1.5)
            # Handshake + legitimate larger encrypted file/shell transfer (500-1400 B)
            n_data_pkts = random.randint(5, 10)
            packets.append(gen_packet(b_t, IP_BENIGN, IP_TARGET, 6, 0, b_sport, 22, 0x02))
            packets.append(gen_packet(b_t+0.004, IP_TARGET, IP_BENIGN, 6, 0, 22, b_sport, 0x12))
            packets.append(gen_packet(b_t+0.007, IP_BENIGN, IP_TARGET, 6, 0, b_sport, 22, 0x10))
            cur_t = b_t + 0.015
            for _ in range(n_data_pkts):
                packets.append(gen_packet(cur_t, IP_BENIGN, IP_TARGET, 6, random.randint(500, 1400), b_sport, 22, 0x18))
                packets.append(gen_packet(cur_t+0.004, IP_TARGET, IP_BENIGN, 6, random.randint(600, 1460), 22, b_sport, 0x18))
                cur_t += 0.012
            packets.append(gen_packet(cur_t, IP_BENIGN, IP_TARGET, 6, 0, b_sport, 22, 0x11))

        # S0c: Hard Negative — Benign Multi-Port client (443, 53, 123, 8080, 8443)
        # 30% of normal windows access 4-5 additional ports (total >= 5 unique dst ports with port 80 & 22)
        benign_extra_ports = [443, 53, 123, 8080, 8443]
        n_extra = random.randint(4, 5) if random.random() < 0.30 else random.randint(1, 2)
        for dport in random.sample(benign_extra_ports, n_extra):
            b_sport = random.randint(56001, 61000)
            b_t = window_start + random.uniform(0.05, 1.7)
            proto = 17 if dport in (53, 123) else 6
            req_l = random.randint(60, 350)
            resp_l = random.randint(120, 1400)
            if proto == 6:
                packets.extend([
                    gen_packet(b_t, IP_BENIGN, IP_TARGET, 6, 0, b_sport, dport, 0x02),
                    gen_packet(b_t+0.004, IP_TARGET, IP_BENIGN, 6, 0, dport, b_sport, 0x12),
                    gen_packet(b_t+0.01, IP_BENIGN, IP_TARGET, 6, req_l, b_sport, dport, 0x18),
                    gen_packet(b_t+0.02, IP_TARGET, IP_BENIGN, 6, resp_l, dport, b_sport, 0x18),
                    gen_packet(b_t+0.03, IP_BENIGN, IP_TARGET, 6, 0, b_sport, dport, 0x11),
                ])
            else:
                packets.extend([
                    gen_packet(b_t, IP_BENIGN, IP_TARGET, 17, req_l, b_sport, dport, 0),
                    gen_packet(b_t+0.005, IP_TARGET, IP_BENIGN, 17, resp_l, dport, b_sport, 0),
                ])

        # Attack traffic from IP_ATTACKER
        if atk_type == "portscan":
            n_ports = random.randint(60, 140)
            atk_start = t0 + random.uniform(0.05, 0.25)
            for p in range(n_ports):
                scan_sport = random.randint(40000, 60000)
                scan_dport = random.randint(1, 1024)
                p_ts = atk_start + (p * random.uniform(0.004, 0.009))
                if p_ts >= window_end:
                    break
                packets.append(gen_packet(p_ts, IP_ATTACKER, IP_TARGET, 6, 0, scan_sport, scan_dport, 0x02))
                packets.append(gen_packet(p_ts+0.001, IP_TARGET, IP_ATTACKER, 6, 0, scan_dport, scan_sport, 0x14))
        else:
            # S2: SSH Brute Force with randomized packet lengths & packet counts (anti-circularity)
            n_attempts = random.randint(8, 12)
            atk_start = t0 + random.uniform(0.05, 0.2)
            base_fwd = [0, 0, 640, 104, 104, 104, 104, 104, 104, 64, 48, 48, 48, 28, 0]
            base_bwd = [0, 976, 128, 128, 128, 128, 128, 128, 96, 96, 64, 64, 48, 48, 48, 48, 39, 0]
            for a_idx in range(n_attempts):
                ssh_sport = 45000 + a_idx
                a_ts = atk_start + (a_idx * random.uniform(0.09, 0.13))
                if a_ts >= window_end - 0.15:
                    break
                fwd_lens = [0 if l == 0 else max(20, int(round(l * random.uniform(0.85, 1.15)))) for l in base_fwd]
                bwd_lens = [0 if l == 0 else max(20, int(round(l * random.uniform(0.85, 1.15)))) for l in base_bwd]
                # Slight variation in mid-session packet count (-1 to +2 packets)
                if random.random() < 0.5:
                    fwd_lens.insert(5, random.randint(48, 112))
                if random.random() < 0.5:
                    bwd_lens.insert(5, random.randint(48, 140))
                cur_t = a_ts
                for l in fwd_lens:
                    packets.append(gen_packet(cur_t, IP_ATTACKER, IP_TARGET, 6, l, ssh_sport, 22, 0x18 if l > 0 else 0x02))
                    cur_t += random.uniform(0.002, 0.005)
                cur_t = a_ts + random.uniform(0.001, 0.003)
                for l in bwd_lens:
                    packets.append(gen_packet(cur_t, IP_TARGET, IP_ATTACKER, 6, l, 22, ssh_sport, 0x18 if l > 0 else 0x12))
                    cur_t += random.uniform(0.002, 0.005)

        packets.sort(key=lambda x: x["ts"])
        flows = packets_to_flows(packets)
        windows.append((atk_type, flows))
        current_sim_time = t0 + 6.0

    return windows

def eval_rf_model(model_bundle, windows):
    model = model_bundle["model"]
    feats = model_bundle["features"]
    classes = list(model.classes_)
    y_true, y_pred = [], []
    s2_confs = []
    s1_confs = []

    for atk_type, fl in windows:
        X = clean(fl[feats])
        probs = model.predict_proba(X)
        pred_cls = [classes[i] for i in probs.argmax(axis=1)]
        confs = probs.max(axis=1)
        fl_eval = fl[["src_ip"]].copy()
        fl_eval["pred"] = pred_cls
        fl_eval["conf"] = confs

        for ip, truth in [(IP_BENIGN, "benign"), (IP_ATTACKER, atk_type)]:
            g = fl_eval[fl_eval.src_ip == ip]
            atk = g[(g.pred != "benign") & (g.conf >= PROB_THRESHOLD)]
            if len(atk) >= MIN_ATTACK_FLOWS:
                top_pred = atk.pred.value_counts().index[0]
                top_conf = float(atk[atk.pred == top_pred].conf.mean())
            else:
                top_pred = "benign"
                top_conf = float(g.conf.mean()) if len(g) > 0 else 1.0
            y_true.append(truth)
            y_pred.append(top_pred)
            if truth == "bruteforce" and top_pred == "bruteforce":
                s2_confs.append(top_conf)
            elif truth == "portscan" and top_pred == "portscan":
                s1_confs.append(top_conf)

    return compute_host_metrics(y_true, y_pred, s1_confs, s2_confs)

def eval_heuristics(windows):
    y_true, y_pred = [], []
    for atk_type, fl in windows:
        for ip, truth in [(IP_BENIGN, "benign"), (IP_ATTACKER, atk_type)]:
            g = fl[fl.src_ip == ip]
            n_uniq_dport = g["dst_port"].nunique()
            n_ssh_flows = int((g["dst_port"] == 22).sum())
            if n_uniq_dport >= 5:
                pred = "portscan"
            elif n_ssh_flows >= 5:
                pred = "bruteforce"
            else:
                pred = "benign"
            y_true.append(truth)
            y_pred.append(pred)
    return compute_host_metrics(y_true, y_pred, [], [])

def compute_host_metrics(y_true, y_pred, s1_confs, s2_confs):
    # Binary attack detection metrics + multiclass macro-F1
    yt_bin = [0 if y == "benign" else 1 for y in y_true]
    yp_bin = [0 if y == "benign" else 1 for y in y_pred]
    fp = sum(1 for t, p in zip(yt_bin, yp_bin) if t == 0 and p == 1)
    tn = sum(1 for t, p in zip(yt_bin, yp_bin) if t == 0 and p == 0)
    fpr = fp / (fp + tn) * 100.0
    s1_tp = sum(1 for t, p in zip(y_true, y_pred) if t == "portscan" and p != "benign")
    s2_tp = sum(1 for t, p in zip(y_true, y_pred) if t == "bruteforce" and p != "benign")
    prec = precision_score(yt_bin, yp_bin, zero_division=0) * 100.0
    rec = recall_score(yt_bin, yp_bin, zero_division=0) * 100.0
    f1_bin = f1_score(yt_bin, yp_bin, zero_division=0) * 100.0
    f1_mac = f1_score(y_true, y_pred, labels=["benign", "bruteforce", "portscan"], average="macro", zero_division=0) * 100.0
    return {
        "precision": prec,
        "recall_total": rec,
        "recall_s1": s1_tp / 30.0 * 100.0,
        "recall_s2": s2_tp / 30.0 * 100.0,
        "f1_attack": f1_bin,
        "f1_macro": f1_mac,
        "fpr": fpr,
        "fp_count": fp,
        "s2_conf_mean": float(np.mean(s2_confs)) if s2_confs else 0.0,
        "s2_conf_std": float(np.std(s2_confs)) if s2_confs else 0.0,
    }

def main():
    print("=" * 72)
    print("FASE 2: SIMULASI HARNESS HARDENED (HARD NEGATIVES S0b/S0c + 10 SEEDS)")
    print("=" * 72)
    models = {
        "Original_RF_Robust": joblib.load(os.path.join(MODELS_DIR, "rf_model_robust.joblib")),
        "Regularized_RF_Robust": joblib.load(os.path.join(MODELS_DIR, "rf_model_robust_reg.joblib")),
        "Reg_Calibrated_RF_Robust": joblib.load(os.path.join(MODELS_DIR, "rf_model_robust_reg_cal.joblib")),
    }
    rows = []
    for s in SEEDS:
        wins = generate_windows_for_seed(s)
        for mname, mbundle in models.items():
            res = eval_rf_model(mbundle, wins)
            res["method"] = mname
            res["seed"] = s
            rows.append(res)
        hres = eval_heuristics(wins)
        hres["method"] = "Combined_Simple_Heuristics"
        hres["seed"] = s
        rows.append(hres)
        print(f"Seed {s:3d} done.")

    df_res = pd.DataFrame(rows)
    csv_path = os.path.join(LOG_DIR, "fase2_multiseed_results.csv")
    df_res.to_csv(csv_path, index=False)

    summary = {}
    print("\nRINGKASAN 10 SEED (MEAN +/- STDDEV):")
    for mname in ["Original_RF_Robust", "Regularized_RF_Robust", "Reg_Calibrated_RF_Robust", "Combined_Simple_Heuristics"]:
        sub = df_res[df_res.method == mname]
        s_dict = {}
        for col in ["precision", "recall_s1", "recall_s2", "recall_total", "f1_attack", "f1_macro", "fpr", "s2_conf_mean", "s2_conf_std"]:
            s_dict[col] = {"mean": round(float(sub[col].mean()), 2), "std": round(float(sub[col].std(ddof=1)), 2)}
        summary[mname] = s_dict
        print(
            f"  {mname:27s} | Prec={s_dict['precision']['mean']:5.2f}±{s_dict['precision']['std']:4.2f}% "
            f"| RecS1={s_dict['recall_s1']['mean']:5.1f}±{s_dict['recall_s1']['std']:4.1f}% "
            f"| RecS2={s_dict['recall_s2']['mean']:5.1f}±{s_dict['recall_s2']['std']:4.1f}% "
            f"| F1-Mac={s_dict['f1_macro']['mean']:5.2f}±{s_dict['f1_macro']['std']:4.2f}% "
            f"| FPR={s_dict['fpr']['mean']:5.2f}±{s_dict['fpr']['std']:4.2f}% "
            f"| S2Conf={s_dict['s2_conf_mean']['mean']:.3f}±{s_dict['s2_conf_std']['mean']:.3f}"
        )

    with open(os.path.join(LOG_DIR, "fase2_multiseed_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved Fase 2 logs to {LOG_DIR}")

if __name__ == "__main__":
    main()
