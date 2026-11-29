"""Stage 1 PoC Revision Experiments (Steps 1-4):
1. Table XIII (RQ4) sensitivity grid (W, K) using Regularized_RF_Robust on 10-seed hardened harness.
2. Feature extraction (t_ext) micro-benchmark + right-skewed log-normal MRT sensitivity.
3. Calibrated RF threshold optimization (theta*) on CIC-IDS2017 + overlapping 10-seed harness vs heuristics (>=5, >=7, >=8).
4. StratifiedGroupKFold block-level voting (K >= 5) + InSDN per-class flow F1 + (K_brute=5, K_scan=30) on 10-seed harness.
"""
import os
import sys
import json
import time
import random
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report
from sklearn.model_selection import StratifiedGroupKFold

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from features import ROBUST_FEATURES, packets_to_flows, clean
import run_simulation_hardened as rsh
import train_anti_overfitting as tao
import evaluate_insdn_zeroshot as eiz

MODELS_DIR = os.path.join(BASE_DIR, "..", "models") if os.path.isdir(os.path.join(BASE_DIR, "..", "models")) else os.path.join(BASE_DIR, "..", "Models")
LOG_DIR = os.path.join(BASE_DIR, "..", "logs", "anti_overfitting_logs") if os.path.isdir(os.path.join(BASE_DIR, "..", "logs")) else os.path.join(BASE_DIR, "..", "Data_dan_Log", "anti_overfitting_logs")
os.makedirs(LOG_DIR, exist_ok=True)


def generate_packets_for_seed(seed, overlapping=False):
    """Generate raw packet lists per scenario window (mirrors run_simulation_hardened.py)."""
    random.seed(seed)
    np.random.seed(seed)
    scenarios = [("portscan", 80)] * 30 + [("bruteforce", 22)] * 30
    random.shuffle(scenarios)
    current_sim_time = 1731000000.0
    raw_windows = []

    for _, (atk_type, _) in enumerate(scenarios, start=1):
        t0 = current_sim_time + random.uniform(1.0, 3.0)
        window_start, window_end = t0, t0 + rsh.WINDOW_SEC
        packets = []

        # S0a: Benign HTTP (port 80)
        n_http = random.randint(2, 4)
        for _ in range(n_http):
            b_sport = random.randint(35000, 50000)
            b_t = window_start + random.uniform(0.05, 1.7)
            req_len = random.randint(250, 480)
            resp_len = random.randint(800, 1460)
            packets.extend([
                rsh.gen_packet(b_t, rsh.IP_BENIGN, rsh.IP_TARGET, 6, 0, b_sport, 80, 0x02),
                rsh.gen_packet(b_t + 0.005, rsh.IP_TARGET, rsh.IP_BENIGN, 6, 0, 80, b_sport, 0x12),
                rsh.gen_packet(b_t + 0.008, rsh.IP_BENIGN, rsh.IP_TARGET, 6, 0, b_sport, 80, 0x10),
                rsh.gen_packet(b_t + 0.02, rsh.IP_BENIGN, rsh.IP_TARGET, 6, req_len, b_sport, 80, 0x18),
                rsh.gen_packet(b_t + 0.04, rsh.IP_TARGET, rsh.IP_BENIGN, 6, resp_len, 80, b_sport, 0x18),
                rsh.gen_packet(b_t + 0.06, rsh.IP_BENIGN, rsh.IP_TARGET, 6, 0, b_sport, 80, 0x11),
                rsh.gen_packet(b_t + 0.07, rsh.IP_TARGET, rsh.IP_BENIGN, 6, 0, 80, b_sport, 0x10),
            ])

        # S0b: Benign SSH / SFTP
        if overlapping:
            n_benign_ssh = random.randint(6, 9) if random.random() < 0.25 else random.randint(1, 4)
        else:
            n_benign_ssh = random.randint(5, 6) if random.random() < 0.20 else random.randint(1, 3)

        for _ in range(n_benign_ssh):
            b_sport = random.randint(50001, 56000)
            b_t = window_start + random.uniform(0.05, 1.5)
            n_data_pkts = random.randint(5, 10)
            packets.append(rsh.gen_packet(b_t, rsh.IP_BENIGN, rsh.IP_TARGET, 6, 0, b_sport, 22, 0x02))
            packets.append(rsh.gen_packet(b_t + 0.004, rsh.IP_TARGET, rsh.IP_BENIGN, 6, 0, 22, b_sport, 0x12))
            packets.append(rsh.gen_packet(b_t + 0.007, rsh.IP_BENIGN, rsh.IP_TARGET, 6, 0, b_sport, 22, 0x10))
            cur_t = b_t + 0.015
            for _ in range(n_data_pkts):
                packets.append(rsh.gen_packet(cur_t, rsh.IP_BENIGN, rsh.IP_TARGET, 6, random.randint(500, 1400), b_sport, 22, 0x18))
                packets.append(rsh.gen_packet(cur_t + 0.004, rsh.IP_TARGET, rsh.IP_BENIGN, 6, random.randint(600, 1460), 22, b_sport, 0x18))
                cur_t += 0.012
            packets.append(rsh.gen_packet(cur_t, rsh.IP_BENIGN, rsh.IP_TARGET, 6, 0, b_sport, 22, 0x11))

        # S0c: Benign Multi-Port
        if overlapping:
            benign_extra_ports = [443, 53, 123, 8080, 8443, 3306, 5432, 6379]
            n_extra = random.randint(5, 7) if random.random() < 0.30 else random.randint(1, 3)
        else:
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
                    rsh.gen_packet(b_t, rsh.IP_BENIGN, rsh.IP_TARGET, 6, 0, b_sport, dport, 0x02),
                    rsh.gen_packet(b_t + 0.004, rsh.IP_TARGET, rsh.IP_BENIGN, 6, 0, dport, b_sport, 0x12),
                    rsh.gen_packet(b_t + 0.01, rsh.IP_BENIGN, rsh.IP_TARGET, 6, req_l, b_sport, dport, 0x18),
                    rsh.gen_packet(b_t + 0.02, rsh.IP_TARGET, rsh.IP_BENIGN, 6, resp_l, dport, b_sport, 0x18),
                    rsh.gen_packet(b_t + 0.03, rsh.IP_BENIGN, rsh.IP_TARGET, 6, 0, b_sport, dport, 0x11),
                ])
            else:
                packets.extend([
                    rsh.gen_packet(b_t, rsh.IP_BENIGN, rsh.IP_TARGET, 17, req_l, b_sport, dport, 0),
                    rsh.gen_packet(b_t + 0.005, rsh.IP_TARGET, rsh.IP_BENIGN, 17, resp_l, dport, b_sport, 0),
                ])

        # Attack traffic
        if atk_type == "portscan":
            n_ports = random.randint(60, 140)
            atk_start = t0 + random.uniform(0.05, 0.25)
            for p in range(n_ports):
                scan_sport = random.randint(40000, 60000)
                scan_dport = random.randint(1, 1024)
                p_ts = atk_start + (p * random.uniform(0.004, 0.009))
                if p_ts >= window_end:
                    break
                packets.append(rsh.gen_packet(p_ts, rsh.IP_ATTACKER, rsh.IP_TARGET, 6, 0, scan_sport, scan_dport, 0x02))
                packets.append(rsh.gen_packet(p_ts + 0.001, rsh.IP_TARGET, rsh.IP_ATTACKER, 6, 0, scan_dport, scan_sport, 0x14))
        else:
            n_attempts = random.randint(6, 12) if overlapping else random.randint(8, 12)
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
                if random.random() < 0.5:
                    fwd_lens.insert(5, random.randint(48, 112))
                if random.random() < 0.5:
                    bwd_lens.insert(5, random.randint(48, 140))
                cur_t = a_ts
                for l in fwd_lens:
                    packets.append(rsh.gen_packet(cur_t, rsh.IP_ATTACKER, rsh.IP_TARGET, 6, l, ssh_sport, 22, 0x18 if l > 0 else 0x02))
                    cur_t += random.uniform(0.002, 0.005)
                cur_t = a_ts + random.uniform(0.001, 0.003)
                for l in bwd_lens:
                    packets.append(rsh.gen_packet(cur_t, rsh.IP_TARGET, rsh.IP_ATTACKER, 6, l, 22, ssh_sport, 0x18 if l > 0 else 0x12))
                    cur_t += random.uniform(0.002, 0.005)

        packets.sort(key=lambda x: x["ts"])
        raw_windows.append((atk_type, t0, packets))
        current_sim_time = t0 + 6.0

    return raw_windows


def eval_rf_custom(mbundle, windows, k_scan=5, k_brute=5, theta=0.50):
    model = mbundle["model"]
    feats = mbundle["features"]
    classes = list(model.classes_)
    y_true, y_pred = [], []

    for atk_type, fl in windows:
        if fl.empty:
            continue
        X = clean(fl[feats])
        probs = model.predict_proba(X)
        pred_cls = [classes[i] for i in probs.argmax(axis=1)]
        confs = probs.max(axis=1)
        fl_eval = fl[["src_ip"]].copy()
        fl_eval["pred"] = pred_cls
        fl_eval["conf"] = confs

        for ip, truth in [(rsh.IP_BENIGN, "benign"), (rsh.IP_ATTACKER, atk_type)]:
            g = fl_eval[fl_eval.src_ip == ip]
            n_brute = int(((g.pred == "bruteforce") & (g.conf >= theta)).sum())
            n_scan = int(((g.pred == "portscan") & (g.conf >= theta)).sum())
            if n_brute >= k_brute and n_scan >= k_scan:
                top_pred = "bruteforce" if n_brute >= n_scan else "portscan"
            elif n_brute >= k_brute:
                top_pred = "bruteforce"
            elif n_scan >= k_scan:
                top_pred = "portscan"
            else:
                top_pred = "benign"
            y_true.append(truth)
            y_pred.append(top_pred)

    return rsh.compute_host_metrics(y_true, y_pred, [], [])


def eval_heuristics_thresh(windows, thresh=5):
    y_true, y_pred = [], []
    for atk_type, fl in windows:
        for ip, truth in [(rsh.IP_BENIGN, "benign"), (rsh.IP_ATTACKER, atk_type)]:
            g = fl[fl.src_ip == ip]
            n_uniq_dport = g["dst_port"].nunique()
            n_ssh_flows = int((g["dst_port"] == 22).sum())
            if n_uniq_dport >= thresh:
                pred = "portscan"
            elif n_ssh_flows >= thresh:
                pred = "bruteforce"
            else:
                pred = "benign"
            y_true.append(truth)
            y_pred.append(pred)
    return rsh.compute_host_metrics(y_true, y_pred, [], [])


def step1_wk_grid(reg_bundle):
    print("\n--- STEP 1: (W, K) Grid Sensitivity on Regularized_RF_Robust (10 seeds) ---", flush=True)
    results = []
    # Precompute 1s and 2s windows once across 10 seeds (5s contains identical packets in this generator)
    wins_by_w = {1.0: [], 2.0: []}
    for s in rsh.SEEDS:
        raw_wins = generate_packets_for_seed(s, overlapping=False)
        w1, w2 = [], []
        for atk_type, t0, pkts in raw_wins:
            w1.append((atk_type, packets_to_flows([p for p in pkts if p["ts"] < (t0 + 1.0)])))
            w2.append((atk_type, packets_to_flows(pkts)))
        wins_by_w[1.0].append(w1)
        wins_by_w[2.0].append(w2)
        print(f"  Generated 1s/2s flows for seed {s}", flush=True)
    wins_by_w[5.0] = wins_by_w[2.0]

    for W in [1.0, 2.0, 5.0]:
        seed_windows = wins_by_w[W]

        for K in [3, 5, 10]:
            m_list = [eval_rf_custom(reg_bundle, wins, k_scan=K, k_brute=K, theta=0.50) for wins in seed_windows]
            df_m = pd.DataFrame(m_list)
            row = {
                "W": W,
                "K": K,
                "fpr_mean": round(float(df_m["fpr"].mean()), 2),
                "fpr_std": round(float(df_m["fpr"].std(ddof=1)), 2),
                "s1_rec_mean": round(float(df_m["recall_s1"].mean()), 2),
                "s1_rec_std": round(float(df_m["recall_s1"].std(ddof=1)), 2),
                "s2_rec_mean": round(float(df_m["recall_s2"].mean()), 2),
                "s2_rec_std": round(float(df_m["recall_s2"].std(ddof=1)), 2),
                "tot_rec_mean": round(float(df_m["recall_total"].mean()), 2),
                "tot_rec_std": round(float(df_m["recall_total"].std(ddof=1)), 2),
                "f1_mac_mean": round(float(df_m["f1_macro"].mean()), 2),
                "f1_mac_std": round(float(df_m["f1_macro"].std(ddof=1)), 2),
            }
            results.append(row)
            print(
                f"  W={W:.1f}s K={K:2d} | FPR={row['fpr_mean']:4.2f}±{row['fpr_std']:4.2f}% "
                f"| S1={row['s1_rec_mean']:5.1f}% | S2={row['s2_rec_mean']:5.1f}±{row['s2_rec_std']:4.1f}% "
                f"| TotRec={row['tot_rec_mean']:5.1f}% | MacF1={row['f1_mac_mean']:5.2f}%"
            )
    return results, wins_by_w[2.0]


def step2_text_and_mrt():
    print("\n--- STEP 2: t_ext Micro-Benchmark & Right-Skewed Log-Normal MRT Sensitivity ---")
    raw_wins = generate_packets_for_seed(42, overlapping=False)
    pkt_batches = [pkts for _, _, pkts in raw_wins]
    # Warmup
    for pkts in pkt_batches[:10]:
        _ = packets_to_flows(pkts)

    timings_ms = []
    for _ in range(5):
        for pkts in pkt_batches:
            t_a = time.perf_counter()
            _ = packets_to_flows(pkts)
            t_b = time.perf_counter()
            timings_ms.append((t_b - t_a) * 1000.0)

    arr = np.array(timings_ms)
    t_ext_stats = {
        "n_runs": len(arr),
        "mean_ms": round(float(arr.mean()), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "std_ms": round(float(arr.std(ddof=1)), 2),
        "min_ms": round(float(arr.min()), 2),
        "max_ms": round(float(arr.max()), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }
    print(f"  t_ext (packets_to_flows, 300 runs): median={t_ext_stats['median_ms']} ms, mean={t_ext_stats['mean_ms']} ms, P95={t_ext_stats['p95_ms']} ms")

    # Analytical MRT with t_ext
    W = 2000.0
    t_ext = t_ext_stats["median_ms"]
    t_inf = 8.4
    t_que = 2.0
    t_api = 27.0
    t_prop = 526.6
    mrt_api = W + t_ext + t_inf + t_que + t_api
    eff_mrt = mrt_api + t_prop

    # Monte Carlo 10,000 samples: Uniform vs Log-Normal (same median)
    rng = np.random.RandomState(42)
    N = 10000
    t_ext_mc = rng.choice(arr, size=N, replace=True)
    t_inf_mc = np.full(N, t_inf)
    t_que_mc = rng.uniform(1.0, 3.0, size=N)

    # Uniform baseline
    t_api_u = rng.uniform(16.0, 38.0, size=N)
    t_prop_u = rng.uniform(480.0, 580.0, size=N)
    eff_u = W + t_ext_mc + t_inf_mc + t_que_mc + t_api_u + t_prop_u

    # Log-normal (moderate sigma=0.35, heavy sigma=0.50)
    def summarize_mc(vals):
        return {
            "mean_ms": round(float(np.mean(vals)), 1),
            "median_ms": round(float(np.median(vals)), 1),
            "p95_ms": round(float(np.percentile(vals, 95)), 1),
            "p99_ms": round(float(np.percentile(vals, 99)), 1),
        }

    t_api_ln1 = np.exp(np.log(27.0) + rng.normal(0, 0.35, size=N))
    t_prop_ln1 = np.exp(np.log(526.6) + rng.normal(0, 0.35, size=N))
    eff_ln1 = W + t_ext_mc + t_inf_mc + t_que_mc + t_api_ln1 + t_prop_ln1

    t_api_ln2 = np.exp(np.log(27.0) + rng.normal(0, 0.50, size=N))
    t_prop_ln2 = np.exp(np.log(526.6) + rng.normal(0, 0.50, size=N))
    eff_ln2 = W + t_ext_mc + t_inf_mc + t_que_mc + t_api_ln2 + t_prop_ln2

    mrt_summary = {
        "t_ext_stats": t_ext_stats,
        "analytical_point": {
            "mrt_api_ms": round(mrt_api, 1),
            "effective_mrt_ms": round(eff_mrt, 1),
            "w_share_pct": round(W / eff_mrt * 100, 1),
            "compute_api_share_pct": round((t_ext + t_inf + t_que + t_api) / eff_mrt * 100, 1),
            "prop_share_pct": round(t_prop / eff_mrt * 100, 1),
        },
        "mc_uniform": summarize_mc(eff_u),
        "mc_lognormal_sigma035": summarize_mc(eff_ln1),
        "mc_lognormal_sigma050": summarize_mc(eff_ln2),
    }
    print(f"  Analytical Effective MRT (with t_ext): {mrt_summary['analytical_point']['effective_mrt_ms']} ms (W share: {mrt_summary['analytical_point']['w_share_pct']}%)")
    print(f"  MC Uniform:   {mrt_summary['mc_uniform']}")
    print(f"  MC LogN 0.35: {mrt_summary['mc_lognormal_sigma035']}")
    print(f"  MC LogN 0.50: {mrt_summary['mc_lognormal_sigma050']}")
    return mrt_summary


def step3_and_4_cic_and_harness(reg_bundle, cal_bundle, std_wins):
    print("\n--- STEP 3 & 4: CIC-IDS2017 Group-Split Voting, Calibrated theta*, & Overlapping Harness ---")
    df = tao.load_grouped(max_benign=200000, block_size=500, seed=42)
    X = df[ROBUST_FEATURES]
    y = df["label"]
    groups = df["group_id"]

    sgkf_outer = StratifiedGroupKFold(n_splits=4)
    train_idx, test_idx = next(sgkf_outer.split(X, y, groups))
    Xtr, Xte = X.iloc[train_idx].reset_index(drop=True), X.iloc[test_idx].reset_index(drop=True)
    ytr, yte = y.iloc[train_idx].reset_index(drop=True), y.iloc[test_idx].reset_index(drop=True)
    gtr, gte = groups.iloc[train_idx].reset_index(drop=True), groups.iloc[test_idx].reset_index(drop=True)

    # Step 3a: Optimize theta* for Calibrated RF on an internal validation fold of Xtr (zero test leakage)
    sgkf_val = StratifiedGroupKFold(n_splits=3)
    _, val_idx = next(sgkf_val.split(Xtr, ytr, gtr))
    Xval, yval = Xtr.iloc[val_idx], ytr.iloc[val_idx]
    cal_model = cal_bundle["model"]
    classes = list(cal_model.classes_)
    val_probs = cal_model.predict_proba(Xval)
    ben_idx = classes.index("benign")
    atk_indices = [i for i, c in enumerate(classes) if c != "benign"]

    best_theta, best_f1 = 0.50, -1.0
    for th in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        # Predict attack if max attack class prob >= th, else benign
        preds = []
        for row_p in val_probs:
            best_atk_i = max(atk_indices, key=lambda idx: row_p[idx])
            if row_p[best_atk_i] >= th:
                preds.append(classes[best_atk_i])
            else:
                preds.append("benign")
        f1m = f1_score(yval, preds, labels=["benign", "bruteforce", "portscan"], average="macro", zero_division=0)
        if f1m > best_f1:
            best_f1 = f1m
            best_theta = th
    print(f"  Calibrated RF optimal theta* on internal CIC validation fold: theta* = {best_theta:.2f} (Val Macro-F1 = {best_f1*100:.2f}%)")

    # Evaluate Calibrated RF at theta* on standard 10-seed hardened harness
    cal_std_res = [eval_rf_custom(cal_bundle, w, k_scan=5, k_brute=5, theta=best_theta) for w in std_wins]
    df_cal_std = pd.DataFrame(cal_std_res)
    cal_std_summary = {
        "theta_star": best_theta,
        "precision": f"{df_cal_std['precision'].mean():.2f} +/- {df_cal_std['precision'].std(ddof=1):.2f}",
        "recall_s1": f"{df_cal_std['recall_s1'].mean():.1f} +/- {df_cal_std['recall_s1'].std(ddof=1):.1f}",
        "recall_s2": f"{df_cal_std['recall_s2'].mean():.1f} +/- {df_cal_std['recall_s2'].std(ddof=1):.1f}",
        "f1_macro": f"{df_cal_std['f1_macro'].mean():.2f} +/- {df_cal_std['f1_macro'].std(ddof=1):.2f}",
        "fpr": f"{df_cal_std['fpr'].mean():.2f} +/- {df_cal_std['fpr'].std(ddof=1):.2f}",
    }
    print(f"  Calibrated RF (theta*={best_theta:.2f}) on 10-seed hardened harness: {cal_std_summary}")

    # Step 4a: Candidate rule (K_brute=5, K_scan=30) on standard 10-seed hardened harness
    cand_std_res = [eval_rf_custom(reg_bundle, w, k_scan=30, k_brute=5, theta=0.50) for w in std_wins]
    df_cand_std = pd.DataFrame(cand_std_res)
    cand_std_summary = {
        "precision": f"{df_cand_std['precision'].mean():.2f} +/- {df_cand_std['precision'].std(ddof=1):.2f}",
        "recall_s1": f"{df_cand_std['recall_s1'].mean():.1f} +/- {df_cand_std['recall_s1'].std(ddof=1):.1f}",
        "recall_s2": f"{df_cand_std['recall_s2'].mean():.1f} +/- {df_cand_std['recall_s2'].std(ddof=1):.1f}",
        "f1_macro": f"{df_cand_std['f1_macro'].mean():.2f} +/- {df_cand_std['f1_macro'].std(ddof=1):.2f}",
        "fpr": f"{df_cand_std['fpr'].mean():.2f} +/- {df_cal_std['fpr'].std(ddof=1):.2f}",
    }
    print(f"  Regularized RF (K_brute=5, K_scan=30) on 10-seed hardened harness: {cand_std_summary}")

    # Step 3b: Overlapping 10-seed harness
    ov_wins = []
    for s in rsh.SEEDS:
        raw_w = generate_packets_for_seed(s, overlapping=True)
        ov_wins.append([(atk, packets_to_flows(pkts)) for atk, _, pkts in raw_w])

    ov_summary = {}
    for label, fn in [
        ("Regularized_RF_Robust (K=5)", lambda w: eval_rf_custom(reg_bundle, w, 5, 5, 0.50)),
        ("Regularized_RF_Robust (K_b=5,K_s=30)", lambda w: eval_rf_custom(reg_bundle, w, 30, 5, 0.50)),
        (f"Reg_Calibrated_RF (theta*={best_theta:.2f})", lambda w: eval_rf_custom(cal_bundle, w, 5, 5, best_theta)),
        ("Heuristics (thresh>=5)", lambda w: eval_heuristics_thresh(w, 5)),
        ("Heuristics (thresh>=7)", lambda w: eval_heuristics_thresh(w, 7)),
        ("Heuristics (thresh>=8)", lambda w: eval_heuristics_thresh(w, 8)),
    ]:
        df_ov = pd.DataFrame([fn(w) for w in ov_wins])
        ov_summary[label] = {
            "precision": f"{df_ov['precision'].mean():.2f} +/- {df_ov['precision'].std(ddof=1):.2f}",
            "recall_s1": f"{df_ov['recall_s1'].mean():.1f} +/- {df_ov['recall_s1'].std(ddof=1):.1f}",
            "recall_s2": f"{df_ov['recall_s2'].mean():.1f} +/- {df_ov['recall_s2'].std(ddof=1):.1f}",
            "f1_macro": f"{df_ov['f1_macro'].mean():.2f} +/- {df_ov['f1_macro'].std(ddof=1):.2f}",
            "fpr": f"{df_ov['fpr'].mean():.2f} +/- {df_ov['fpr'].std(ddof=1):.2f}",
        }
        print(f"  [Overlapping] {label:36s}: {ov_summary[label]}")

    # Step 4b: Block-level K>=5 voting on StratifiedGroupKFold test split (Xte, yte, gte)
    reg_model = reg_bundle["model"]
    reg_classes = list(reg_model.classes_)
    probs_te = reg_model.predict_proba(Xte)
    pred_te = np.array([reg_classes[i] for i in probs_te.argmax(axis=1)])
    confs_te = probs_te.max(axis=1)

    df_blk = pd.DataFrame({"group_id": gte.values, "truth": yte.values, "pred": pred_te, "conf": confs_te})
    blk_yt, blk_yp = [], []
    for _, grp in df_blk.groupby("group_id", sort=False):
        # Block ground truth: majority attack class if >= 5 attack rows, else benign
        true_atk = grp[grp["truth"] != "benign"]
        t_lbl = true_atk["truth"].value_counts().index[0] if len(true_atk) >= 5 else "benign"
        pred_atk = grp[(grp["pred"] != "benign") & (grp["conf"] >= 0.50)]
        p_lbl = pred_atk["pred"].value_counts().index[0] if len(pred_atk) >= 5 else "benign"
        blk_yt.append(t_lbl)
        blk_yp.append(p_lbl)

    blk_rep = classification_report(blk_yt, blk_yp, labels=["benign", "bruteforce", "portscan"], output_dict=True, zero_division=0)
    blk_summary = {
        "n_test_blocks": len(blk_yt),
        "macro_f1": round(blk_rep["macro avg"]["f1-score"] * 100, 2),
        "benign_f1": round(blk_rep["benign"]["f1-score"] * 100, 2),
        "bruteforce_f1": round(blk_rep["bruteforce"]["f1-score"] * 100, 2),
        "portscan_f1": round(blk_rep["portscan"]["f1-score"] * 100, 2),
        "portscan_blocks": int(sum(1 for x in blk_yt if x == "portscan")),
        "bruteforce_blocks": int(sum(1 for x in blk_yt if x == "bruteforce")),
    }
    print(f"  [Group-Split Block Voting K>=5] {blk_summary}")

    return {
        "calibrated_theta_star": cal_std_summary,
        "candidate_rule_std_harness": cand_std_summary,
        "overlapping_harness": ov_summary,
        "group_split_block_voting": blk_summary,
    }


def step4_insdn_per_class_f1():
    print("\n--- STEP 4c: InSDN Per-Class Flow F1 ---")
    usecols = list(eiz.INSDN_TO_CIC2017_ROBUST_MAP.keys()) + ["Label"]
    df = pd.read_csv(eiz.INSDN_CSV, usecols=lambda c: c.strip() in set(usecols), low_memory=False)
    df.columns = df.columns.str.strip()
    df["Label"] = df["Label"].astype(str).str.strip()
    df = df[df["Label"].isin(eiz.INSDN_LABEL_MAP)].copy()
    df["truth"] = df["Label"].map(eiz.INSDN_LABEL_MAP)
    df = df.rename(columns=eiz.INSDN_TO_CIC2017_ROBUST_MAP)
    df[ROBUST_FEATURES] = clean(df[ROBUST_FEATURES])

    X = df[ROBUST_FEATURES]
    y_true = df["truth"].values
    out = {}
    for mname, fname in [
        ("Original_RF_Robust", "rf_model_robust.joblib"),
        ("Regularized_RF_Robust", "rf_model_robust_reg.joblib"),
        ("Reg_Calibrated_RF_Robust", "rf_model_robust_reg_cal.joblib"),
    ]:
        mb = joblib.load(os.path.join(MODELS_DIR, fname))
        model = mb["model"]
        classes = list(model.classes_)
        probs = model.predict_proba(X)
        pred_cls = np.array([classes[i] for i in probs.argmax(axis=1)])
        rep = classification_report(y_true, pred_cls, labels=["benign", "bruteforce", "portscan"], output_dict=True, zero_division=0)
        out[mname] = {
            c: {
                "prec": round(rep[c]["precision"] * 100, 2),
                "rec": round(rep[c]["recall"] * 100, 2),
                "f1": round(rep[c]["f1-score"] * 100, 2),
            }
            for c in ["benign", "bruteforce", "portscan"]
        }
        out[mname]["macro_f1"] = round(rep["macro avg"]["f1-score"] * 100, 2)
        print(f"  InSDN Per-Class Flow {mname}: {out[mname]}")
    return out


def main():
    t0 = time.time()
    reg_bundle = joblib.load(os.path.join(MODELS_DIR, "rf_model_robust_reg.joblib"))
    cal_bundle = joblib.load(os.path.join(MODELS_DIR, "rf_model_robust_reg_cal.joblib"))

    step1_res, std_wins = step1_wk_grid(reg_bundle)
    results = {
        "step1_wk_grid": step1_res,
        "step2_text_mrt": step2_text_and_mrt(),
        "step3_4_cic_harness": step3_and_4_cic_and_harness(reg_bundle, cal_bundle, std_wins),
        "step4_insdn_per_class_f1": step4_insdn_per_class_f1(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = os.path.join(LOG_DIR, "poc_stage1_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved all Stage 1 results to: {out_path} ({results['elapsed_sec']} s)")


if __name__ == "__main__":
    main()
