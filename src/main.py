"""Orkestrasi live. Keluaran:
  predictions.csv     : window_time, src_ip, pred, conf, n_attack_flows, n_flows   (SEMUA keputusan per IP/window)
  detections_raw.csv  : src_ip, label, conf, t1, t2, t3, t4, t5, ok
Jalankan sebagai Administrator (Npcap). Ctrl+C untuk berhenti."""
import threading, queue, csv, time, os
import config
from sniffer import pkt_q, start_sniffer
from features import packets_to_flows
from inference import predict_flows, decide_per_source
if getattr(config, "ROUTER_TYPE", "omada").lower() == "mikrotik":
    from mitigator_mikrotik import block_ip
    print("[INIT] Menggunakan modul mitigasi: MikroTik RouterOS REST API")
else:
    from mitigator import block_ip
    print("[INIT] Menggunakan modul mitigasi: TP-Link Omada Open API")

feat_q = queue.Queue()

def aggregator_loop():
    while True:
        t_end, buf = time.time() + config.WINDOW_SEC, []
        while time.time() < t_end:
            try: buf.append(pkt_q.get(timeout=0.1))
            except queue.Empty: pass
        if not buf: continue
        t1_by_src = {}
        for p in buf: t1_by_src.setdefault(p["src"], p["ts"])      # paket pertama per sumber
        flows = packets_to_flows(buf)
        if not flows.empty:
            flows["t1"] = flows.src_ip.map(t1_by_src)
            feat_q.put((time.time(), flows))                       # t2 = fitur siap

def _writer(path, header):
    new = not os.path.exists(path)
    f = open(path, "a", newline=""); w = csv.writer(f)
    if new: w.writerow(header)
    return f, w

if __name__ == "__main__":
    start_sniffer(config.IFACE)
    threading.Thread(target=aggregator_loop, daemon=True).start()
    fp, wp = _writer("predictions.csv", ["window_time", "src_ip", "pred", "conf", "n_attack_flows", "n_flows"])
    fd, wd = _writer("detections_raw.csv", ["src_ip", "label", "conf", "t1", "t2", "t3", "t4", "t5", "ok"])
    print("Running... Ctrl+C to stop")
    try:
        while True:
            t2, flows = feat_q.get()
            dec = decide_per_source(predict_flows(flows))
            t3 = time.time()
            t1 = flows.groupby("src_ip").t1.min()
            for _, r in dec.iterrows():
                wp.writerow([t2, r.src_ip, r.pred, round(r.conf, 4), r.n_attack_flows, r.n_flows])
            fp.flush()
            for _, a in dec[dec.pred != "benign"].iterrows():
                res = block_ip(a.src_ip)
                if res.get("skipped"): continue
                wd.writerow([a.src_ip, a.pred, round(a.conf, 4), t1[a.src_ip], t2, t3,
                             res.get("t4"), res.get("t5"), res.get("ok")])
                fd.flush()
    except KeyboardInterrupt:
        pass
