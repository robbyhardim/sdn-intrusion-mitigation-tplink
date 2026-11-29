"""Dijalankan di mesin PENYERANG. Mencatat t0 (mulai serangan) dan t6 (serangan efektif terhenti).
Contoh:
  python attacker_runner.py --type portscan  --target 192.168.20.10 --probe-port 80 -- nmap -sS -p- -T4 192.168.20.10
  python attacker_runner.py --type bruteforce --target 192.168.20.10 --probe-port 22 -- hydra -l admin -P pw.txt -t 4 ssh://192.168.20.10
Keluaran (append): attacks.csv (run_id,src_ip,attack_type,t_start,t_end) dan runs.csv (run_id,src_ip,t0,t6)
Jam harus sinkron NTP dengan PC analitik. Catatan: trafik probe berasal dari IP penyerang dan ikut terhitung sebagai trafik serangan.
"""
import argparse, subprocess, socket, threading, time, csv, os, uuid

def append(path, header, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(header)
        w.writerow(row)

def probe(target, port, state, stop, fails_needed=5, interval=0.1):
    fails = 0; first_fail = None
    while not stop.is_set():
        t = time.time()
        try:
            socket.create_connection((target, port), timeout=0.3).close()
            fails = 0; first_fail = None
        except OSError:
            fails += 1
            if first_fail is None: first_fail = t
            if fails >= fails_needed and state["t6"] is None:
                state["t6"] = first_fail
        time.sleep(max(0, interval - (time.time() - t)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--probe-port", type=int, required=True)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd

    src_ip = socket.gethostbyname(socket.gethostname())  # sesuaikan jika multi-NIC
    run_id = uuid.uuid4().hex[:8]
    state, stop = {"t6": None}, threading.Event()
    threading.Thread(target=probe, args=(a.target, a.probe_port, state, stop), daemon=True).start()

    t0 = time.time()
    proc = subprocess.Popen(cmd)
    while proc.poll() is None and state["t6"] is None and time.time() - t0 < a.timeout:
        time.sleep(0.05)
    # beri sedikit waktu setelah blokir terdeteksi, lalu hentikan serangan
    if proc.poll() is None: proc.terminate()
    stop.set(); t_end = time.time()

    append("attacks.csv", ["run_id","src_ip","attack_type","t_start","t_end"],
           [run_id, src_ip, a.type, t0, t_end])
    append("runs.csv", ["run_id","src_ip","t0","t6"], [run_id, src_ip, t0, state["t6"] or ""])
    print(f"run={run_id} t0={t0:.3f} t6={state['t6']}")
