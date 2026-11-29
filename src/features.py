"""Ekstraksi fitur flow bergaya CIC-IDS2017 (subset, nama kolom sama dengan CSV dataset).
DIPAKAI BERSAMA oleh train.py (via nama kolom CSV) dan pipeline live (dihitung ulang dari paket).

Satuan mengikuti CIC-IDS2017: durasi & IAT dalam MIKRODETIK, panjang paket = ukuran payload L4 (byte).
CATATAN: ini implementasi ulang, BUKAN CICFlowMeter asli. Flow yang melewati batas window
dipotong (partial flow); bahas sebagai limitasi di tesis.
"""
import numpy as np
import pandas as pd

SYN, RST, FIN, PSH, ACK, URG = 0x02, 0x04, 0x01, 0x08, 0x10, 0x20

FEATURES = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count",
    "ACK Flag Count", "URG Flag Count",
    "Min Packet Length", "Max Packet Length", "Packet Length Mean", "Packet Length Std",
    "Packet Length Variance", "Down/Up Ratio",
]
# Profil robust: tanpa flag count (artefak CIC) dan fitur timing (bergantung kecepatan jaringan).
ROBUST_FEATURES = [f for f in FEATURES if "Flag Count" not in f and "IAT" not in f
                   and f not in ("Flow Duration", "Flow Bytes/s", "Flow Packets/s")]
# Sengaja TIDAK memakai Destination Port / IP / timestamp (hindari shortcut learning).

def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Pembersihan identik untuk training & live."""
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    return df.clip(lower=0)

def _stats(a):
    a = np.asarray(a, dtype=float)
    if a.size == 0: return 0.0, 0.0, 0.0, 0.0     # mean, std, max, min
    return a.mean(), (a.std(ddof=1) if a.size > 1 else 0.0), a.max(), a.min()

def _iat_us(ts):
    ts = np.sort(np.asarray(ts, dtype=float))
    return np.diff(ts) * 1e6

def _flow_row(g: pd.DataFrame, init_src: str):
    fwd = g[g.src == init_src]; bwd = g[g.src != init_src]
    dur = (g.ts.max() - g.ts.min()) * 1e6
    fl = fwd.plen.values; bl = bwd.plen.values; al = g.plen.values
    fm, fs, fx, fn = _stats(fl); bm, bs, bx, bn = _stats(bl)
    am, as_, ax, an = _stats(al)
    fi = _iat_us(fwd.ts); bi = _iat_us(bwd.ts); gi = _iat_us(g.ts)
    gm, gs, gx, gn = _stats(gi); fim, fis, fix, fin_ = _stats(fi); bim, bis, bix, bin_ = _stats(bi)
    fl_ = g["flags"].values
    cnt = lambda m: int(((fl_ & m) > 0).sum())
    return {
        "Flow Duration": dur, "Total Fwd Packets": len(fwd), "Total Backward Packets": len(bwd),
        "Total Length of Fwd Packets": fl.sum(), "Total Length of Bwd Packets": bl.sum(),
        "Fwd Packet Length Max": fx, "Fwd Packet Length Min": fn, "Fwd Packet Length Mean": fm, "Fwd Packet Length Std": fs,
        "Bwd Packet Length Max": bx, "Bwd Packet Length Min": bn, "Bwd Packet Length Mean": bm, "Bwd Packet Length Std": bs,
        "Flow Bytes/s": (al.sum() / (dur / 1e6)) if dur > 0 else np.inf,
        "Flow Packets/s": (len(g) / (dur / 1e6)) if dur > 0 else np.inf,
        "Flow IAT Mean": gm, "Flow IAT Std": gs, "Flow IAT Max": gx, "Flow IAT Min": gn,
        "Fwd IAT Total": fi.sum(), "Fwd IAT Mean": fim, "Fwd IAT Std": fis, "Fwd IAT Max": fix, "Fwd IAT Min": fin_,
        "Bwd IAT Total": bi.sum(), "Bwd IAT Mean": bim, "Bwd IAT Std": bis, "Bwd IAT Max": bix, "Bwd IAT Min": bin_,
        "FIN Flag Count": cnt(FIN), "SYN Flag Count": cnt(SYN), "RST Flag Count": cnt(RST),
        "PSH Flag Count": cnt(PSH), "ACK Flag Count": cnt(ACK), "URG Flag Count": cnt(URG),
        "Min Packet Length": an, "Max Packet Length": ax, "Packet Length Mean": am,
        "Packet Length Std": as_, "Packet Length Variance": as_ ** 2,
        "Down/Up Ratio": int(len(bwd) / len(fwd)) if len(fwd) else 0,
    }

def packets_to_flows(pkts) -> pd.DataFrame:
    """pkts: list[dict(ts,src,dst,proto,plen,sport,dport,flags)] -> satu baris per flow (bidirectional 5-tuple)."""
    df = pd.DataFrame(pkts)
    if df.empty: return df
    a = df[["src", "sport"]].astype(str).agg(":".join, axis=1)
    b = df[["dst", "dport"]].astype(str).agg(":".join, axis=1)
    lo = np.where(a <= b, a, b); hi = np.where(a <= b, b, a)
    df["fkey"] = pd.Series(lo, index=df.index) + "|" + pd.Series(hi, index=df.index) + "|" + df.proto.astype(str)
    rows = []
    for _, g in df.groupby("fkey"):
        g = g.sort_values("ts")
        syn = g[((g["flags"] & SYN) > 0) & ((g["flags"] & ACK) == 0)]
        init_src = syn.src.iloc[0] if len(syn) else g.src.iloc[0]   # inisiator = pengirim SYN murni
        r = _flow_row(g, init_src)
        r["src_ip"] = init_src
        r["dst_ip"] = g[g.src != init_src].src.iloc[0] if (g.src != init_src).any() else g.dst.iloc[0]
        r["dst_port"] = int(g[g.src == init_src].dport.iloc[0])
        r["t_first"] = g.ts.min()
        rows.append(r)
    return pd.DataFrame(rows)
