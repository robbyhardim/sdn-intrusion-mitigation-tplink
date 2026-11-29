from scapy.all import AsyncSniffer, IP, TCP, UDP
import queue, time
pkt_q = queue.Queue(maxsize=200_000)
dropped = 0

def _on_pkt(p):
    global dropped
    if IP not in p: return
    l4 = p[TCP] if TCP in p else p[UDP] if UDP in p else None
    try:
        pkt_q.put_nowait({"ts": time.time(), "src": p[IP].src, "dst": p[IP].dst,
                          "proto": p[IP].proto,
                          "plen": len(l4.payload) if l4 is not None else 0,   # payload L4 (sesuai CIC)
                          "sport": getattr(l4, "sport", 0), "dport": getattr(l4, "dport", 0),
                          "flags": int(p[TCP].flags) if TCP in p else 0})
    except queue.Full:
        dropped += 1

def start_sniffer(iface):
    s = AsyncSniffer(iface=iface, prn=_on_pkt, store=False)
    s.start(); return s
