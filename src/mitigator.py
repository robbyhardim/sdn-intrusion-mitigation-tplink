"""Mitigasi via Omada Cloud Open API.
PERINGATAN: path & payload endpoint ACL di bawah adalah PLACEHOLDER. Verifikasi dengan
dokumentasi Swagger Open API akun Omada Cloud Anda sebelum dipakai.
Kredensial dibaca dari environment variable.
"""
import os, time, requests

OMADA_URL     = os.environ.get("OMADA_URL", "https://<region>-omada-northbound.tplinkcloud.com")
OMADAC_ID     = os.environ.get("OMADAC_ID", "")
SITE_ID       = os.environ.get("OMADA_SITE_ID", "")
CLIENT_ID     = os.environ.get("OMADA_CLIENT_ID", "")
CLIENT_SECRET = os.environ.get("OMADA_CLIENT_SECRET", "")

_tok = {"v": None, "exp": 0.0}
blocked = set()

def get_token():
    if _tok["v"] and time.time() < _tok["exp"] - 60: return _tok["v"]
    r = requests.post(f"{OMADA_URL}/openapi/authorize/token",
                      params={"grant_type": "client_credentials"},
                      json={"omadacId": OMADAC_ID, "client_id": CLIENT_ID,
                            "client_secret": CLIENT_SECRET}, timeout=5)
    r.raise_for_status()
    res = r.json()["result"]
    _tok.update(v=res["accessToken"], exp=time.time() + res["expiresIn"])
    return _tok["v"]

def block_ip(ip: str) -> dict:
    if ip in blocked: return {"skipped": True}
    t4 = time.time()
    try:
        url = f"{OMADA_URL}/openapi/v1/{OMADAC_ID}/sites/{SITE_ID}/gateway-acls"   # PLACEHOLDER
        body = {"name": f"ML-BLOCK-{ip}", "status": True, "policy": 0,            # PLACEHOLDER
                "protocols": [0], "sourceType": 0, "sourceIds": [ip], "destinationType": 0}
        r = requests.post(url, json=body, timeout=5,
                          headers={"Authorization": f"AccessToken={get_token()}"})
        ok = r.ok and r.json().get("errorCode") == 0
    except Exception as e:
        return {"ok": False, "t4": t4, "t5": time.time(), "err": str(e)}
    if ok: blocked.add(ip)
    return {"ok": ok, "t4": t4, "t5": time.time()}

def reset_blocked():
    """Panggil setelah ACL dihapus manual/otomatis antar pengulangan uji."""
    blocked.clear()
