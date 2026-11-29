IFACE = "Ethernet 2"
WINDOW_SEC = 2
PROB_THRESHOLD = 0.50          # ambang probabilitas per flow (>=0.50 untuk klasifikasi multi-kelas)
MIN_ATTACK_FLOWS = 5           # minimal jumlah flow serangan dari satu IP dalam satu window
WHITELIST = {"192.168.88.1", "192.168.88.10", "192.168.88.5", "192.168.0.1", "192.168.0.10", "192.168.0.5"}   # gateway, PC analitik, server target
import os
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(_REPO_ROOT, "models", "rf_model_robust_reg.joblib"))
ROUTER_TYPE = os.environ.get("ROUTER_TYPE", "omada")

