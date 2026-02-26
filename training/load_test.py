import os
import time
import requests
from collections import Counter
from sklearn.datasets import load_breast_cancer

URL = os.getenv("URL", "http://localhost:18000/predict")
N = int(os.getenv("N", "200"))
TIMEOUT = float(os.getenv("TIMEOUT", "5"))

data = load_breast_cancer()
X = data.data

# generate many user_ids so sticky routing shows the canary distribution
user_ids = [f"u{i}" for i in range(1, N + 1)]

counts = Counter()
latencies = []
errors = 0

t_start = time.perf_counter()

for i, user_id in enumerate(user_ids):
    payload = {
        "request_id": f"r{i}",
        "user_id": user_id,
        "features": X[i % len(X)].tolist(),
    }

    t0 = time.perf_counter()
    try:
        r = requests.post(URL, json=payload, timeout=TIMEOUT)
        dt = time.perf_counter() - t0

        if not r.ok:
            errors += 1
            counts["error"] += 1
            continue

        j = r.json()
        ver = j.get("model_version", "unknown")
        counts[ver] += 1
        latencies.append(dt)

    except Exception:
        errors += 1
        counts["exception"] += 1

t_total = time.perf_counter() - t_start

def pct(x): 
    return 100.0 * x / max(1, N)

if latencies:
    lat_sorted = sorted(latencies)
    p50 = lat_sorted[int(0.50 * (len(lat_sorted) - 1))]
    p95 = lat_sorted[int(0.95 * (len(lat_sorted) - 1))]
    avg = sum(latencies) / len(latencies)
else:
    p50 = p95 = avg = 0.0

print("\n=== Load Test Summary ===")
print("URL:", URL)
print("Requests:", N)
print("Total time (s):", round(t_total, 3))
print("RPS:", round(N / t_total, 2) if t_total > 0 else 0)
print("Counts:", dict(counts))
print("v1 %:", round(pct(counts.get("v1", 0)), 1))
print("v2 %:", round(pct(counts.get("v2", 0)), 1))
print("Errors:", errors, f"({round(pct(errors), 1)}%)")
print("Latency avg (ms):", round(avg * 1000, 2))
print("Latency p50 (ms):", round(p50 * 1000, 2))
print("Latency p95 (ms):", round(p95 * 1000, 2))