import os
import time
import hashlib
import httpx
from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from collections import deque

app = FastAPI(title="router-api")

REQS = Counter(
    "router_requests_total",
    "Total requests handled by router",
    ["version", "status"]
)

LAT = Histogram(
    "router_request_latency_seconds",
    "Router end-to-end latency in seconds",
    buckets=(0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 5)
)

ROLLING_N = int(os.getenv("ROLLING_N", "50"))          
V2_MIN_REQUESTS = int(os.getenv("V2_MIN_REQUESTS", "10"))
V2_ERR_THRESHOLD = float(os.getenv("V2_ERR_THRESHOLD", "0.2"))  

v2_window = deque(maxlen=ROLLING_N)

CANARY_OVERRIDE_PERCENT: int | None = None

MODEL_V1_URL = os.getenv("MODEL_V1_URL", "http://localhost:8001/predict")
MODEL_V2_URL = os.getenv("MODEL_V2_URL", "http://localhost:8002/predict")

CANARY_PERCENT = int(os.getenv("CANARY_PERCENT", "10"))

ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "devtoken")

class PredictRequest(BaseModel):
    request_id: str
    user_id: str
    features: list[float] = Field(..., min_items=30, max_items=30)

@app.get("/health")
def health():
    effective = CANARY_OVERRIDE_PERCENT if CANARY_OVERRIDE_PERCENT is not None else CANARY_PERCENT
    return {
        "status": "ok",
        "canary_percent_config": CANARY_PERCENT,
        "canary_percent_effective": effective,
        "override_active": CANARY_OVERRIDE_PERCENT is not None,
        "model_v1": MODEL_V1_URL,
        "model_v2": MODEL_V2_URL
    }

def choose_version(user_id: str) -> str:
    effective_percent = CANARY_OVERRIDE_PERCENT if CANARY_OVERRIDE_PERCENT is not None else CANARY_PERCENT
    h = hashlib.sha256(user_id.encode()).hexdigest()
    bucket = int(h, 16) % 100
    return "v2" if bucket < effective_percent else "v1"

def require_admin(x_admin_token: str | None):
    if x_admin_token != ADMIN_TOKEN:
        raise HTTPException(status_code=401, detail="Unauthorized")

@app.post("/predict")
async def predict(req: PredictRequest):
    t0 = time.perf_counter()
    version = choose_version(req.user_id)
    target = MODEL_V2_URL if version == "v2" else MODEL_V1_URL

    status = "success"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(target, json=req.model_dump())

        if r.status_code != 200:
            status = "error"
            data = {
                "error": "upstream_model_error",
                "model_version": version,
                "upstream_status": r.status_code,
                "upstream_body": r.text[:300],
                "target": target,
            }
        else:
            data = r.json()
            data["model_version"] = version

    except Exception as e:
        status = "error"
        data = {
            "error": "router_exception",
            "model_version": version,
            "detail": str(e),
            "target": target,
        }

    # metrics
    elapsed = time.perf_counter() - t0
    LAT.observe(elapsed)
    REQS.labels(version=version, status=status).inc()

    # auto-rollback: only track v2 outcomes
    global CANARY_OVERRIDE_PERCENT
    if version == "v2":
        v2_window.append(1 if status == "error" else 0)

        v2_reqs = len(v2_window)
        v2_errs = sum(v2_window)
        v2_err_rate = (v2_errs / v2_reqs) if v2_reqs else 0.0

        # trigger rollback if enough samples and error rate too high
        if v2_reqs >= V2_MIN_REQUESTS and v2_err_rate >= V2_ERR_THRESHOLD:
            CANARY_OVERRIDE_PERCENT = 0  # all traffic -> v1
            data["auto_rollback_triggered"] = True
            data["v2_err_rate_window"] = v2_err_rate
        else:
            data["v2_err_rate_window"] = v2_err_rate

    data["router_latency_ms"] = int(elapsed * 1000)
    return data

class CanaryUpdate(BaseModel):
    percent: int = Field(..., ge=0, le=100)

@app.post("/canary")
def set_canary(body: CanaryUpdate, x_admin_token: str | None = Header(default=None)):
    global CANARY_PERCENT
    require_admin(x_admin_token)
    CANARY_PERCENT = body.percent
    return {"status": "ok", "canary_percent": CANARY_PERCENT}

@app.post("/promote")
def promote(x_admin_token: str | None = Header(default=None)):
    global CANARY_PERCENT
    require_admin(x_admin_token)
    CANARY_PERCENT = 100
    return {"status": "ok", "canary_percent": CANARY_PERCENT, "message": "All traffic -> v2"}

@app.post("/rollback")
def rollback(x_admin_token: str | None = Header(default=None)):
    global CANARY_PERCENT
    require_admin(x_admin_token)
    CANARY_PERCENT = 0
    return {"status": "ok", "canary_percent": CANARY_PERCENT, "message": "All traffic -> v1"}

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.post("/clear-override")
def clear_override(x_admin_token: str | None = Header(default=None)):
    global CANARY_OVERRIDE_PERCENT
    require_admin(x_admin_token)
    CANARY_OVERRIDE_PERCENT = None
    return {"status": "ok", "override_active": False}