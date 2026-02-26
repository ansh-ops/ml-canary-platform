import time
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL = joblib.load("model.joblib")

app = FastAPI(title="model-api-v1")

class PredictRequest(BaseModel):
    request_id: str
    user_id: str
    features: list[float] = Field(..., min_items=30, max_items=30)

class PredictResponse(BaseModel):
    request_id: str
    prediction: int
    score: float
    latency_ms: int

@app.get("/health")
def health():
    return {"status": "ok", "version": "v1"}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    x = np.array(req.features, dtype=float).reshape(1, -1)

    if hasattr(MODEL, "predict_proba"):
        score = float(MODEL.predict_proba(x)[:, 1][0])
    else:
        # fallback
        score = float(MODEL.predict(x)[0])

    pred = 1 if score >= 0.5 else 0
    latency_ms = int((time.perf_counter() - t0) * 1000)

    return {
        "request_id": req.request_id,
        "prediction": pred,
        "score": score,
        "latency_ms": latency_ms
    }