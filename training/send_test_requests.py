import requests
from sklearn.datasets import load_breast_cancer
import os

URL = os.getenv("URL", "http://localhost:8000/predict")
data = load_breast_cancer()
X = data.data

user_ids = ["u1","u2","u3","u4","u5","u6","u7","u8","u9","u10"]

for i, user_id in enumerate(user_ids):
    payload = {
        "request_id": f"r{i}",
        "user_id": user_id,
        "features": X[i].tolist()
    }
    resp = requests.post(URL, json=payload)
    print(user_id, resp.json()["model_version"], resp.json()["score"])