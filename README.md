## Kubernetes Canary ML Inference Platform
Production-style ML inference system demonstrating canary deployment, automated rollback, and observability using Docker, FastAPI, and Kubernetes.
This project simulates real-world ML deployment practices by running multiple model versions behind a routing layer that safely rolls out updates.

Client
   ↓
Router API (Canary Controller)
   ├── model-api-v1 (Logistic Regression)
   └── model-api-v2 (Random Forest)


### Key Features:
Sticky user-based traffic routing
ConfigMap-driven canary percentage
Kubernetes Secrets for admin control
Prometheus-style metrics
Automatic rollback on elevated error rate
Dockerized microservices deployed on Kind

### Tech Stack
Python, FastAPI
Docker
Kubernetes (Kind)
Prometheus Metrics
Scikit-learn
REST APIs

### Deployment Flow
1. Build Docker Images
```
docker build -t model-api-v1 ./services/model_api_v1
docker build -t model-api-v2 ./services/model_api_v2
docker build -t router-api ./services/router_api
```

2. Load Images into Kind
```
kind load docker-image model-api-v1
kind load docker-image model-api-v2
kind load docker-image router-api
```

3. Deploy to Kubernetes
`kubectl apply -f infra/k8s/`

4. Port Forward Router
`kubectl port-forward deploy/router-api 18000:8000`

Health Check
`curl http://localhost:18000/health`

### Canary Deployment
Traffic Split is controlled via ConfigMap
```
kubectl patch configmap router-config -p '{"data":{"CANARY_PERCENT":"50"}}'
kubectl rollout restart deploy/router-api
```

### Auto Rollback
Router monitors v2 error rate:
* If error rate exceeds threshold
* Canary override activates
* All traffic routed back to v1
This simulates real production safety mechanisms.

### Load Testing
`URL=http://localhost:18000/predict N=500 python training/load_test.py`
Outputs:
* v1 vs v2 traffic distribution
* latency p50/p95
* error rate