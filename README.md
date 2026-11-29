# Smart Farm Advisor — MLOps Platform

An end-to-end MLOps web application for precision agriculture that serves a unified dashboard and FastAPI inference API for:

1. **Crop Suitability Recommendation** — Top-3 crop predictions from soil NPK, temperature, humidity, pH, and rainfall (`RandomForestClassifier`).
2. **Smart Irrigation Scheduling** — Daily irrigation water requirement (`mm` / `L/m²`) and urgency level from root-zone soil moisture (RZSM), weather, and FAO ET₀ (`RandomForestRegressor`).
3. **Plant Disease Detection & IPM Advisor** — 38-class leaf disease classification from uploaded leaf images (`ResNet18` exported to **ONNX** via `onnxruntime`) paired with structured chemical and organic Integrated Pest Management (IPM) recommendations.

---

## Model Benchmarks & Artifacts

| Module | Selected Model | Baseline Compared | Verified Test Metrics | Artifact |
| :--- | :--- | :--- | :--- | :--- |
| **Crop Suitability** | `RandomForestClassifier` | `XGBClassifier` (`98.64%` acc) | **99.55%** Test Acc · 99.43% CV | `models/best_crop_model.joblib` |
| **Smart Irrigation** | `RandomForestRegressor` | `XGBRegressor` (RMSE `3.039 mm`, R² `0.9937`) | **RMSE 2.288 mm** · **R² 0.9964** | `models/best_irrigation_model.joblib` |
| **Plant Disease** | `ResNet18` (ONNX Runtime) | Stage-1 Head Warmup (`92.03%` val acc) | **99.23%** Test Acc · **F1 0.9898** (38 classes) | `models/resnet18_plantvillage_best.onnx` |

> **ONNX Optimization:** The fine-tuned PyTorch `ResNet18` checkpoint (`resnet18_plantvillage_best.pth`) was exported to `resnet18_plantvillage_best.onnx` with `resnet18_metadata.json` (`max_diff = 4.77e-06`), eliminating `torch`/`torchvision` runtime overhead and keeping container and serverless bundles lightweight.

---

## Tech Stack

- **Backend & Inference:** FastAPI, Uvicorn, Pydantic, `scikit-learn`, `onnxruntime`, `numpy`, `Pillow`, `joblib`
- **Frontend:** Responsive HTML/Tailwind/JS dashboard (`index.html`) with live `/api/health` monitoring and a **Live Cloud Inference Log**
- **Containerization & Cloud:** Docker (`python:3.12-slim`), AWS ECR, AWS EC2 (Amazon Linux 2023), Vercel-compatible serverless configuration

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the Smart Farm Advisor web dashboard (`index.html`) |
| `GET` | `/api/health` | Health check and loaded model metadata/metrics |
| `POST` | `/api/predict/crop` | Predicts top-3 suitable crops from NPK & climate inputs |
| `POST` | `/api/predict/irrigation` | Predicts irrigation requirement (`mm`) and schedule action |
| `POST` | `/api/predict/disease` | Classifies leaf disease image and returns IPM/pesticide guidance |

---

## Project Structure

```text
Smart-Farm-System/
├── app.py                     # FastAPI server & ModelRegistry (ONNX + scikit-learn)
├── index.html                 # Interactive dashboard UI & live inference audit log
├── requirements.txt           # Slim production dependencies
├── Dockerfile                 # Container definition (python:3.12-slim, port 8000 / $PORT)
├── AWS_DEPLOYMENT.md          # AWS ECR / App Runner / EC2 deployment guide
├── vercel.json                # Vercel routing & security headers
├── .vercelignore              # Excludes non-serverless artifacts for <500 MB bundle
├── .dockerignore
└── models/
    ├── best_crop_model.joblib
    ├── best_irrigation_model.joblib
    ├── resnet18_plantvillage_best.onnx
    ├── resnet18_metadata.json
    ├── crop_model_comparison.json
    ├── irrigation_model_comparison.json
    └── resnet18_metrics.json
```

---

## Running Locally

### Option 1: Python
```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000` in your browser.

### Option 2: Docker
```bash
docker build -t smart-farm-advisor .
docker run -d -p 8000:8000 --name smart-farm-advisor smart-farm-advisor
```
Open `http://localhost:8000` (health check at `http://localhost:8000/api/health`).

---

## Cloud Deployment

- **AWS ECR + EC2 / App Runner:** See [AWS_DEPLOYMENT.md](./AWS_DEPLOYMENT.md) for container registry push and EC2/App Runner setup instructions.
- **Vercel:** Configured with ONNX Runtime (`requirements.txt`) and `.vercelignore` to stay within Vercel's 500 MB Python Serverless Function limit.
