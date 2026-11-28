# Deploying Smart Farm Advisor to AWS (MLOps Cloud Demo)

This project packages all three trained models—**Crop Suitability (`RandomForestClassifier`)**, **Smart Irrigation Scheduling (`RandomForestRegressor`)**, and **Plant Disease + Pesticide Advisor (`ResNet18`)**—into a single FastAPI + UI container.

## Option 1: AWS App Runner (Recommended — Easiest HTTPS URL)
1. **Push container image to Amazon ECR:**
   ```bash
   aws ecr create-repository --repository-name smart-farm-advisor --region ap-south-1
   aws ecr get-login-password --region ap-south-1 | docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com
   docker build -t smart-farm-advisor .
   docker tag smart-farm-advisor:latest <ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com/smart-farm-advisor:latest
   docker push <ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com/smart-farm-advisor:latest
   ```
2. **Create App Runner Service:**
   - Source: **Container registry -> Amazon ECR** (`smart-farm-advisor:latest`)
   - Port: `8000`
   - Instance size: **2 vCPU / 4 GB RAM** (recommended for PyTorch + scikit-learn)
   - Health check path: `/api/health`
3. Open the generated `https://<id>.ap-south-1.awsapprunner.com` URL.

## Option 2: AWS EC2 (Ubuntu + Docker)
1. Launch an EC2 `t3.medium` (4 GB RAM) with inbound TCP port `8000` (or `80` mapped to `8000`) open.
2. SSH into the instance, install Docker, clone the repo (with the trained `.joblib` and `.pth` artifacts), and run:
   ```bash
   docker build -t smart-farm-advisor .
   docker run -d -p 80:8000 --name smart-farm-advisor smart-farm-advisor
   ```
3. Visit `http://<EC2_PUBLIC_IP>` in your browser.
