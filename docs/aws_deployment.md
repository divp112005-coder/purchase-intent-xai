# AWS Deployment Guide (ECR + ECS Fargate / EC2)

This project ships with production Dockerfiles for both the FastAPI scoring service (`docker/Dockerfile.api`) and the Streamlit dashboard (`docker/Dockerfile.dashboard`).

## 1. Architecture & Ports
- **API Service (`api`):** Port `8000`, readiness health check `GET /health`.
- **Dashboard Service (`dashboard`):** Port `8501`, connects to the API via `API_URL`.

## 2. Build & Push Images to Amazon ECR
```bash
export AWS_REGION=us-east-1
export AWS_ACCOUNT_ID=<your-account-id>
export ECR_REGISTRY=${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com

# Authenticate Docker to ECR
aws ecr get-login-password --region ${AWS_REGION} | docker login --username AWS --password-stdin ${ECR_REGISTRY}

# Create repositories (first time only)
aws ecr create-repository --repository-name purchase-intent-api --region ${AWS_REGION}
aws ecr create-repository --repository-name purchase-intent-dashboard --region ${AWS_REGION}

# Build and push API image
docker build -f docker/Dockerfile.api -t ${ECR_REGISTRY}/purchase-intent-api:latest .
docker push ${ECR_REGISTRY}/purchase-intent-api:latest

# Build and push Dashboard image
docker build -f docker/Dockerfile.dashboard -t ${ECR_REGISTRY}/purchase-intent-dashboard:latest .
docker push ${ECR_REGISTRY}/purchase-intent-dashboard:latest
```

## 3. ECS Fargate / EC2 Configuration
- **Task / Container Environment Variables:**
  - `api`: `LOG_LEVEL=INFO`, `PORT=8000`, `MODEL_PATH=models/best_pipeline.joblib`
  - `dashboard`: `API_URL=http://<internal-api-alb-or-service-dns>:8000`, `LOG_LEVEL=INFO`
- **ALB / Target Group Health Check (API):**
  - Path: `/health`
  - Port: `8000`
  - Expected HTTP status: `200`
- **EC2 Quick Option:** Install Docker + Docker Compose on an EC2 instance, clone the repo, and run:
  ```bash
  docker compose -f docker/docker-compose.yml up -d --build
  ```
