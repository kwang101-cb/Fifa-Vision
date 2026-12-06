# Build from the repository root (the folder containing 3-Modeling/ and 4-Model-Ops/):
#   docker build -f 4-Model-Ops/shot_goal_service/Dockerfile -t shot-goal .
#   docker run -p 7860:7860 shot-goal        then open http://localhost:7860
# (Google Drive copy: the source paths are "3. Modeling" and "4. Model Ops/shot_goal_service" instead.)
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# CPU-only torch keeps the image small
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY ["4-Model-Ops/shot_goal_service/requirements.txt", "/app/requirements.txt"]
RUN grep -viE '^(torch|torchvision)$' requirements.txt > req_rest.txt && pip install --no-cache-dir -r req_rest.txt

# Only the code the predictor imports from the modeling project
COPY ["3-Modeling/shot-classification/shots", "/app/modeling/shots"]
COPY ["3-Modeling/shot-classification/configs", "/app/modeling/configs"]
COPY ["3-Modeling/shot-classification/notebooks/00_extract_features.py", "/app/modeling/notebooks/00_extract_features.py"]
COPY ["4-Model-Ops/shot_goal_service", "/app/service"]

# Download the ImageNet EfficientNet-B0 weights at build time so the container starts offline
RUN python -c "from torchvision import models; models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)"

ENV SHOTS_PROJECT_DIR=/app/modeling GRADIO_SERVER_NAME=0.0.0.0
WORKDIR /app/service
EXPOSE 7860
CMD ["python", "app.py"]
