FROM python:3.12-slim-bookworm

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
RUN mkdir -p scripts
COPY scripts/download_artifacts.py ./scripts/download_artifacts.py
COPY .env.example ./.env.example

ENV PYTHONUNBUFFERED=1 \
    ARTIFACTS_DIR=/app/artifacts \
    OUTPUTS_DIR=/app/outputs \
    APP_DATA_DIR=/app/app_data \
    DEVICE=cpu \
    HF_REPO=sakibalfahim/grocerywatch-artifacts

RUN mkdir -p /app/artifacts /app/outputs /app/app_data

EXPOSE 8000

# Download weights at runtime if volume empty (first start may take a while)
CMD ["bash", "-lc", "python scripts/download_artifacts.py && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
