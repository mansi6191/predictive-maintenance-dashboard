FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pdm ./pdm

# non-root user; /models and /data are the mount points for the named volumes
RUN useradd --create-home app && mkdir -p /models /data && chown app:app /models /data
USER app

ENV MODEL_PATH=/models/model.joblib \
    ALERTS_LOG=/data/alerts.jsonl

# every service uses this image and sets its own command in docker-compose.yml
CMD ["uvicorn", "pdm.api:app", "--host", "0.0.0.0", "--port", "8000"]
