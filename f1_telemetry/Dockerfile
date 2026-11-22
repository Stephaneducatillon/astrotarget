# Image unique pour Hugging Face Spaces (SDK Docker), Render, Cloud Run ou une VM.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    DATA_DIR=/data/parquet \
    FASTF1_CACHE_DIR=/data/fastf1_cache \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN useradd -m -u 1000 user && mkdir -p /data && chown -R user /data /app
USER user

EXPOSE 7860
# 1 worker : les sessions chargées restent en mémoire ; threads pour les requêtes simultanées.
CMD gunicorn app:server --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 300
