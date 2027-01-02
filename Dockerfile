FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_DIR=/app/data/fastembed_cache \
    CHROMA_DB_PATH=/app/data/chroma_db

WORKDIR /app

RUN useradd --create-home --shell /bin/bash appuser

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN apt-get update \
    && apt-get install -y --no-install-recommends postgresql-client redis-tools \
    && rm -rf /var/lib/apt/lists/*

COPY config/ config/
COPY prompts/ prompts/
COPY data/runbooks/ data/runbooks/
COPY data/runbooks_annotated/ data/runbooks_annotated/
COPY data/jev_models/ data/jev_models/
COPY data/event_logs/ data/event_logs/
COPY scripts/ scripts/
COPY src/ src/

RUN mkdir -p /app/data/chroma_db /app/data/fastembed_cache && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
