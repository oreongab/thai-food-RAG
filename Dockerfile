FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_DOWNLOAD_TIMEOUT=180

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# .dockerignore keeps credentials and the host model cache out of the image.
COPY . /app

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -c docker/constraints.txt \
        -e ".[local,web]" \
        "torch==2.15.0+cpu" \
        "onnxruntime==1.32.0" \
        "qdrant-client==1.20.0" \
    && python docker/mark_runtime_manifest.py \
    && useradd --create-home --uid 10001 appuser

RUN mkdir -p /home/appuser/pythainlp-data \
    && chown appuser:appuser /home/appuser/pythainlp-data

USER appuser

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "food_rag.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
