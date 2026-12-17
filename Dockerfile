FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    IMAGE_SIZE=64

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install the CPU-only framework build for a smaller, portable service image.
RUN python -m pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision

# The prediction service doesn't need the training/evaluation dependencies.
RUN python -m pip install --no-cache-dir \
    fastapi \
    numpy \
    pillow \
    python-multipart \
    uvicorn

COPY --chown=10001:10001 api /app/api
COPY --chown=10001:10001 src /app/src
COPY --chown=10001:10001 models/resnet18_pneumoniamnist_64.pt /app/models/resnet18_pneumoniamnist_64.pt
COPY --chown=10001:10001 models/resnet18_pneumoniamnist_64.json /app/models/resnet18_pneumoniamnist_64.json

RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
