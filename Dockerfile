# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first for layer caching.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install ".[data,retrieval,cache,observability]"

EXPOSE 8000

# Default command runs the API. Override for workers/CLI.
CMD ["uvicorn", "ragplatform.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
