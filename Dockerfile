# Multi-stage Dockerfile for MLForge
# Stage 1: build deps — keeps final image lean
FROM python:3.11-slim AS builder

WORKDIR /build

# install build tools for packages that need compilation (lightgbm, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# Stage 2: runtime — just what we need to run
FROM python:3.11-slim AS runtime

WORKDIR /app

# libgomp needed at runtime for LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# copy installed packages from builder
COPY --from=builder /install /usr/local

# copy application code
COPY . .

# create directories that aren't in git
RUN mkdir -p models data

# non-root user for security — good practice even for internal tools
RUN useradd -m -u 1000 mlforge && chown -R mlforge:mlforge /app
USER mlforge

ENV PYTHONPATH=/app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

# default: run the API server
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
