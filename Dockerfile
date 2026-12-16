# Use an official Python runtime as a parent image
FROM python:3.12-slim AS base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1
ENV PYTHONPATH=/app

# Set work directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install the package and its dependencies (pyproject.toml is the single source)
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
# CPU-only PyTorch keeps the image several GB smaller; override for GPU builds
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir "torch<2.16" --index-url ${TORCH_INDEX_URL} \
    && pip install --no-cache-dir .

# Copy the rest of the project (configs, simulations, scripts)
COPY . .

# Create necessary directories and run as an unprivileged user
RUN mkdir -p /app/logs /app/data /app/models \
    && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin dos \
    && chown -R 10001:10001 /app/logs /app/data /app/models
USER 10001

# Expose the port the app runs on
EXPOSE 8000

# Command to run the application
CMD ["uvicorn", "dos_sentinel.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

# Demo image (`docker compose up demo`): the same app plus a model trained on simulated
# incidents at build time. Takes a minute or two on a laptop CPU, and is cached afterwards.
FROM base AS demo
RUN python scripts/train_analyzer.py --out models/anomaly_detection.pt

# The default image ships without weights; keep it last so it stays the default target
FROM base AS app
