# syntax=docker/dockerfile:1

# --- stage: static web UI ---
FROM node:22-bookworm-slim AS web
WORKDIR /web
COPY apps/web/package.json apps/web/package-lock.json ./
RUN npm ci
COPY apps/web/ ./
RUN npm run build

# --- stage: Python API (+ ffmpeg) ---
FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY docs ./docs
COPY examples ./examples

RUN pip install --no-cache-dir -e '.[all]'

COPY --from=web /web/out ./apps/web/out

ENV LISAN_API__HOST=0.0.0.0 \
    LISAN_API__PORT=8000 \
    LISAN_STORAGE__DATA_DIR=/data \
    PYTHONUNBUFFERED=1

VOLUME ["/data"]
EXPOSE 8000

CMD ["lisan", "serve", "--host", "0.0.0.0", "--port", "8000"]
