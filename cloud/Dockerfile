# SafeSight cloud: API + dashboard (and the worker, with a different command).
# Build from the repository root:  docker build -f cloud/Dockerfile -t safesight-cloud .

FROM node:22-alpine AS web
WORKDIR /web
COPY cloud/web/package.json cloud/web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY cloud/web/ ./
RUN npm run build

FROM python:3.12-slim
# ffmpeg makes uploaded clips playable in browsers (H.264)
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10001 safesight
WORKDIR /app
COPY cloud/pyproject.toml cloud/README.md ./
COPY cloud/safesight_cloud ./safesight_cloud
RUN pip install --no-cache-dir ".[postgres,s3]"
COPY --from=web /web/dist ./web/dist
ENV SAFESIGHT_STORAGE_DIR=/data/media \
    PYTHONUNBUFFERED=1
RUN mkdir -p /data/media && chown -R safesight /data
USER safesight
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/api/v1/health').status==200 else 1)"
CMD ["safesight-cloud", "serve", "--host", "0.0.0.0", "--port", "8000"]
