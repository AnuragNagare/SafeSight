# SafeSight edge (CPU). Build from the repository root:
#   docker build -f edge/Dockerfile -t safesight-edge .
# Run (configs and models mounted, outbox kept on the host):
#   docker run -d --restart unless-stopped --name safesight-edge \
#     -v $PWD/configs:/app/configs -v $PWD/models:/app/models -v $PWD/outbox:/app/outbox \
#     -e SAFESIGHT_API_KEY=ssk_... -p 127.0.0.1:9108:9108 safesight-edge
# For NVIDIA GPUs build on an image with CUDA and install onnxruntime-gpu (docs/deploy-edge.md).

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10001 safesight
WORKDIR /app
COPY edge/pyproject.toml edge/README.md ./edge/
COPY edge/safesight_edge ./edge/safesight_edge
RUN pip install --no-cache-dir "./edge[onnx]"
COPY scripts ./scripts
RUN mkdir -p /app/outbox /app/models /app/configs && chown -R safesight /app
USER safesight
ENV PYTHONUNBUFFERED=1
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import json,sys; d=json.load(open('/app/outbox/_status.json')); sys.exit(0 if d['ok'] else 1)"
CMD ["safesight-edge", "site", "--config", "/app/configs/site.yaml"]
