# Real base image confirmed from the RunPod template metadata - a prebuilt,
# publicly pullable image with Wan2GP + all compiled deps (SageAttention 2.2,
# Triton, ONNX GPU, etc.) already baked in. No source compilation needed.
FROM ghcr.io/square-zero-labs/wan2gp:docker

WORKDIR /app

# The venv already has mcp installed (confirmed working) - just add the
# serverless SDK and an uploader. Installing into the SAME venv the Pod
# uses, not system python, since handler.py's imports need it.
RUN /opt/wan2gp-venv/bin/pip install --no-cache-dir runpod boto3

COPY handler.py /app/handler.py

# Serverless mounts network volumes at /runpod-volume (your Pod mounts the
# same volume at /workspace via a custom mfs mount - different path, same
# data). handler.py auto-detects both, but pin it explicitly to be safe:
ENV WANGP_ROOT=/runpod-volume/Wan2GP

# Must run with the venv's python, not system python3, or imports fail.
CMD ["/opt/wan2gp-venv/bin/python3", "-u", "/app/handler.py"]
