FROM ghcr.io/square-zero-labs/wan2gp:docker
WORKDIR /app
RUN /opt/wan2gp-venv/bin/pip install --no-cache-dir runpod boto3 "mcp>=1.28,<2"
COPY handler.py /app/handler.py
ENV WANGP_ROOT=/runpod-volume/Wan2GP
CMD ["/opt/wan2gp-venv/bin/python3", "-u", "/app/handler.py"]
