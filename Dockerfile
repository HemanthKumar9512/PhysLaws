FROM python:3.11-slim

# OpenCV runtime libs
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
# CPU-only PyTorch: ~1.5 GB smaller image and less RAM than the default CUDA build
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
RUN mkdir -p runs/jobs && chown -R user:user runs

USER user
# Small-instance defaults; the host (e.g. Render) can override any of these.
ENV PORT=8000 THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    MPLBACKEND=Agg PYTHONUNBUFFERED=1 \
    PHYSLAW_MAX_UPLOAD_MB=50 PHYSLAW_MAX_EFFORT=quick
EXPOSE 8000
CMD ["sh", "-c", "python server.py --host 0.0.0.0 --port ${PORT} --threads ${THREADS} --no-browser"]
