FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY requirements-server.txt ./
RUN pip install --no-cache-dir -r requirements-server.txt
COPY evolvelab ./evolvelab
COPY frontend ./frontend
COPY knowledge ./knowledge
COPY data/manifest.json ./data/manifest.json
COPY outputs ./outputs
# Rebuild partitions and models from the hash-verified source. No untrusted joblib uploads.
RUN python -m evolvelab.cli prepare && python -m evolvelab.cli train \
    && useradd --create-home --uid 10001 evolvelab \
    && chown -R evolvelab:evolvelab /app
USER evolvelab
ENV HOST=0.0.0.0 PORT=8000 EVOLVE_REQUIRE_AUTH=1
EXPOSE 8000
CMD ["python", "-m", "evolvelab.cli", "serve"]
