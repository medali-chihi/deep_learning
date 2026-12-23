# syntax=docker/dockerfile:1
# Images du service (T6) : construction multi-étapes, dépendances figées, exécution sans root.
#   docker build -f docker/Dockerfile --target api     -t projet7-api .
#   docker build -f docker/Dockerfile --target monitor -t projet7-monitor .
# L'API n'embarque ni PyTorch ni le modèle : le modèle ONNX est téléchargé au démarrage depuis le registre MLflow.
ARG PYTHON_IMAGE=python:3.9-slim-bookworm

# ---------------------------------------------------------------- étapes de construction (dépendances)
FROM ${PYTHON_IMAGE} AS deps-api
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY docker/requirements-api.txt /tmp/requirements.txt
RUN python -m venv /opt/venv && /opt/venv/bin/pip install -r /tmp/requirements.txt \
    && find /opt/venv -name "__pycache__" -type d -prune -exec rm -rf {} + \
    && find /opt/venv -path "*/tests/*" -name "*.py" -delete

FROM ${PYTHON_IMAGE} AS deps-monitor
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY docker/requirements-monitor.txt /tmp/requirements.txt
RUN python -m venv /opt/venv && /opt/venv/bin/pip install -r /tmp/requirements.txt \
    && find /opt/venv -name "__pycache__" -type d -prune -exec rm -rf {} + \
    && find /opt/venv -path "*/tests/*" -name "*.py" -delete

# ---------------------------------------------------------------- base d'exécution commune
FROM ${PYTHON_IMAGE} AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app PATH=/opt/venv/bin:$PATH \
    CONFIG_PATH=/app/configs/params.yaml PREDICTION_LOG=/data/logs/predictions.jsonl \
    MODEL_CACHE_DIR=/tmp/models MPLCONFIGDIR=/tmp/mpl
RUN useradd --create-home --uid 10001 app && mkdir -p /data/logs /data/reports && chown -R app:app /data
WORKDIR /app
# Code partagé avec le pipeline d'entraînement (même prétraitement à l'inférence)
COPY src/__init__.py src/common.py src/
COPY src/preprocessing/ src/preprocessing/
COPY src/alignment/ src/alignment/
COPY src/serving/ src/serving/
COPY configs/params.yaml configs/params.yaml

# ---------------------------------------------------------------- API d'inférence
FROM runtime AS api
COPY --from=deps-api /opt/venv /opt/venv
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
# --no-access-log : le journal d'accès d'uvicorn contiendrait l'adresse IP du client (donnée personnelle)
CMD ["uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]

# ---------------------------------------------------------------- service de monitoring (dérive)
FROM runtime AS monitor
COPY --from=deps-monitor /opt/venv /opt/venv
COPY src/monitoring/__init__.py src/monitoring/drift.py src/monitoring/service.py src/monitoring/
USER app
EXPOSE 8001
CMD ["python", "-m", "src.monitoring.service"]
