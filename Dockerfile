FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# INSTALL_BGE=1 adds FlagEmbedding (PyTorch) for BGE-M3; the default image stays small.
ARG INSTALL_BGE=1
COPY requirements.txt requirements-bge.txt ./
RUN if [ "$INSTALL_BGE" = "1" ]; then pip install -r requirements-bge.txt; else pip install -r requirements.txt; fi

COPY src ./src
COPY data ./data

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "mrag.api:app", "--host", "0.0.0.0", "--port", "8000"]
