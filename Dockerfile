FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FIELDGAMMA_RUN_DIR=/app/artifacts/models/fieldgamma-v1 \
    PORT=8000

WORKDIR /app

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir uv && uv pip install --system .

COPY artifacts/models ./artifacts/models

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"

CMD ["sh", "-c", "uvicorn fieldgamma.api:app --host 0.0.0.0 --port ${PORT}"]
