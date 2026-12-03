FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PLATE_SAMPLES_DIR=/app/samples \
    PLATE_DATA_DIR=/app/data

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY samples ./samples

RUN useradd --uid 10001 --create-home appuser \
    && mkdir -p /app/data/crops /app/data/crops/locks \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status==200 else 1)"

# One worker by default: SQLite + a shared on-disk render cache are safe for
# multiple workers too, but a single process keeps the demo simple.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
