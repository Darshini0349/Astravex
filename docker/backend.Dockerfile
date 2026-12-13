# syntax=docker/dockerfile:1.7
# SW-5 API: FastAPI serving the deployed model package. The ESA data and the model packages are mounted at run time
# (see docker-compose.yml), never baked into the image.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app

# LightGBM needs the OpenMP runtime
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY docker/requirements-api.txt /tmp/requirements-api.txt
RUN pip install -r /tmp/requirements-api.txt

# The source tree runs in place, so ml.config.REPO_ROOT is /app and data/, ml/saved_models/ are the mount points.
COPY configs ./configs
COPY ml ./ml
COPY orbital_engine ./orbital_engine
COPY backend ./backend

RUN useradd --create-home --uid 10001 sw5 \
 && mkdir -p data/app ml/saved_models cache/live \
 && chown -R sw5:sw5 data cache
USER sw5

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD ["python", "-c", "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).status != 200)"]
CMD ["uvicorn", "backend.app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
