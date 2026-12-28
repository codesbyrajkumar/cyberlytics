FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/home/cyberlytics \
    PYTHONPATH=/app/src:/app

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements/ /app/requirements/

RUN python -m pip install \
    --index-url https://download.pytorch.org/whl/cpu \
    -r requirements/torch-cpu.txt

RUN python -m pip install \
    -c requirements/constraints.txt \
    -r requirements/runtime-pins.txt && \
    python -m pip check

RUN groupadd --gid 10001 cyberlytics && \
    useradd --uid 10001 --gid 10001 \
    --create-home cyberlytics && \
    mkdir -p /runtime && \
    chown -R 10001:10001 /runtime

COPY src/ /app/src/
COPY dashboard/ /app/dashboard/
COPY deploy/*.py /app/deploy/

USER 10001:10001

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
    CMD python -c "from urllib.request import urlopen; [urlopen(u, timeout=2).close() for u in ('http://127.0.0.1:8000/openapi.json','http://127.0.0.1:8501/')]"

CMD ["python", "/app/deploy/launch.py"]
