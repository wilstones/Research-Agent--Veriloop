# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we deployed the system with Docker on Windows and reported the port and configuration problems fixed here.
# VeriLoop web service (CPU). The trained pilot verifier is baked in; larger models are mounted at /app/models.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.9.0" \
 && pip install -r requirements.txt \
 && pip install "transformers>=4.44,<6" sentencepiece  # lets a DeBERTa model trained on Colab run as tier 1

COPY research_agent ./research_agent
COPY veriloop ./veriloop
COPY verifier ./verifier
COPY training ./training
COPY evaluation ./evaluation
COPY scripts ./scripts
COPY tests ./tests
COPY models ./models
COPY data/vitaminc_lite ./data/vitaminc_lite
COPY pyproject.toml ./

RUN useradd --create-home app && mkdir -p /data && chown -R app /data /app
USER app

ENV PORT=8000 \
    DB_PATH=/data/research.db \
    PAGE_CACHE_DIR=/data/page_cache \
    VERDICT_CACHE=/data/verdict_cache.db \
    AUDIT_LOG=/data/audit.jsonl \
    TRACE_PATH=/data/traces/escalations.jsonl \
    LOCAL_VERIFIER=pilot \
    LOCAL_VERIFIER_PATH=/app/models/pilot \
    CASCADE_POLICY=/app/models/cascade_policy.json \
    LOCAL_POLICY=/app/models/local_policy.json \
    DEMO_DATA=/data/demo
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('PORT','8000'))"

# One process: jobs run as in-process async tasks with a concurrency limit; state is in SQLite on /data.
CMD ["sh", "-c", "uvicorn research_agent.api:app --host 0.0.0.0 --port ${PORT} --proxy-headers --timeout-keep-alive 75"]
