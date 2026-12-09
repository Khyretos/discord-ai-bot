# syntax=docker/dockerfile:1
# Loquendo AI Discord bot. Hardened: non-root, read-only root, no extra tools.
ARG PYTHON_IMAGE=python:3.15-slim-bookworm@sha256:703fe652e2a2e47adbeaad9e7513221004a80f013c7c2e01a5ddccf2854c43cc

FROM ${PYTHON_IMAGE} AS build
ARG WITH_ML=0
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src
COPY requirements.txt requirements-ml.txt ./
RUN python -m venv /venv \
 && /venv/bin/pip install -r requirements.txt \
 && if [ "$WITH_ML" = "1" ]; then /venv/bin/pip install -r requirements-ml.txt; fi
# tiktoken downloads its encoding on first use; fetch it now (runtime is read-only)
ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken
RUN /venv/bin/python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

FROM ${PYTHON_IMAGE}
RUN useradd --uid 10001 --user-group --no-create-home --shell /usr/sbin/nologin bot \
 && mkdir -p /data && chown 10001:10001 /data
COPY --from=build /venv /venv
COPY --from=build /opt/tiktoken /opt/tiktoken
COPY scripts/*.py /app/
ENV PATH=/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken \
    HOME=/tmp \
    LOG_TO_FILE=false \
    HEARTBEAT_FILE=/tmp/heartbeat \
    CONVERSATION_DB_PATH=/data/conversations.db \
    CHROMA_PERSIST_DIR=/data/chroma \
    MEMORY_PERSIST_DIR=/data/memory \
    DOCS_DIR=/data/docs
WORKDIR /app
USER 10001:10001
VOLUME ["/data"]
HEALTHCHECK --interval=60s --timeout=5s --start-period=90s --retries=3 \
  CMD ["python", "-c", "import os,sys,time; p='/tmp/heartbeat'; sys.exit(0 if os.path.exists(p) and time.time()-os.path.getmtime(p) < 120 else 1)"]
CMD ["python", "bot.py"]
