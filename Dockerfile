# Each public target has the same name as its image tag.
# Use docker build --target gigaam-v4 . or omit --target for whisper-cpu.
FROM ghcr.io/astral-sh/uv:python3.13-bookworm AS build
WORKDIR /app

# Fail explicitly instead of building the default CPU image for old commands.
ARG VARIANT
RUN test -z "$VARIANT" || { echo "Use --target instead of --build-arg VARIANT (see README.md)" >&2; exit 1; }

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

FROM build AS build-whisper-cpu
RUN uv sync --frozen --no-dev --no-editable

FROM build AS build-whisper
RUN uv sync --frozen --no-dev --no-editable --extra gpu

FROM build AS build-gigaam-cpu
RUN uv sync --frozen --no-dev --no-editable --extra gigaam-cpu

FROM build AS build-gigaam
RUN uv sync --frozen --no-dev --no-editable --extra gigaam

FROM python:3.13-slim-bookworm AS base
WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 asr \
    && useradd --uid 1000 --gid asr --create-home asr \
    && install -d -o asr -g asr /app/logs /home/asr/.cache /home/asr/.cache/huggingface /home/asr/.cache/gigaam

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:${PATH}" \
    PORT=3373

USER asr
EXPOSE 3373
CMD ["asr-api"]

FROM base AS whisper
COPY --from=build-whisper /app/.venv /app/.venv
ENV ENGINE=whisper \
    LD_LIBRARY_PATH="/app/.venv/lib/python3.13/site-packages/nvidia/cudnn/lib:/app/.venv/lib/python3.13/site-packages/nvidia/cublas/lib:/app/.venv/lib/python3.13/site-packages/nvidia/cuda_nvrtc/lib"

# Both models use the same torch dependencies. Only the default weights differ.
FROM base AS gigaam-v3
COPY --from=build-gigaam /app/.venv /app/.venv
ENV ENGINE=gigaam GIGAAM_MODEL=v3_e2e_rnnt

FROM gigaam-v3 AS gigaam-v4
ENV GIGAAM_MODEL=v4_rnnt

FROM base AS gigaam-v3-cpu
COPY --from=build-gigaam-cpu /app/.venv /app/.venv
ENV ENGINE=gigaam GIGAAM_MODEL=v3_e2e_rnnt

FROM gigaam-v3-cpu AS gigaam-v4-cpu
ENV GIGAAM_MODEL=v4_rnnt

FROM base AS whisper-cpu
COPY --from=build-whisper-cpu /app/.venv /app/.venv
ENV ENGINE=whisper
