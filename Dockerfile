# The weekly job: download, extract, predict, upload. See "Docker" in the README.

# --- Install the packages ---
FROM python:3.13-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.8.17 /uv /bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
WORKDIR /app

# Packages first, so changing the code doesn't reinstall them
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --no-install-project --no-cache

COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-default-groups --no-cache

# --- The image that runs ---
FROM python:3.13-slim
WORKDIR /app
COPY --from=build /app ./
COPY scripts ./scripts

# Run as a normal user, who can only write to the two folders the job fills
RUN useradd --uid 1000 --no-create-home app \
    && mkdir data workout-files \
    && chown app data workout-files
USER app

ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["python", "scripts/orchestrator.py"]
