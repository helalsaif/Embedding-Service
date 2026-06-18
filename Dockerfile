FROM python:3.11-slim

# uv for fast, reproducible dependency installs.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Copy into the image rather than hardlink from the (separate) cache mount.
ENV UV_LINK_MODE=copy
# sentence-transformers / HF hub cache lives here; backed by a named volume at
# runtime so model weights survive restarts and aren't re-downloaded.
ENV HF_HOME=/cache/hf

# Dependency layer: only the manifest is copied first, so editing app code does
# NOT invalidate this (slow) layer that pulls torch/transformers/etc.
COPY pyproject.toml ./
RUN uv sync --no-dev --no-install-project

# Application layer: changes here reuse the cached dependency layer above.
COPY app ./app
COPY static ./static
COPY models.yaml ./
RUN uv sync --no-dev

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
