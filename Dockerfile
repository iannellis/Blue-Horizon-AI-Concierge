FROM python:3.14-slim

# ── System packages ────────────────────────────────────────────────────────────
RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends git supervisor curl \
    && rm -rf /var/lib/apt/lists/*

# ── User setup (HuggingFace requires UID 1000) ────────────────────────────────
RUN useradd -m -u 1000 user

# supervisord.conf goes to /etc — must be copied as root before USER switch
COPY deploy/supervisord.conf /etc/supervisor/supervisord.conf
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /usr/local/bin/uv

USER user

ENV HOME=/home/user \
    PATH=/home/user/app/.venv/bin:/home/user/.local/bin:$PATH

WORKDIR $HOME/app

# ── Python dependencies ────────────────────────────────────────────────────────
# Copy the lockfile first so Docker can cache this layer independently of
# application code changes. --no-default-groups skips the MCP server's fastmcp.
COPY --chown=user pyproject.toml uv.lock ./
RUN uv sync --frozen --no-cache --no-install-project --no-default-groups \
    --group api --group ui

# ── Application code ───────────────────────────────────────────────────────────
COPY --chown=user blue_horizon/ ./blue_horizon/
COPY --chown=user ui/ ./ui/

# Make blue_horizon importable without installing it as a package.
ENV PYTHONPATH=/home/user/app

# ── Deployment configuration ───────────────────────────────────────────────────
COPY --chown=user deploy/.streamlit/ ./.streamlit/
COPY --chown=user deploy/generate_secrets.py ./deploy/generate_secrets.py

# HuggingFace Spaces exposes exactly one port.
HEALTHCHECK --interval=30s --timeout=3s --start-period=30s --retries=3 \
  CMD curl -fsS http://127.0.0.1:7860/ >/dev/null || exit 1
EXPOSE 7860

CMD ["/usr/bin/supervisord", "-n", "-c", "/etc/supervisor/supervisord.conf"]
