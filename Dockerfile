FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System dependencies: ffmpeg + Deno (required by yt-dlp-ejs for YouTube extraction)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      ffmpeg \
      unzip && \
    rm -rf /var/lib/apt/lists/*

# Multi-arch Deno binary (supports linux/amd64 and linux/arm64 / Oracle Free ARM)
RUN arch="$(uname -m)" && \
    case "$arch" in \
      x86_64) deno_arch="x86_64-unknown-linux-gnu" ;; \
      aarch64|arm64) deno_arch="aarch64-unknown-linux-gnu" ;; \
      *) echo "Unsupported architecture: $arch" >&2; exit 1 ;; \
    esac && \
    curl -fsSL "https://github.com/denoland/deno/releases/latest/download/deno-${deno_arch}.zip" -o /tmp/deno.zip && \
    unzip -q /tmp/deno.zip -d /usr/local/bin && \
    rm -f /tmp/deno.zip && \
    chmod +x /usr/local/bin/deno

# Claude Code, for the double-check before alerts (signs in with CLAUDE_CODE_OAUTH_TOKEN)
ENV PATH="/root/.local/bin:${PATH}" \
    DISABLE_AUTOUPDATER=1
RUN curl -fsSL https://claude.ai/install.sh -o /tmp/claude-install.sh && \
    bash /tmp/claude-install.sh stable && \
    rm -f /tmp/claude-install.sh && \
    claude --version

COPY requirements-base.txt requirements.txt ./
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

COPY app/ ./app/
COPY tools/ ./tools/
COPY config.yaml entrypoint.sh ./
RUN chmod +x /app/entrypoint.sh && mkdir -p /app/data /app/cookies

ENTRYPOINT ["/app/entrypoint.sh"]
