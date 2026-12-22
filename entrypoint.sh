#!/bin/sh
set -eu

if [ "${SKIP_YTDLP_UPDATE:-0}" != "1" ]; then
  echo "[entrypoint] Updating yt-dlp[default]..."
  if ! pip install --no-cache-dir -U "yt-dlp[default]"; then
    echo "[entrypoint] WARNING: yt-dlp update failed; continuing with installed version"
  fi
fi

echo "[entrypoint] deno=$(deno --version | head -n 1 || true) yt-dlp=$(yt-dlp --version || true)"
exec python -m app.main "$@"
