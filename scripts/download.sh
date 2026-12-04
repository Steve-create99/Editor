#!/usr/bin/env bash
# Download best-quality MP4 + auto subs into downloads/.  Usage: scripts/download.sh <url> [yt-dlp args]
cd "$(dirname "$0")/.." && .venv/bin/yt-dlp -f "bv*+ba/b" --merge-output-format mp4 -o "downloads/%(title).80s [%(id)s].%(ext)s" \
  --write-auto-subs --sub-langs "en.*" --convert-subs srt "$@"
