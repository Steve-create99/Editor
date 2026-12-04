#!/usr/bin/env bash
# Download best-quality MP4 + auto subs into downloads/.  Usage: scripts/download.sh <url> [yt-dlp args]
# YouTube/Vimeo block cloud servers: export your browser cookies to cookies.txt in this folder (never committed).
cd "$(dirname "$0")/.." && c=(); [ -f cookies.txt ] && c=(--cookies cookies.txt)
.venv/bin/yt-dlp "${c[@]}" --js-runtimes node -f "bv*+ba/b" --merge-output-format mp4 \
  -o "downloads/%(title).80s [%(id)s].%(ext)s" --write-auto-subs --sub-langs "en.*" --convert-subs srt "$@"
