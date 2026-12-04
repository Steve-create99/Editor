#!/usr/bin/env bash
# Detect cuts and split into clips.  Usage: scripts/scenes.sh <video>
cd "$(dirname "$0")/.." && n=$(basename "${1%.*}") && mkdir -p "projects/$n/scenes" && \
.venv/bin/scenedetect -i "$1" -o "projects/$n/scenes" detect-adaptive list-scenes split-video
