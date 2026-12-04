#!/usr/bin/env bash
# Burn an .srt into a video.  Usage: scripts/burn_subs.sh <video> <subs.srt> [out.mp4]
set -e; out="${3:-exports/$(basename "${1%.*}")_subbed.mp4}"
ffmpeg -y -i "$1" -vf "subtitles='$2':force_style='FontName=DejaVu Sans,FontSize=22,Outline=2,MarginV=40'" -c:a copy "$out" && echo "-> $out"
