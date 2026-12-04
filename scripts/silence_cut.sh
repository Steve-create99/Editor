#!/usr/bin/env bash
# List silent gaps for jump cuts.  Usage: scripts/silence_cut.sh <media> [noise_dB=-35] [min_sec=0.6]
ffmpeg -hide_banner -i "$1" -af "silencedetect=noise=${2:--35}dB:d=${3:-0.6}" -f null - 2>&1 | grep -E "silence_(start|end)"
