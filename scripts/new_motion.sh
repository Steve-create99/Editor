#!/usr/bin/env bash
# New HyperFrames project.  Usage: scripts/new_motion.sh <name> [--video f.mp4] [--resolution portrait]
cd "$(dirname "$0")/../motion" && npx hyperframes init "$@" --non-interactive && echo "Render: cd motion/$1 && npx hyperframes render -o ../../exports/$1.mp4"
