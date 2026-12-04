#!/bin/bash
# Rebuild the Editor video-editing studio (whisper, yt-dlp, hyperframes, ffmpeg tools)
E="${EDITOR_DIR:-/home/user/Editor}"; mkdir -p "$E" && cd "$E" || exit 0
mkdir -p input downloads transcripts projects motion exports scripts assets/{music,sfx,fonts,images}
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/pip install -q -U pip openai-whisper faster-whisper "yt-dlp[default]" moviepy pydub ffmpeg-python opencv-python-headless scenedetect pillow numpy srt "av<16" || true
[ -f package.json ] || { npm init -y >/dev/null; npm install -s hyperframes || true; }
[ -d motion/starter ] || (cd motion && npx hyperframes init starter --example=blank --non-interactive --skip-skills >/dev/null 2>&1) || true
cat > scripts/transcribe.py <<'EOF'
#!/usr/bin/env python3
"""Transcribe with faster-whisper -> .srt .vtt .txt .words.json
Usage: python scripts/transcribe.py <media> [--model small] [--language en] [--out transcripts]"""
import argparse, json, os, pathlib
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from faster_whisper import WhisperModel
def ts(t, sep=","):
    h, r = divmod(t, 3600); m, s = divmod(r, 60)
    return f"{int(h):02}:{int(m):02}:{int(s):02}{sep}{int((s % 1) * 1000):03}"
p = argparse.ArgumentParser(); p.add_argument("media"); p.add_argument("--model", default="small")
p.add_argument("--language", default=None); p.add_argument("--out", default="transcripts"); a = p.parse_args()
m = WhisperModel(a.model, device="cpu", compute_type="int8")
segs, info = m.transcribe(a.media, language=a.language, word_timestamps=True, vad_filter=True); segs = list(segs)
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True); stem = out / pathlib.Path(a.media).stem
open(f"{stem}.srt", "w").write("".join(f"{i}\n{ts(s.start)} --> {ts(s.end)}\n{s.text.strip()}\n\n" for i, s in enumerate(segs, 1)))
open(f"{stem}.vtt", "w").write("WEBVTT\n\n" + "".join(f"{ts(s.start,'.')} --> {ts(s.end,'.')}\n{s.text.strip()}\n\n" for s in segs))
open(f"{stem}.txt", "w").write("\n".join(s.text.strip() for s in segs) + "\n")
json.dump({"language": info.language, "segments": [{"start": s.start, "end": s.end, "text": s.text.strip(),
  "words": [{"word": w.word.strip(), "start": w.start, "end": w.end} for w in (s.words or [])]} for s in segs]},
  open(f"{stem}.words.json", "w"), indent=1)
print(f"language={info.language} segments={len(segs)} -> {stem}.{{srt,vtt,txt,words.json}}")
EOF
cat > scripts/download.sh <<'EOF'
#!/usr/bin/env bash
# Download best-quality MP4 + auto subs into downloads/.  Usage: scripts/download.sh <url> [yt-dlp args]
# YouTube/Vimeo block cloud servers: export your browser cookies to cookies.txt in this folder (never committed).
cd "$(dirname "$0")/.." && c=(); [ -f cookies.txt ] && c=(--cookies cookies.txt)
.venv/bin/yt-dlp "${c[@]}" --js-runtimes node -f "bv*+ba/b" --merge-output-format mp4 \
  -o "downloads/%(title).80s [%(id)s].%(ext)s" --write-auto-subs --sub-langs "en.*" --convert-subs srt "$@"
EOF
cat > scripts/burn_subs.sh <<'EOF'
#!/usr/bin/env bash
# Burn an .srt into a video.  Usage: scripts/burn_subs.sh <video> <subs.srt> [out.mp4]
set -e; out="${3:-exports/$(basename "${1%.*}")_subbed.mp4}"
ffmpeg -y -i "$1" -vf "subtitles='$2':force_style='FontName=DejaVu Sans,FontSize=22,Outline=2,MarginV=40'" -c:a copy "$out" && echo "-> $out"
EOF
cat > scripts/scenes.sh <<'EOF'
#!/usr/bin/env bash
# Detect cuts and split into clips.  Usage: scripts/scenes.sh <video>
cd "$(dirname "$0")/.." && n=$(basename "${1%.*}") && mkdir -p "projects/$n/scenes" && \
.venv/bin/scenedetect -i "$1" -o "projects/$n/scenes" detect-adaptive list-scenes split-video
EOF
cat > scripts/silence_cut.sh <<'EOF'
#!/usr/bin/env bash
# List silent gaps for jump cuts.  Usage: scripts/silence_cut.sh <media> [noise_dB=-35] [min_sec=0.6]
ffmpeg -hide_banner -i "$1" -af "silencedetect=noise=${2:--35}dB:d=${3:-0.6}" -f null - 2>&1 | grep -E "silence_(start|end)"
EOF
cat > scripts/new_motion.sh <<'EOF'
#!/usr/bin/env bash
# New HyperFrames project.  Usage: scripts/new_motion.sh <name> [--video f.mp4] [--resolution portrait]
cd "$(dirname "$0")/../motion" && npx hyperframes init "$@" --non-interactive && echo "Render: cd motion/$1 && npx hyperframes render -o ../../exports/$1.mp4"
EOF
chmod +x scripts/*
[ -f README.md ] || printf '%s\n' "# Editor - Video Editing Studio" "Folders: input downloads transcripts projects motion assets exports scripts" \
 "Tools: ffmpeg, openai-whisper, faster-whisper, yt-dlp, hyperframes (npx), moviepy, scenedetect, opencv, pydub" \
 "Activate: source .venv/bin/activate" "Scripts: download.sh, transcribe.py, burn_subs.sh, scenes.sh, silence_cut.sh, new_motion.sh" > README.md
exit 0
