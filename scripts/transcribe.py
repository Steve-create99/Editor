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
