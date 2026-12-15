"""Build the synced soundtrack: song placed at OFFSET, extended past its abrupt end with a beat-matched loop,
intro envelope (quiet 0-1 s, full by 2 s), fade-out at the end, -14 LUFS."""
import subprocess, sys, numpy as np
SONG = sys.argv[1] if len(sys.argv) > 1 else "song.wav"
SR = 48000
OFFSET = float(sys.argv[2]) if len(sys.argv) > 2 else 0.40        # video_time = song_time + OFFSET  (found by cross-correlating with the clip's own audio)
SONG_END = 14.70     # music stops abruptly here in the supplied file
JUMP = 6.05          # beat-matched jump back (3 bars) used to continue the song
VIDEO_LEN = float(sys.argv[3]) if len(sys.argv) > 3 else 17.10
XF = 0.04            # crossfade at the loop seam

raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", SONG, "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True).stdout
song = np.frombuffer(raw, np.float32).reshape(-1, 2).copy()

need = VIDEO_LEN - OFFSET + 0.2                     # song seconds needed
a = song[: int(SONG_END * SR)]
ext_start = SONG_END - JUMP
b = song[int((ext_start - XF) * SR): int((ext_start - XF + (need - SONG_END) + XF + 0.1) * SR)]
n = int(XF * SR); r = np.linspace(0, np.pi / 2, n)[:, None]
seam = a[-n:] * np.cos(r) + b[:n] * np.sin(r)       # equal-power crossfade
track = np.concatenate([a[:-n], seam, b[n:]])
if len(song) / SR >= need:                          # full song supplied: no loop needed
    track = song[: int(need * SR)]

out = np.zeros((int(VIDEO_LEN * SR), 2), np.float32)
s0 = int(OFFSET * SR); m = min(len(out) - s0, len(track)); out[s0:s0 + m] = track[:m]

t = np.arange(len(out)) / SR
env = np.ones_like(t)
p1 = t < 1.0; env[p1] = 0.28 * (t[p1] / 1.0) ** 1.5                       # 0-1 s: creeps in, low
p2 = (t >= 1.0) & (t < 2.0); x = (t[p2] - 1.0); env[p2] = 0.28 + 0.72 * (x ** 2 * (3 - 2 * x))  # 1-2 s: rises to full
fo = t > VIDEO_LEN - 0.8; env[fo] *= np.cos((t[fo] - (VIDEO_LEN - 0.8)) / 0.8 * np.pi / 2) ** 2  # soft fade-out
out *= env[:, None]
out.astype(np.float32).tofile("track_raw.f32")
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "track_raw.f32",
                "-af", "loudnorm=I=-14:TP=-1.0:LRA=11:linear=true", "-ar", str(SR), "soundtrack.wav"], check=True)
print("no loop (full song)" if len(song) / SR >= need else f"loop seam at video time {OFFSET + SONG_END:.2f}s", "-> soundtrack.wav")
