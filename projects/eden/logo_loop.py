"""Seamless 4s loop of the Eden mark: slow turn, breathing, and one flip wave per loop.
The wave swaps the leaf colours and the 60deg turn maps the flower back onto itself, so frame N == frame 0.
usage: python logo_loop.py OUTDIR"""
import sys, os, math, subprocess, numpy as np, cairo
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flower import draw_flower, wave, wave_push, NAVY
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
S, FPS, L = 1024, 60, 4.0
N = int(FPS * L)

def frame(t, transparent):
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, S, S); ctx = cairo.Context(surf)
    ctx.set_antialias(cairo.ANTIALIAS_BEST)
    if not transparent:
        ctx.set_source_rgb(*NAVY); ctx.paint()
    W0 = 1.15
    breath = 1 + 0.018 * math.sin(2 * math.pi * t / L)
    bump = math.sin(math.pi * min(max((t - W0 - 0.15) / 0.7, 0), 1))
    draw_flower(ctx, S / 2, S / 2, breath, rot=60 * t / L, flips=wave(t, W0), push=wave_push(t, W0),
                dot=1 + 0.16 * bump, bg=None if transparent else NAVY)
    a = np.frombuffer(surf.get_data(), np.uint8).reshape(S, S, 4).copy()
    return a

def pipe(args):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{S}x{S}",
                             "-r", str(FPS), "-i", "-"] + args, stdin=subprocess.PIPE)
mp4 = pipe(["-c:v", "libx264", "-crf", "14", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            f"{OUT}/eden_logo_loop.mp4"])
mov = pipe(["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", f"{OUT}/eden_logo_loop_transparent.mov"])
webm = pipe(["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "24", "-row-mt", "1",
             f"{OUT}/eden_logo_loop_transparent.webm"])
for n in range(N):
    t = n / FPS
    mp4.stdin.write(frame(t, False).tobytes())
    a = frame(t, True).astype(np.float32)
    al = a[..., 3:4] / 255
    a[..., :3] = np.where(al > 0, a[..., :3] / np.maximum(al, 1e-6), 0)   # cairo is premultiplied
    a = a.clip(0, 255).astype(np.uint8).tobytes()
    mov.stdin.write(a); webm.stdin.write(a)
for p in (mp4, mov, webm):
    p.stdin.close(); p.wait()
# small GIF for chats/docs
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{OUT}/eden_logo_loop.mp4", "-vf",
                "fps=30,scale=360:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none",
                "-loop", "0", f"{OUT}/eden_logo_loop.gif"])
print("done", N, "frames")
