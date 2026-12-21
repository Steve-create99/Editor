"""Workout highlight edit: cut list from plan.py, speed ramps, auto-framed zoom on the athlete, grade.
usage: python render_workout.py OUT.mp4 [--audio song.wav] [--preview]"""
import sys, os, subprocess, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plan import SEGS
from ultralytics import YOLO
OUT = sys.argv[1]
AUDIO = sys.argv[sys.argv.index("--audio") + 1] if "--audio" in sys.argv else None
PREVIEW = "--preview" in sys.argv
SRC = {"a": "../../input/workout/a.mp4", "b": "../../input/workout/b.mp4"}
W, H = 720, 1280; OW, OH = 1080, 1920; FPS = 30; SFPS = 60000 / 1001
DENOISE = {"a": "hqdn3d=5:4:6:5", "b": "hqdn3d=2.5:2:3:2.5"}   # night clip is noisier
model = YOLO("../tiktok/yolo11s-seg.pt")

def gs(x, s):
    if s <= 0 or len(x) < 3: return x
    k = np.arange(-int(3 * s) - 1, int(3 * s) + 2); g = np.exp(-k**2 / (2 * s * s)); g /= g.sum()
    return np.convolve(np.pad(x, len(k) // 2, mode="edge"), g, "valid")

def read(src, t0, dur):
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i", SRC[src],
                        "-vf", DENOISE[src], "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    return np.frombuffer(p, np.uint8).reshape(-1, H, W, 3)

grade = ("eq=contrast=1.08:saturation=1.12:gamma=1.03,"
         "curves=master='0/0.02 0.25/0.23 0.5/0.52 0.8/0.84 1/1',"
         "colorbalance=rs=0.02:bs=0.03:rh=0.02:bh=-0.02,unsharp=5:5:0.8:5:5:0,"
         "vignette=PI/5")
total = sum(s[2] for s in SEGS)
grade += f",fade=t=in:st=0:d=0.35,fade=t=out:st={total - 0.6:.2f}:d=0.6"
if not PREVIEW:
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OW}x{OH}", "-r", str(FPS), "-i", "-"]
    cmd += ["-i", AUDIO] if AUDIO else ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    cmd += ["-map", "0:v", "-map", "1:a", "-vf", grade, "-c:v", "libx264", "-preset", "slow", "-crf", "16",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", OUT]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
tiles, log = [], []
for si, (src, t0, odur, speed, label) in enumerate(SEGS):
    frames = read(src, t0, odur * speed + 0.1)
    n_out = int(round(odur * FPS))
    idx = np.minimum((np.arange(n_out) / FPS * speed * SFPS).round().astype(int), len(frames) - 1)
    # detect the athlete on a few frames, interpolate the box
    probe = np.unique(np.r_[np.arange(0, n_out, 5), n_out - 1])
    boxes = []
    for k in probe:
        r = model(frames[idx[k]], classes=[0], verbose=False, imgsz=640)[0]
        b = r.boxes
        if len(b):
            xy = b.xyxy.cpu().numpy(); a = (xy[:, 2] - xy[:, 0]) * (xy[:, 3] - xy[:, 1])
            boxes.append(xy[a.argmax()])
        else:
            boxes.append(boxes[-1] if boxes else np.array([0, 0, W, H], float))
    boxes = np.array(boxes)
    B = np.stack([np.interp(np.arange(n_out), probe, boxes[:, j]) for j in range(4)], 1)
    bw, bh = B[:, 2] - B[:, 0], B[:, 3] - B[:, 1]
    # zoom: athlete ~58% of frame height, but the whole body must fit with margin
    z_fit = np.minimum(0.58 * H / np.maximum(bh, 1), np.minimum(0.86 * W / np.maximum(bw, 1), 0.80 * H / np.maximum(bh, 1)))
    z_base = np.clip(np.median(z_fit), 1.0, 1.75)
    z_base = min(z_base, np.clip(np.percentile(z_fit, 10), 1.0, 1.75))   # never crop limbs at the widest moment
    tt = np.arange(n_out) / n_out
    z = z_base * (1 + 0.05 * tt)                                         # slow push-in through the clip
    z *= 1 + 0.07 * np.exp(-np.arange(n_out) / (0.12 * FPS))             # punch-in on the cut
    cx = gs((B[:, 0] + B[:, 2]) / 2, 8); cy = gs((B[:, 1] + B[:, 3]) / 2 - 0.02 * H, 8)
    for k in range(n_out):
        vw, vh = W / z[k], H / z[k]
        x = np.clip(cx[k], vw / 2, W - vw / 2); y = np.clip(cy[k], vh / 2, H - vh / 2)
        s = OW / vw
        M = np.float32([[s, 0, OW / 2 - s * x], [0, s, OH / 2 - s * y]])
        out = cv2.warpAffine(frames[idx[k]], M, (OW, OH), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
        if PREVIEW:
            if k == n_out // 2: tiles.append(cv2.resize(out, (180, 320)))
        else:
            ff.stdin.write(out.tobytes())
    log.append(f"{si:2d} {label:28s} {odur:.1f}s zoom {z_base:.2f}")
    print(log[-1], flush=True)
if PREVIEW:
    rows = [np.hstack(tiles[i:i + 9]) for i in range(0, len(tiles), 9)]
    cv2.imwrite(OUT, np.vstack(rows))
else:
    ff.stdin.close(); ff.wait()
print("total", total)
