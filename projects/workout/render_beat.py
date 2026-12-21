"""Beat-synced workout edit. Cuts land on the song's beats, zoom pulses on every beat in the main section,
slow-mo on the breakdown, a flash + punch on the final hit, motivational text at a few moments.
usage: python render_beat.py OUT.mp4 [--preview]"""
import sys, os, subprocess, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from ultralytics import YOLO
OUT = sys.argv[1]; PREVIEW = "--preview" in sys.argv; NO_TEXT = "--no-text" in sys.argv
SRC = {"a": "../../input/workout/a.mp4", "b": "../../input/workout/b.mp4"}
W, H = 720, 1280; OW, OH = 1080, 1920; FPS = 30; SFPS = 60000 / 1001
DENOISE = {"a": "hqdn3d=5:4:6:5", "b": "hqdn3d=2.5:2:3:2.5"}
BEATS = np.load("beats.npy")
BREAK, HIT, END = 36.85, 42.40, 44.0          # beat drops out / big hit / end
def bi(t):  # index of the beat nearest t
    return int(np.abs(BEATS - t).argmin())
DROP = bi(12.14)

# (beats, source, source_start, speed, label) for the main section; intro uses 8-beat clips
INTRO = [(8, "a", 2.4, 1.0, "walk in"), (8, "b", 10.0, 1.3, "bench dips"),
         (8, "a", 8.0, 1.3, "push-ups"), (None, "b", 33.0, 1.3, "push-ups day")]
MAIN = [(8, "a", 23.0, 1.1, "side push-ups"), (4, "a", 31.5, 1.3, "mountain climbers"),
        (8, "a", 39.0, 1.3, "bicycle crunches"), (4, "b", 53.0, 1.6, "cat-cow"),
        (4, "a", 70.0, 1.4, "side bends"), (4, "b", 92.0, 1.6, "side bends day"),
        (8, "a", 83.0, 1.4, "arm circles"), (4, "b", 77.0, 1.75, "overhead stretch"),
        (4, "a", 95.0, 1.75, "lunge stretch"), (4, "b", 108.0, 1.75, "lunge stretch day"),
        (4, "a", 110.0, 1.75, "arm stretch"), (None, "b", 122.0, 1.75, "seated stretch")]
plan = []   # (t0, t1, src, s0, speed, label, pulse)
k = 0; t = 0.0
for n, src, s0, sp, lab in INTRO:
    t1 = BEATS[k + n] if n else BEATS[DROP]
    plan.append((t, t1, src, s0, sp, lab, False)); k = k + n if n else DROP; t = t1
for n, src, s0, sp, lab in MAIN:
    t1 = BEATS[k + n] if n else BREAK
    plan.append((t, t1, src, s0, sp, lab, True)); k = k + (n or 0); t = t1
plan.append((BREAK, HIT, "a", 137.0, 0.6, "push-up finisher slow-mo", False))
plan.append((HIT, END, "b", 145.0, 1.0, "final hit", False))

TEXTS = [  # (start, end, big line, small line)
    (0.45, 3.2, "NO EXCUSES.", ""),
    (BEATS[DROP], BEATS[DROP] + 2.6, "DAY OR NIGHT", "the work gets done"),
    (None, None, "DISCIPLINE", "beats motivation"),            # placed on the arm-circles clip below
    (BREAK + 0.35, HIT - 0.25, "KEEP PUSHING", "even when nobody's watching"),
    (HIT, END, "NO DAYS OFF.", ""),
]
for p in plan:
    if p[5] == "arm circles": TEXTS[2] = (p[0], p[1], TEXTS[2][2], TEXTS[2][3])
FONT_BIG = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"
FONT_SMALL = "/usr/share/fonts/opentype/inter/InterDisplay-BlackItalic.otf"

def text_layer(big, small):
    img = Image.new("RGBA", (OW, 420), (0, 0, 0, 0)); d = ImageDraw.Draw(img)
    fb = ImageFont.truetype(FONT_BIG, 118); fs = ImageFont.truetype(FONT_SMALL, 52)
    wb = d.textlength(big, font=fb)
    while wb > OW * 0.9:
        fb = ImageFont.truetype(FONT_BIG, fb.size - 6); wb = d.textlength(big, font=fb)
    d.text(((OW - wb) / 2, 90), big, font=fb, fill=(255, 255, 255, 255))
    if small:
        ws = d.textlength(small.upper(), font=fs)
        d.rounded_rectangle(((OW - ws) / 2 - 22, 238, (OW + ws) / 2 + 22, 312), 10, fill=(214, 22, 34, 255))
        d.text(((OW - ws) / 2, 244), small.upper(), font=fs, fill=(255, 255, 255, 255))
    a = np.array(img).astype(np.float32) / 255
    sh = np.array(img.split()[3].filter(ImageFilter.GaussianBlur(14))).astype(np.float32) / 255 * 0.65
    return a, sh
LAYERS = [text_layer(b, s) for _, _, b, s in TEXTS]

def overlay(frame, tnow):
    for (t0, t1, _, _), (a, sh) in zip(TEXTS, LAYERS):
        if not (t0 <= tnow < t1): continue
        u = tnow - t0; v = t1 - tnow
        alpha = min(1, u / 0.12) * min(1, v / 0.2)
        sc = 1 + 0.22 * np.exp(-u / 0.07)                        # pop in on the beat
        hh, ww = a.shape[:2]
        A = cv2.resize(a, None, fx=sc, fy=sc); S = cv2.resize(sh, None, fx=sc, fy=sc)
        y0 = int(OH * 0.13 - (A.shape[0] - hh) / 2); x0 = int((OW - A.shape[1]) / 2)
        ys, xs = max(0, -y0), max(0, -x0)
        y1, x1 = min(OH, y0 + A.shape[0]), min(OW, x0 + A.shape[1])
        reg = frame[max(0, y0):y1, max(0, x0):x1].astype(np.float32)
        Ac = A[ys:ys + reg.shape[0], xs:xs + reg.shape[1]]; Sc = S[ys:ys + reg.shape[0], xs:xs + reg.shape[1]]
        reg *= 1 - Sc[..., None] * alpha
        al = Ac[..., 3:4] * alpha
        reg = reg * (1 - al) + Ac[..., 2::-1] * 255 * al
        frame[max(0, y0):y1, max(0, x0):x1] = reg.clip(0, 255).astype(np.uint8)
    return frame

def gs(x, s):
    if s <= 0 or len(x) < 3: return x
    k = np.arange(-int(3 * s) - 1, int(3 * s) + 2); g = np.exp(-k**2 / (2 * s * s)); g /= g.sum()
    return np.convolve(np.pad(x, len(k) // 2, mode="edge"), g, "valid")

def read(src, t0, dur):
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i", SRC[src],
                        "-vf", DENOISE[src], "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    return np.frombuffer(p, np.uint8).reshape(-1, H, W, 3)

model = YOLO("../tiktok/yolo11s-seg.pt")
grade = ("eq=contrast=1.08:saturation=1.12:gamma=1.03,curves=master='0/0.02 0.25/0.23 0.5/0.52 0.8/0.84 1/1',"
         "colorbalance=rs=0.02:bs=0.03:rh=0.02:bh=-0.02,unsharp=5:5:0.8:5:5:0,vignette=PI/5,"
         f"fade=t=in:st=0:d=0.25,fade=t=out:st={END - 0.35:.2f}:d=0.35")
if not PREVIEW:
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OW}x{OH}",
        "-r", str(FPS), "-i", "-", "-i", "song.wav", "-map", "0:v", "-map", "1:a", "-vf", grade,
        "-af", f"afade=t=out:st={END - 0.5:.2f}:d=0.5", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-t", f"{END:.3f}", "-movflags", "+faststart", OUT],
        stdin=subprocess.PIPE)
tiles = []; fcount = 0
for t0, t1, src, s0, speed, label, pulse in plan:
    f0, f1 = int(round(t0 * FPS)), int(round(t1 * FPS)); n_out = f1 - f0
    frames = read(src, s0, n_out / FPS * speed + 0.15)
    idx = np.minimum((np.arange(n_out) / FPS * speed * SFPS).round().astype(int), len(frames) - 1)
    probe = np.unique(np.r_[np.arange(0, n_out, 5), n_out - 1]); boxes = []
    for kk in probe:
        b = model(frames[idx[kk]], classes=[0], verbose=False)[0].boxes
        if len(b):
            xy = b.xyxy.cpu().numpy(); boxes.append(xy[((xy[:, 2] - xy[:, 0]) * (xy[:, 3] - xy[:, 1])).argmax()])
        else: boxes.append(boxes[-1] if boxes else np.array([0, 0, W, H], float))
    boxes = np.array(boxes)
    B = np.stack([np.interp(np.arange(n_out), probe, boxes[:, j]) for j in range(4)], 1)
    bw, bh = B[:, 2] - B[:, 0], B[:, 3] - B[:, 1]
    z_fit = np.minimum(0.58 * H / np.maximum(bh, 1), np.minimum(0.86 * W / np.maximum(bw, 1), 0.80 * H / np.maximum(bh, 1)))
    zb = min(np.clip(np.median(z_fit), 1.0, 1.75), np.clip(np.percentile(z_fit, 10), 1.0, 1.75))
    tl = np.arange(n_out) / FPS; tg = t0 + tl
    z = zb * (1 + 0.05 * tl / max(tl[-1], 1e-3))
    z *= 1 + 0.08 * np.exp(-tl / 0.10)                              # punch on the cut
    if pulse:                                                        # bounce on every beat
        for bt in BEATS[(BEATS > t0 + 0.05) & (BEATS < t1)]:
            d = tg - bt; z *= 1 + 0.035 * np.where(d >= 0, np.exp(-d / 0.09), 0)
    if label == "final hit":
        z *= 1 + 0.12 * np.exp(-tl / 0.25)
    cx = gs((B[:, 0] + B[:, 2]) / 2, 8); cy = gs((B[:, 1] + B[:, 3]) / 2 - 0.02 * H, 8)
    # text sits in the top part: keep the athlete a little lower when a caption is on screen
    for kk in range(n_out):
        vw, vh = W / z[kk], H / z[kk]
        x = np.clip(cx[kk], vw / 2, W - vw / 2); y = np.clip(cy[kk], vh / 2, H - vh / 2); s = OW / vw
        M = np.float32([[s, 0, OW / 2 - s * x], [0, s, OH / 2 - s * y]])
        out = cv2.warpAffine(frames[idx[kk]], M, (OW, OH), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
        for ft in (BEATS[DROP], HIT):                                # white flash on the drop and the final hit
            d = tg[kk] - ft
            if 0 <= d < 0.2:
                out = cv2.addWeighted(out, 1 - 0.75 * (1 - d / 0.2), np.full_like(out, 255), 0.75 * (1 - d / 0.2), 0)
        if not NO_TEXT: out = overlay(out, tg[kk])
        if PREVIEW:
            if kk == min(n_out - 1, 6): tiles.append(cv2.resize(out, (180, 320)))
        else: ff.stdin.write(out.tobytes())
    fcount += n_out
    print(f"{t0:6.2f}-{t1:6.2f} {label:26s} zoom {zb:.2f}", flush=True)
if PREVIEW:
    while len(tiles) % 9: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(OUT, np.vstack([np.hstack(tiles[i:i + 9]) for i in range(0, len(tiles), 9)]))
else:
    ff.stdin.close(); ff.wait()
print("frames", fcount)
