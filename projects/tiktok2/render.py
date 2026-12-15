"""Apply the reference's camera language to the user's dance clip.

Single resample per frame: output pixel -> raw source pixel through one affine made of
  stabilization (background-only motion, smoothed) + virtual camera (tracking, zoom, roll).
Then subject-focus (background blur through the person mask), piped to ffmpeg for grade + mux.

Usage: python render.py <raw.mp4> <detect.npz> <ref_motion.csv> <out.mp4> [--preview N]
"""
import csv, math, subprocess, sys
import cv2, numpy as np

RAW, DET, REF, OUT = sys.argv[1:5]
NO_FOCUS = "--no-focus" in sys.argv
LOCK = "--lock" in sys.argv
AUDIO = sys.argv[sys.argv.index("--audio") + 1] if "--audio" in sys.argv else None
GROUP_H = float(sys.argv[sys.argv.index("--group-h") + 1]) if "--group-h" in sys.argv else 0.58
FADE_OUT = float(sys.argv[sys.argv.index("--fade-out") + 1]) if "--fade-out" in sys.argv else 0
PREVIEW = int(sys.argv[sys.argv.index("--preview") + 1]) if "--preview" in sys.argv else 0
OW, OH, FPS = 1080, 1920, 30

# ---------- frames (30 fps from the 60 fps original) ----------
cap = cv2.VideoCapture(RAW)
step = round(cap.get(cv2.CAP_PROP_FPS) / FPS)
frames, i = [], 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    if i % step == 0:
        frames.append(f)
    i += 1
N = len(frames)
H, W = frames[0].shape[:2]
det = np.load(DET)
boxes, masks = det["boxes"][:N], det["masks"][:N]
t = np.arange(N) / FPS


def gsmooth(x, sigma_s):
    s = max(1e-6, sigma_s * FPS)
    k = np.arange(-int(4 * s), int(4 * s) + 1)
    w = np.exp(-0.5 * (k / s) ** 2); w /= w.sum()
    xp = np.pad(x, (len(k) // 2, len(k) // 2), mode="edge")
    return np.convolve(xp, w, mode="valid")


# ---------- 1. camera motion from the background only ----------
orb = cv2.ORB_create(2000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
SW = 480; sh = int(SW * H / W); k_scale = W / SW
path = np.zeros((N, 4))  # x, y, angle(rad), log-scale  (accumulated camera motion)
prev = None
for n in range(N):
    g = cv2.cvtColor(cv2.resize(frames[n], (SW, sh)), cv2.COLOR_BGR2GRAY)
    m = cv2.resize(masks[n], (SW, sh), interpolation=cv2.INTER_NEAREST)
    bgmask = (cv2.dilate(m, np.ones((25, 25), np.uint8)) == 0).astype(np.uint8) * 255
    kp, de = orb.detectAndCompute(g, bgmask)
    d = np.zeros(4)
    if prev is not None and de is not None and prev[1] is not None and len(kp) > 10:
        mt = bf.match(prev[1], de)
        if len(mt) > 15:
            a = np.float32([prev[0][x.queryIdx].pt for x in mt]); b = np.float32([kp[x.trainIdx].pt for x in mt])
            M, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.0)
            if M is not None:
                d = [M[0, 2] * k_scale, M[1, 2] * k_scale, math.atan2(M[1, 0], M[0, 0]), math.log(math.hypot(M[0, 0], M[1, 0]))]
    path[n] = (path[n - 1] if n else 0) + d
    prev = (kp, de)
# gimbal-smooth path: keep the intended moves, drop the shake
# stronger smoothing over the shaky close-up opening, gimbal-smooth everywhere
early = (t < 4.3).astype(float); w_early = gsmooth(early, 0.4)
def blend(a, b): return a * (1 - w_early) + b * w_early
smooth = np.stack([blend(gsmooth(path[:, 0], 0.7), gsmooth(path[:, 0], 1.4)),
                   blend(gsmooth(path[:, 1], 0.7), gsmooth(path[:, 1], 1.4)),
                   blend(gsmooth(path[:, 2], 0.9), gsmooth(path[:, 2], 1.6)),
                   blend(gsmooth(path[:, 3], 0.9), gsmooth(path[:, 3], 1.6))], 1)
corr = smooth - path  # what to add to each frame to put it on the smooth path


def stab_matrix(n):
    """Affine (raw -> stabilized raw coords) about the frame centre."""
    dx, dy, da, ds = corr[n]
    s = math.exp(ds); c, si = s * math.cos(da), s * math.sin(da)
    cx, cy = W / 2, H / 2
    return np.array([[c, -si, cx - c * cx + si * cy + dx], [si, c, cy - si * cx - c * cy + dy]])


# ---------- 2. reference camera language ----------
ref = list(csv.DictReader(open(REF)))
rt = np.array([float(r["t"]) for r in ref])
rscale = gsmooth(np.array([float(r["cum_scale"]) for r in ref]), 0.25)
rrot = gsmooth(np.array([float(r["cum_rot"]) for r in ref]), 0.25)


def refat(arr, tt):
    return float(np.interp(min(tt, rt[-1]), rt, arr))


settle = refat(rscale, 4.5)
roll_settled = float(np.mean(rrot[(rt > 2.0)]))

# ---------- 3. subject tracking + framing ----------
bx = (boxes[:, 0] + boxes[:, 2]) / 2 * W
by_top, by_bot = boxes[:, 1] * H, boxes[:, 3] * H
bh = (boxes[:, 3] - boxes[:, 1])
# subject top / bottom / centre in stabilized coordinates
sx, stop, sbot = np.zeros(N), np.zeros(N), np.zeros(N)
for n in range(N):
    S = stab_matrix(n)
    sx[n] = (S @ np.array([bx[n], (by_top[n] + by_bot[n]) / 2, 1.0]))[0]
    stop[n] = (S @ np.array([bx[n], by_top[n], 1.0]))[1]
    sbot[n] = (S @ np.array([bx[n], by_bot[n], 1.0]))[1]
track_x = gsmooth(sx, 0.55)


def minfilter(x, sec):
    r = int(sec * FPS); return np.array([x[max(0, i - r): i + r + 1].min() for i in range(len(x))])


# framing zoom: subject ~70% of frame height, but the whole body (raised arms included) always fits
sub_h = (sbot - stop) / H
sub_w = (boxes[:, 2] - boxes[:, 0])
want = np.clip(GROUP_H / np.maximum(sub_h, 0.2), 1.0, 1.75)
cap_fit = np.clip(np.minimum(0.80 / np.maximum(sub_h, 0.2), 0.86 / np.maximum(sub_w, 0.2)), 1.0, 1.75)
frame_zoom = gsmooth(minfilter(np.minimum(want, cap_fit), 0.6), 0.6)
# vertical: centre on the body, nudged so there is headroom above
track_y = gsmooth((stop + sbot) / 2 - 0.03 * H, 0.5)
# ---------- CapCut-style AI body lock: torso held in place, body held at a constant size ----------
lock_w = np.zeros(N)
if LOCK:
    kp = np.load("pose.npz")["kp"][:N]
    vis = (kp[:, 5, 2] > .5) & (kp[:, 6, 2] > .5) & (kp[:, 11, 2] > .5) & (kp[:, 12, 2] > .5)
    shx, shy = (kp[:, 5, 0] + kp[:, 6, 0]) / 2 * W, (kp[:, 5, 1] + kp[:, 6, 1]) / 2 * H
    hpx, hpy = (kp[:, 11, 0] + kp[:, 12, 0]) / 2 * W, (kp[:, 11, 1] + kp[:, 12, 1]) / 2 * H
    tx, ty, tl = np.zeros(N), np.zeros(N), np.zeros(N)
    for n in range(N):
        S = stab_matrix(n)
        a = S @ np.array([shx[n], shy[n], 1.0]); b = S @ np.array([hpx[n], hpy[n], 1.0])
        tx[n], ty[n] = (a + b) / 2; tl[n] = np.hypot(*(a - b))
    # fill gaps (torso not seen) with the nearest seen value before smoothing
    idx = np.where(vis)[0]
    for arr in (tx, ty, tl):
        arr[:] = np.interp(np.arange(N), idx, arr[idx])
    lock_x = gsmooth(tx, 0.08)                      # tight lock on the torso
    lock_y = gsmooth(ty, 0.10)
    L = gsmooth(tl, 0.30)                           # torso length -> body size
    lock_z = np.clip(0.20 * H / np.maximum(L, 1), 1.0, 1.42)   # full body ~72% of frame height
    lock_cy = lock_y + (0.5 - 0.485) * (H / lock_z)  # torso just above centre, head room on top
    lock_w = np.clip(gsmooth(vis.astype(float), 0.35), 0, 1)
    lock_w[t < 3.8] = 0
    lock_w = gsmooth(lock_w, 0.3)
    track_x = track_x * (1 - lock_w) + lock_x * lock_w
    track_y = track_y * (1 - lock_w) + lock_cy * lock_w
    frame_zoom = frame_zoom * (1 - lock_w) + lock_z * lock_w

zoom = np.zeros(N); roll = np.zeros(N)
for n in range(N):
    tt = t[n]
    breathe = refat(rscale, tt) / settle if tt >= 4.5 else 1.0           # slow push-ins / pull-backs of the ref
    intro = 1.0 + 0.42 * (1 - min(1, tt / 1.7)) ** 3                       # opening pull-back reveal (ease-out)
    zoom[n] = frame_zoom[n] * breathe * intro
    if tt < 2.0:                                                             # opening dutch angle straightening out
        roll[n] = refat(rrot, tt) - refat(rrot, 2.0) * (tt / 2.0)
    else:                                                                    # gentle gimbal float afterwards
        roll[n] = (refat(rrot, tt) - roll_settled) * 0.6
roll = gsmooth(roll, 0.12)

# ---------- 4. compose one affine per frame, keep the crop inside the picture ----------
def build(n, z, cx, cy):
    """Affine mapping OUTPUT pixels -> RAW source pixels."""
    a = math.radians(roll[n]); ca, sa = math.cos(a), math.sin(a)
    s = (W / z) / OW                         # source pixels per output pixel
    # output -> stabilized coords
    A = np.array([[s * ca, -s * sa, 0.0], [s * sa, s * ca, 0.0], [0, 0, 1.0]])
    A[0, 2] = cx - (A[0, 0] * OW / 2 + A[0, 1] * OH / 2)
    A[1, 2] = cy - (A[1, 0] * OW / 2 + A[1, 1] * OH / 2)
    Sinv = np.linalg.inv(np.vstack([stab_matrix(n), [0, 0, 1]]))
    return (Sinv @ A)[:2]


corners = np.array([[0, 0, 1], [OW, 0, 1], [0, OH, 1], [OW, OH, 1]], float).T


def inside(M):
    p = M @ corners
    return p[0].min() >= 0 and p[1].min() >= 0 and p[0].max() <= W - 1 and p[1].max() <= H - 1


cxs, cys, zs = np.zeros(N), np.zeros(N), np.zeros(N)
for n in range(N):
    z = zoom[n]; cx = track_x[n]; cy = track_y[n]
    for _ in range(80):
        if inside(build(n, z, cx, cy)):
            break
        cx += (W / 2 - cx) * 0.15; cy += (H / 2 - cy) * 0.15
        z *= 1.01
    cxs[n], cys[n], zs[n] = cx, cy, z
# smooth the solved camera once more so clamps never cause a jolt, then guarantee coverage
sm = 0.06 if LOCK else 0.25
cxs, cys, zs = gsmooth(cxs, sm), gsmooth(cys, sm), gsmooth(zs, sm)
for n in range(N):
    while not inside(build(n, zs[n], cxs[n], cys[n])):
        zs[n] *= 1.005

# ---------- 5. render: warp, subject focus, pipe to ffmpeg (grade, sharpen, audio) ----------
grade = ("eq=contrast=1.10:saturation=1.04:gamma=1.0,"
         "curves=master='0/0 0.25/0.22 0.5/0.5 0.78/0.81 1/1',"
         "colorbalance=bs=0.035:bm=0.01:rh=0.015,"
         "unsharp=5:5:0.75:5:5:0")
if FADE_OUT: grade += f",fade=t=out:st={N / FPS - FADE_OUT:.3f}:d={FADE_OUT}"
frames_to_do = range(N) if not PREVIEW else np.linspace(0, N - 1, PREVIEW).astype(int)
if PREVIEW:
    tiles = []
else:
    ff = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OW}x{OH}", "-r", str(FPS), "-i", "-",
         "-i", AUDIO or RAW, "-map", "0:v", "-map", "1:a", "-vf", grade, *([] if AUDIO else ["-af", "loudnorm=I=-14:TP=-1.5:LRA=11"]),
         "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
         "-shortest", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
for n in frames_to_do:
    M = build(n, zs[n], cxs[n], cys[n])
    out = cv2.warpAffine(frames[n], M, (OW, OH), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
    if NO_FOCUS:
        pass
    else:
      mk = cv2.resize(masks[n].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
      mk = cv2.warpAffine(mk, M, (OW, OH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
      hard = (mk > 0.5).astype(np.uint8)
      mk = cv2.dilate(hard, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))).astype(np.float32)
      alpha = cv2.GaussianBlur(mk, (0, 0), 14)[..., None]
      # background blur with the person cut out first, so no halo bleeds from the subject
      keep = 1.0 - cv2.dilate(hard, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))).astype(np.float32)
      num = cv2.GaussianBlur(out.astype(np.float32) * keep[..., None], (0, 0), 5.5)
      den = cv2.GaussianBlur(keep, (0, 0), 5.5)[..., None]
      bg = np.where(den > 0.02, num / np.maximum(den, 1e-3), cv2.GaussianBlur(out, (0, 0), 5.5).astype(np.float32))
      # extra detail on the subject only
      of = out.astype(np.float32)
      fg = of + 0.7 * (of - cv2.GaussianBlur(of, (0, 0), 1.4))
      out = np.clip(fg * alpha + bg * (1 - alpha), 0, 255).astype(np.uint8)
    if PREVIEW:
        tiles.append(cv2.resize(out, (270, 480)))
    else:
        ff.stdin.write(out.tobytes())
if PREVIEW:
    cv2.imwrite(OUT, np.hstack(tiles))
else:
    ff.stdin.close(); ff.wait()
np.savetxt(OUT + ".camera.csv", np.stack([t, zs, cxs, cys, roll], 1), delimiter=",", header="t,zoom,cx,cy,roll_deg", fmt="%.4f")
print("frames", N, "zoom range", round(zs.min(), 3), round(zs.max(), 3), "roll range", round(roll.min(), 2), round(roll.max(), 2))
