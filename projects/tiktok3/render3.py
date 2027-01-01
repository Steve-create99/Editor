"""Replicate the reference TikTok edit on the user's clip.
What the reference does (measured):
  - face tracking: the nose is pinned at (0.50, 0.51) of the frame for the whole video, the background swims around it
  - the framing scale follows the subject: shoulder width ~0.55 of frame width, then a slow push-in to ~0.75 from 13.5s
  - caption in the upper third the whole time
  - warm indoor look; hard end at 18.9s
usage: python render3.py SRC.mp4 OUT.mp4 [--preview OUT.jpg]"""
import sys, subprocess, numpy as np, cv2
SRC, OUT = sys.argv[1], sys.argv[2]
PREVIEW = sys.argv[sys.argv.index("--preview") + 1] if "--preview" in sys.argv else None
FPS, END = 30, 18.90
TRIM0 = 3.50                 # mine_trim.mp4 starts here in mine.mp4
OFFSET = 3.62                # mine time = edit time + OFFSET (audio cross-correlation)
OW, OH = 1080, 1920
TIGHT = 1.12                 # a touch tighter than the reference so the tracking always has room to move

def gs(x, s):
    k = np.arange(-int(3 * s) - 1, int(3 * s) + 2); g = np.exp(-k**2 / (2 * s * s)); g /= g.sum()
    return np.convolve(np.pad(x, len(k) // 2, mode="edge"), g, "valid")

def fill(v, ok):
    i = np.arange(len(v)); return np.interp(i, i[ok], v[ok]) if ok.any() else v

ref = np.load("ref_pose.npz")["kp"]; mine = np.load("mine_pose.npz")["kp"]
N = int(round(END * FPS))
# reference scale curve (shoulder width as a fraction of frame width)
r_ok = (ref[:, 5, 2] > .5) & (ref[:, 6, 2] > .5)
r_sw = gs(fill(np.abs(ref[:, 5, 0] - ref[:, 6, 0]), r_ok), 12)[:N]
# user's face + shoulders, sampled at the matching moments
idx = np.clip(np.round((np.arange(N) / FPS + OFFSET) * FPS).astype(int), 0, len(mine) - 1)
m = mine[idx]
n_ok = m[:, 0, 2] > .4
s_ok = (m[:, 5, 2] > .5) & (m[:, 6, 2] > .5)
nx = gs(fill(m[:, 0, 0], n_ok), 1.5); ny = gs(fill(m[:, 0, 1], n_ok), 1.5)       # tight lock, like the reference
sw = gs(fill(np.abs(m[:, 5, 0] - m[:, 6, 0]), s_ok), 6)
zoom = np.clip(TIGHT * r_sw / np.maximum(sw, 0.05), 1.0, 2.2)
# the zoom must also leave room to put the nose exactly at (0.50, 0.51) without hitting a frame edge
need = np.maximum.reduce([0.51 / np.maximum(ny, .05), 0.49 / np.maximum(1 - ny, .05),
                          0.50 / np.maximum(nx, .05), 0.50 / np.maximum(1 - nx, .05)]) * 1.02
zoom = np.minimum(np.maximum(zoom, need), 2.0)
from scipy.ndimage import maximum_filter1d
zoom = gs(maximum_filter1d(zoom, 15), 4)

cap = cv2.VideoCapture(SRC)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
NSRC = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
_cur = {"i": -1, "f": None}
def get(j):                      # frames are only ever requested in order: stream instead of holding them all
    while _cur["i"] < j:
        ok, f = cap.read()
        if not ok: break
        _cur["i"] += 1; _cur["f"] = f
    return _cur["f"]
print("source frames", NSRC, W, H)

# caption (TikTok-style: white, bold, dark soft outline), same words and layout as the reference
from PIL import Image, ImageDraw, ImageFont, ImageFilter
LINES = ["John Chapter 4 vs 4", "E say!!!", "I rather d!!!!eee than to", "resume on the 4th of January"]
font = ImageFont.truetype("/usr/share/fonts/opentype/inter/Inter-Bold.otf", 44)
cap_img = Image.new("RGBA", (OW, 280), (0, 0, 0, 0)); d = ImageDraw.Draw(cap_img)
for k, ln in enumerate(LINES):
    w = d.textlength(ln, font=font)
    d.text(((OW - w) / 2, 16 + k * 60), ln, font=font, fill=(255, 255, 255, 255),
           stroke_width=3, stroke_fill=(20, 20, 20, 255))
shadow = cap_img.split()[3].filter(ImageFilter.GaussianBlur(6))
CAP = np.array(cap_img).astype(np.float32) / 255; SH = np.array(shadow).astype(np.float32) / 255 * 0.45
CAP_Y = int(OH * 0.155)

def caption(out):
    reg = out[CAP_Y:CAP_Y + CAP.shape[0]].astype(np.float32)
    reg *= 1 - SH[..., None]
    a = CAP[..., 3:4]
    reg = reg * (1 - a) + CAP[..., 2::-1] * 255 * a
    out[CAP_Y:CAP_Y + CAP.shape[0]] = reg.clip(0, 255).astype(np.uint8)
    return out

grade = ("eq=contrast=1.06:saturation=1.08:gamma=1.02,colorbalance=rs=0.04:gs=0.01:bs=-0.03:rm=0.03:bm=-0.02,"
         "curves=master='0/0.02 0.5/0.52 1/0.98',unsharp=5:5:0.6:5:5:0,"
         f"fade=t=out:st={END - 0.2:.2f}:d=0.2")
if not PREVIEW:
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OW}x{OH}",
                           "-r", str(FPS), "-i", "-", "-i", "ref_song.wav", "-map", "0:v", "-map", "1:a", "-vf", grade,
                           "-af", f"afade=t=out:st={END - 0.3:.2f}:d=0.3", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
                           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-t", f"{END:.3f}",
                           "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
tiles = []; clamped = 0
for n in range(N):
    j = min(int(round((n / FPS + OFFSET - TRIM0) * FPS)), NSRC - 1)
    z = zoom[n]; vw, vh = W / z, H / z
    # put the nose at (0.50, 0.51) of the output, as far as the frame edges allow
    x0 = nx[n] * W - 0.50 * vw; y0 = ny[n] * H - 0.51 * vh
    xc = np.clip(x0, 0, W - vw); yc = np.clip(y0, 0, H - vh)
    clamped += (abs(xc - x0) > 2) or (abs(yc - y0) > 2)
    s = OW / vw
    M = np.float32([[s, 0, -s * xc], [0, s, -s * yc]])
    out = cv2.warpAffine(get(j), M, (OW, OH), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    out = caption(out)
    if PREVIEW:
        if n % 60 == 30: tiles.append(cv2.resize(out, (216, 384)))
    else:
        ff.stdin.write(out.tobytes())
if PREVIEW:
    cv2.imwrite(PREVIEW, np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)]))
else:
    ff.stdin.close(); ff.wait()
print("frames", N, "zoom", round(zoom.min(), 2), round(zoom.max(), 2), "lock limited by frame edge on", clamped, "frames")
