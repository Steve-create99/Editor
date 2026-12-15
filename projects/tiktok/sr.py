"""AI clean-up + upscale with Real-ESRGAN general-x4v3 (SRVGGNetCompact), blended with its denoise variant.
Usage: python sr.py <in.mp4> <out.mp4> [--denoise 0.5] [--test SECONDS]
Writes 30 fps frames at 2x the input size (x4 model output, then area-downscaled for clean detail)."""
import sys, subprocess, time, cv2, numpy as np, torch
from torch import nn

class SRVGGNetCompact(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4):
        super().__init__(); self.upscale = upscale
        self.body = nn.ModuleList([nn.Conv2d(num_in_ch, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)])
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1)); self.body.append(nn.PReLU(num_parameters=num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)
    def forward(self, x):
        out = x
        for m in self.body: out = m(out)
        out = self.upsampler(out)
        return out + nn.functional.interpolate(x, scale_factor=self.upscale, mode="nearest")

def load(path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    return sd.get("params", sd.get("params_ema", sd))

src, dst = sys.argv[1], sys.argv[2]
dn = float(sys.argv[sys.argv.index("--denoise") + 1]) if "--denoise" in sys.argv else 0.5
test = float(sys.argv[sys.argv.index("--test") + 1]) if "--test" in sys.argv else None
a, b = load("models/realesr-general-x4v3.pth"), load("models/realesr-general-wdn-x4v3.pth")
net = SRVGGNetCompact(); net.load_state_dict({k: (1 - dn) * a[k] + dn * b[k] for k in a}); net.eval()
torch.set_num_threads(4)
net = net.to(memory_format=torch.channels_last)

cap = cv2.VideoCapture(src); step = round(cap.get(cv2.CAP_PROP_FPS) / 30)
ok, f = cap.read(); H, W = f.shape[:2]; cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
OW, OH = W * 2, H * 2
if test is not None:
    cap.set(cv2.CAP_PROP_POS_MSEC, test * 1000); ok, f = cap.read(); frames_iter = [f]
else:
    def gen():
        i = 0
        while True:
            ok, f = cap.read()
            if not ok: return
            if i % step == 0: yield f
            i += 1
    frames_iter = gen()
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OW}x{OH}", "-r", "30", "-i", "-",
                           "-c:v", "libx264", "-preset", "medium", "-crf", "10", "-pix_fmt", "yuv420p", dst], stdin=subprocess.PIPE)

def tile_sr(img, tile=1400, pad=12):
    """Run the x4 network tile by tile to bound memory."""
    h, w = img.shape[:2]; out = np.zeros((h * 4, w * 4, 3), np.float32)
    x = torch.from_numpy(img[:, :, ::-1].astype(np.float32) / 255).permute(2, 0, 1)[None]
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            ya, xa, yb, xb = max(0, y0 - pad), max(0, x0 - pad), min(h, y1 + pad), min(w, x1 + pad)
            with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
                o = net(x[:, :, ya:yb, xa:xb].contiguous(memory_format=torch.channels_last)).float()[0].clamp(0, 1).permute(1, 2, 0).numpy()
            out[(y0) * 4:(y1) * 4, (x0) * 4:(x1) * 4] = o[(y0 - ya) * 4:(y0 - ya + y1 - y0) * 4, (x0 - xa) * 4:(x0 - xa + x1 - x0) * 4]
    return (out[:, :, ::-1] * 255).round().astype(np.uint8)

t0 = time.time(); n = 0
for f in frames_iter:
    up = cv2.resize(tile_sr(f), (OW, OH), interpolation=cv2.INTER_AREA)
    if test is not None:
        cv2.imwrite(dst, up)
    else:
        ff.stdin.write(up.tobytes())
    n += 1
    if n % 50 == 0: print(n, "frames", round((time.time() - t0) / n, 2), "s/frame", flush=True)
if test is None: ff.stdin.close(); ff.wait()
print("done", n, "frames in", round(time.time() - t0, 1), "s")
