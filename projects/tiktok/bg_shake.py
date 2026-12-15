"""Background-only shake: mask people (YOLO seg), track background features, report jitter around a 0.5s-smoothed path."""
import sys, math, cv2, numpy as np
from ultralytics import YOLO
src = sys.argv[1]; model = YOLO("yolo11s-seg.pt")
cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS); step = max(1, round(fps / 30))
orb = cv2.ORB_create(1500); bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
prev = None; X = Y = 0.0; xs, ys, ts = [], [], []; i = 0
while True:
    ok, f = cap.read()
    if not ok: break
    if i % step: i += 1; continue
    if i / fps > 16.0: break
    g = cv2.cvtColor(cv2.resize(f, (360, int(360 * f.shape[0] / f.shape[1]))), cv2.COLOR_BGR2GRAY)
    m = np.full(g.shape, 255, np.uint8)
    r = model.predict(f, classes=[0], imgsz=480, conf=0.25, verbose=False)[0]
    if r.masks is not None:
        for mk in r.masks.data.cpu().numpy():
            m[cv2.dilate((cv2.resize(mk, g.shape[::-1]) > 0.5).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0] = 0
    kp, de = orb.detectAndCompute(g, m)
    if prev is not None and de is not None and prev[1] is not None:
        mt = bf.match(prev[1], de)
        if len(mt) > 12:
            a = np.float32([prev[0][x.queryIdx].pt for x in mt]); b = np.float32([kp[x.trainIdx].pt for x in mt])
            M, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.0)
            if M is not None: X += M[0, 2]; Y += M[1, 2]
    xs.append(X); ys.append(Y); ts.append(i / fps); prev = (kp, de); i += 1
x, y, t = map(np.array, (xs, ys, ts)); k = 15; w = np.ones(k) / k
d = np.hypot(x - np.convolve(np.pad(x, k, 'edge'), w, 'same')[k:-k], y - np.convolve(np.pad(y, k, 'edge'), w, 'same')[k:-k])
print(f"{src.split('/')[-1]:20s} background shake 0-4s {np.sqrt(np.mean(d[t<4]**2)):.2f}px   4s+ {np.sqrt(np.mean(d[t>=4]**2)):.2f}px")
