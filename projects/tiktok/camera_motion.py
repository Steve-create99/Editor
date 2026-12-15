"""Estimate per-frame camera motion (scale, dx, dy, rotation) by matching background features.
Usage: python camera_motion.py <video> <out.csv> [max_seconds]"""
import sys, csv, math, cv2, numpy as np
src, out = sys.argv[1], sys.argv[2]; maxs = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS)
orb = cv2.ORB_create(1500); bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
prev = None; S = 1.0; X = Y = R = 0.0; rows = []; i = 0
while True:
    ok, f = cap.read()
    if not ok or i / fps > maxs: break
    g = cv2.cvtColor(cv2.resize(f, (360, int(360 * f.shape[0] / f.shape[1]))), cv2.COLOR_BGR2GRAY)
    kp, de = orb.detectAndCompute(g, None)
    s, dx, dy, r = 1.0, 0.0, 0.0, 0.0
    if prev is not None and de is not None and prev[1] is not None:
        m = bf.match(prev[1], de)
        if len(m) > 12:
            a = np.float32([prev[0][x.queryIdx].pt for x in m]); b = np.float32([kp[x.trainIdx].pt for x in m])
            M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.0)
            if M is not None:
                s = math.hypot(M[0, 0], M[1, 0]); r = math.degrees(math.atan2(M[1, 0], M[0, 0])); dx, dy = M[0, 2], M[1, 2]
    S *= s; X += dx; Y += dy; R += r
    rows.append([round(i / fps, 3), round(s, 5), round(dx, 3), round(dy, 3), round(r, 4), round(S, 4), round(X, 2), round(Y, 2), round(R, 3)])
    prev = (kp, de); i += 1
with open(out, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["t", "scale", "dx", "dy", "rot", "cum_scale", "cum_x", "cum_y", "cum_rot"]); w.writerows(rows)
print(f"{len(rows)} frames @ {fps:.1f}fps -> {out}")
