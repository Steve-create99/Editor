import sys, cv2, numpy as np
from ultralytics import YOLO
m = YOLO("yolo11s-pose.pt")
for v in sys.argv[1:]:
    cap = cv2.VideoCapture(v); fps = cap.get(cv2.CAP_PROP_FPS); i = 0; xs, ys, ls = [], [], []
    while True:
        ok, f = cap.read()
        if not ok: break
        if i / fps >= 5 and i % 3 == 0:
            r = m.predict(f, imgsz=640, verbose=False)[0]
            if r.keypoints is not None and len(r.boxes):
                k = r.keypoints.xy[0].cpu().numpy(); H, W = f.shape[:2]
                if k[5].all() and k[11].all():
                    sh, hp = (k[5] + k[6]) / 2, (k[11] + k[12]) / 2; c = (sh + hp) / 2
                    xs.append(c[0] / W); ys.append(c[1] / H); ls.append(np.hypot(*(sh - hp)) / H)
        i += 1
    print(f"{v.split('/')[-1]:22s} torso drift left-right {np.std(xs)*100:.1f}%  up-down {np.std(ys)*100:.1f}%  size change {np.std(ls)/np.mean(ls)*100:.1f}%")
