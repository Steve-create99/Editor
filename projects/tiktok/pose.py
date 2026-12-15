"""Body keypoints per frame (30 fps) for the largest person. Saves pose.npz: kp[N,17,3] (x,y in 0-1, conf)."""
import sys, cv2, numpy as np
from ultralytics import YOLO
model = YOLO("yolo11s-pose.pt")
cap = cv2.VideoCapture(sys.argv[1]); step = round(cap.get(cv2.CAP_PROP_FPS) / 30)
out, i = [], 0
while True:
    ok, f = cap.read()
    if not ok: break
    if i % step == 0:
        H, W = f.shape[:2]; kp = np.zeros((17, 3))
        r = model.predict(f, imgsz=640, conf=0.25, verbose=False)[0]
        if r.keypoints is not None and len(r.boxes):
            b = r.boxes.xyxy; k = int(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).argmax())
            xy = r.keypoints.xy[k].cpu().numpy(); c = r.keypoints.conf[k].cpu().numpy() if r.keypoints.conf is not None else np.ones(17)
            kp[:, 0], kp[:, 1], kp[:, 2] = xy[:, 0] / W, xy[:, 1] / H, c
        out.append(kp)
    i += 1
kp = np.array(out); np.savez_compressed("pose.npz", kp=kp)
sh = (kp[:, 5, 2] > .5) & (kp[:, 6, 2] > .5); hp = (kp[:, 11, 2] > .5) & (kp[:, 12, 2] > .5)
print(len(kp), "frames; shoulders seen", int(sh.sum()), "hips seen", int(hp.sum()))
