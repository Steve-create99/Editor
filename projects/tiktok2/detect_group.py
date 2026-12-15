"""Detect the dancers (up to 2 largest people) per frame at 30 fps; save each box and the group's union box."""
import sys, cv2, numpy as np
from ultralytics import YOLO
model = YOLO("yolo11s-seg.pt")
cap = cv2.VideoCapture(sys.argv[1]); step = round(cap.get(cv2.CAP_PROP_FPS) / 30)
people, union, masks, i = [], [], [], 0
while True:
    ok, f = cap.read()
    if not ok: break
    if i % step == 0:
        H, W = f.shape[:2]
        r = model.predict(f, classes=[0], imgsz=640, conf=0.3, verbose=False)[0]
        bx = np.full((2, 5), np.nan); u = [np.nan] * 4; m = np.zeros((320, 180), np.uint8)
        if len(r.boxes):
            xy = r.boxes.xyxy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy()
            order = np.argsort(-(xy[:, 2] - xy[:, 0]) * (xy[:, 3] - xy[:, 1]))[:2]
            for j, k in enumerate(order):
                bx[j] = [xy[k, 0] / W, xy[k, 1] / H, xy[k, 2] / W, xy[k, 3] / H, cf[k]]
                if r.masks is not None: m |= (cv2.resize(r.masks.data[k].cpu().numpy(), (180, 320)) > 0.5).astype(np.uint8)
            sel = bx[~np.isnan(bx[:, 0])]
            u = [sel[:, 0].min(), sel[:, 1].min(), sel[:, 2].max(), sel[:, 3].max()]
        people.append(bx); union.append(u); masks.append(m)
    i += 1
people, union = np.array(people), np.array(union)
np.savez_compressed("detect.npz", boxes=np.c_[union, np.ones(len(union))], people=people, masks=np.array(masks))
n2 = int(np.sum(~np.isnan(people[:, 1, 0])))
print(len(union), "frames; both dancers seen in", n2)
h = union[:, 3] - union[:, 1]; w = union[:, 2] - union[:, 0]
print("group height median %.2f  width median %.2f  top %.2f  bottom %.2f" % (np.nanmedian(h), np.nanmedian(w), np.nanmedian(union[:, 1]), np.nanmedian(union[:, 3])))
