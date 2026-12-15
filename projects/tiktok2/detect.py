"""Person detection + segmentation per frame (30fps). Saves bboxes and low-res masks to detect.npz."""
import sys, cv2, numpy as np
from ultralytics import YOLO
src = sys.argv[1]
model = YOLO("yolo11s-seg.pt")
cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS); step = round(fps / 30)
boxes, masks, i = [], [], 0
while True:
    ok, f = cap.read()
    if not ok: break
    if i % step == 0:
        H, W = f.shape[:2]
        r = model.predict(f, classes=[0], imgsz=640, conf=0.25, verbose=False, retina_masks=False)[0]
        m = np.zeros((320, 180), np.uint8); b = [np.nan] * 5
        if len(r.boxes):
            areas = (r.boxes.xyxy[:, 2] - r.boxes.xyxy[:, 0]) * (r.boxes.xyxy[:, 3] - r.boxes.xyxy[:, 1])
            k = int(areas.argmax()); x1, y1, x2, y2 = r.boxes.xyxy[k].tolist(); b = [x1 / W, y1 / H, x2 / W, y2 / H, float(r.boxes.conf[k])]
            if r.masks is not None:
                mk = r.masks.data[k].cpu().numpy()
                m = (cv2.resize(mk, (180, 320)) > 0.5).astype(np.uint8)
        boxes.append(b); masks.append(m)
    i += 1
np.savez_compressed("detect.npz", boxes=np.array(boxes), masks=np.array(masks))
print(len(boxes), "frames; detected in", int(np.sum(~np.isnan(np.array(boxes)[:, 0]))))
