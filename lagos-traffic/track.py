"""Lagos traffic counter: YOLO-World (open vocabulary) + ByteTrack on CPU."""
import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

PROMPTS = ["yellow minibus van", "yellow three-wheeled auto rickshaw", "motorcycle", "sedan car", "lorry", "person"]
NAMES = {"yellow minibus van": "Danfo", "yellow three-wheeled auto rickshaw": "Keke",
         "motorcycle": "Okada", "sedan car": "Car", "lorry": "Truck", "person": "Pedestrian"}
DISPLAY = [NAMES[p] for p in PROMPTS]
COLORS = {  # BGR
    "Danfo": (0, 215, 255), "Keke": (60, 200, 60), "Okada": (255, 0, 255),
    "Car": (255, 255, 0), "Truck": (0, 140, 255), "Pedestrian": (255, 255, 255),
}
W, H = 1280, 720
MIN_FRAMES = 5
FONT = cv2.FONT_HERSHEY_SIMPLEX


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True, help="output .mp4")
    ap.add_argument("--model", default="yolov8s-worldv2.pt")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--still-frame", type=int, default=None)
    ap.add_argument("--still-out", default="still.png")
    ap.add_argument("--stats-out", default="stats.json")
    ap.add_argument("--frames-dir", default=None)
    ap.add_argument("--every", type=int, default=75)
    return ap.parse_args()


class TrackBook:
    """Per-track class votes and lifetime; confirmed after MIN_FRAMES sightings."""

    def __init__(self):
        self.votes = defaultdict(Counter)

    def update(self, tid, name):
        self.votes[tid][name] += 1

    def seen(self, tid):
        return sum(self.votes[tid].values())

    def majority(self, tid):
        return self.votes[tid].most_common(1)[0][0]

    def counts(self):
        c = Counter({n: 0 for n in DISPLAY})
        for tid in self.votes:
            if self.seen(tid) >= MIN_FRAMES:
                c[self.majority(tid)] += 1
        return c

    def records(self):
        return [{"id": int(t), "class": self.majority(t), "votes": dict(v),
                 "frames_seen": self.seen(t)} for t, v in sorted(self.votes.items())]


def draw_boxes(img, dets):
    """dets: list of (x1, y1, x2, y2, name, label)."""
    overlay = img.copy()
    for x1, y1, x2, y2, name, _ in dets:
        cv2.rectangle(overlay, (x1, y1), (x2, y2), COLORS[name], -1)
    cv2.addWeighted(overlay, 0.25, img, 0.75, 0, dst=img)
    for x1, y1, x2, y2, name, label in dets:
        col = COLORS[name]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.45, 1)
        ty = y1 - 4 if y1 - th - 8 > 0 else y1 + th + 6
        cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 6, ty + 3), col, -1)
        cv2.putText(img, label, (x1 + 3, ty), FONT, 0.45, (20, 20, 20), 1, cv2.LINE_AA)


def draw_panel(img, counts):
    pw, ph, pad, row = 250, 52 + 26 * len(DISPLAY), 12, 26
    overlay = img.copy()
    cv2.rectangle(overlay, (10, 10), (10 + pw, 10 + ph), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, dst=img)
    y = 10 + pad + 14
    cv2.putText(img, "Unique counts", (10 + pad, y), FONT, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    for name in DISPLAY:
        y += row
        cv2.circle(img, (10 + pad + 6, y - 5), 6, COLORS[name], -1, cv2.LINE_AA)
        cv2.putText(img, name, (10 + pad + 20, y), FONT, 0.52, (235, 235, 235), 1, cv2.LINE_AA)
        txt = str(counts[name])
        (tw, _), _ = cv2.getTextSize(txt, FONT, 0.55, 2)
        cv2.putText(img, txt, (10 + pw - pad - tw, y), FONT, 0.55, COLORS[name], 2, cv2.LINE_AA)
    cv2.putText(img, "YOLO-World + ByteTrack | CPU", (10 + pad, 10 + ph - pad),
                FONT, 0.4, (160, 160, 160), 1, cv2.LINE_AA)


def main():
    a = parse_args()
    model = YOLO(a.model)
    model.set_classes(PROMPTS)

    cap = cv2.VideoCapture(a.src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {a.src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if a.frames_dir:
        Path(a.frames_dir).mkdir(parents=True, exist_ok=True)

    book, raw = TrackBook(), Counter({n: 0 for n in DISPLAY})
    infer_time, n = 0.0, 0
    t_start = time.perf_counter()

    while a.max_frames is None or n < a.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)

        t0 = time.perf_counter()
        res = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=a.conf,
                          imgsz=a.imgsz, verbose=False, device="cpu")[0]
        infer_time += time.perf_counter() - t0

        dets, boxes = [], res.boxes
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy().astype(int)
            cls = boxes.cls.cpu().numpy().astype(int)
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(cls)
            for (x1, y1, x2, y2), c, tid in zip(xyxy, cls, ids):
                name = DISPLAY[c]
                raw[name] += 1
                if tid is None:
                    continue  # untracked detection: counted as raw only
                book.update(tid, name)
                shown = book.majority(tid)  # stable colour/label over the track's life
                dets.append((x1, y1, x2, y2, shown, f"{shown} #{tid}"))

        draw_boxes(frame, dets)
        draw_panel(frame, book.counts())
        writer.write(frame)

        if a.still_frame is not None and n == a.still_frame:
            cv2.imwrite(a.still_out, frame)
        if a.frames_dir and n % a.every == 0:
            cv2.imwrite(str(Path(a.frames_dir) / f"frame_{n:06d}.jpg"), frame)
        n += 1
        if n % 50 == 0:
            print(f"[{n}] {infer_time / n * 1000:.0f} ms/frame  {dict(book.counts())}")

    wall = time.perf_counter() - t_start
    cap.release()
    writer.release()

    stats = {
        "model": a.model, "conf": a.conf, "imgsz": a.imgsz, "source": a.src,
        "source_fps": fps, "frames_processed": n, "min_frames_to_count": MIN_FRAMES,
        "fps_inference_tracking": n / infer_time if infer_time else 0.0,
        "fps_total_wall": n / wall if wall else 0.0,
        "inference_tracking_seconds": infer_time, "wall_seconds": wall,
        "counts": dict(book.counts()), "raw_detections": dict(raw),
        "tracks": book.records(),
    }
    Path(a.stats_out).write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: stats[k] for k in ("frames_processed", "fps_inference_tracking",
                                           "fps_total_wall", "counts")}, indent=2))


if __name__ == "__main__":
    main()
