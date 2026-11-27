"""Prompt sweep for YOLO-World: compare how prompt wording affects Keke/Danfo classification."""
import argparse
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

VIDEO = "footage/31967865.mp4"
FRAMES = [0, 120, 240, 300, 420]
OUT = Path("frames/sweep")
COMMON = {"motorcycle": "Okada", "car": "Car", "truck": "Truck", "person": "Pedestrian"}

SETS = [
    {"name": "baseline",
     "map": {"yellow minibus": "Danfo", "tricycle": "Keke", **COMMON}},
    {"name": "A",
     "map": {"yellow van": "Danfo", "auto rickshaw": "Keke", **COMMON}},
    {"name": "B",
     "map": {"yellow minibus van": "Danfo", "yellow three-wheeled auto rickshaw": "Keke",
             "motorcycle": "Okada", "sedan car": "Car", "lorry": "Truck", "person": "Pedestrian"}},
    {"name": "C",
     "map": {"yellow van": "Danfo", "minibus": "Danfo", "auto rickshaw": "Keke",
             "tricycle": "Keke", **COMMON}},
]
for s in SETS:
    s["prompts"] = list(s["map"])


def grab_frames():
    cap = cv2.VideoCapture(VIDEO)
    frames = {}
    for i in FRAMES:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            print(f"warning: could not read frame {i}")
            continue
        frames[i] = cv2.resize(f, (1280, 720))
    cap.release()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/yolov8s-worldv2.pt")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    frames = grab_frames()
    for s in SETS:
        model = YOLO(args.model)  # fresh model per set: set_classes mutates it
        model.set_classes(s["prompts"])
        print(f"\n=== {s['name']}: {s['prompts']}")
        for i, img in frames.items():
            res = model.predict(img, conf=0.15, imgsz=960, device="cpu", verbose=False)[0]
            counts = Counter(s["map"][s["prompts"][int(c)]] for c in res.boxes.cls)
            print(f"  frame {i:4d}: {dict(sorted(counts.items()))}")
            cv2.imwrite(str(OUT / f"{s['name']}_{i}.jpg"), res.plot())


if __name__ == "__main__":
    main()
