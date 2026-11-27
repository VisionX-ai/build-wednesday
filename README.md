# build-wednesday

Small, honest computer-vision builds on local (Nigerian) data.

## lagos-traffic

Open-vocabulary detection and tracking of Lagos road users (danfo, keke, okada, cars, trucks, pedestrians) on a 15.5 s street clip, CPU only.

- Model: Ultralytics YOLO-World (`yolov8s-worldv2`) with text prompts + ByteTrack. No training or fine-tuning.
- Output: `lagos_traffic_demo.mp4` (annotated, 720p) and `lagos_traffic_still.png`.
- Measured: 6 to 10 FPS on an 8-core CPU; about 3 in 4 vehicle labels correct in a by-eye spot-check of 3 frames.
- Counts are unique tracker IDs, not ground truth, and are inflated by ID switches. Far keke are still often labelled "truck", and parked vehicles are counted. Full numbers and failure cases are in [lagos-traffic/RESULTS.md](lagos-traffic/RESULTS.md).
- Prompt wording mattered: descriptive prompts ("yellow three-wheeled auto rickshaw") found far more keke than plain ones ("tricycle").

### Run

```bash
pip install ultralytics lap opencv-python-headless
python lagos-traffic/track.py --src <clip.mp4> --out out.mp4 --still-frame 420 --still-out still.png --stats-out stats.json
```

`track.py` and `sweep.py` were drafted with Claude Code from written specs, then reviewed, run and evaluated by hand.

### Footage credit

"Bustling Lagos Street with Vehicles and Pedestrians" by **Vitalis Nwenyi** on **Pexels**: https://www.pexels.com/video/bustling-lagos-street-with-vehicles-and-pedestrians-31967865/ (Pexels License). The source clip itself is not redistributed here; see `lagos-traffic/SOURCES.md`.
