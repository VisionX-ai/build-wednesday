# Lagos traffic demo: results (measured 27 Nov 2026)

## Setup
- Clip: footage/31967865.mp4, 465 frames, 15.5 s, 1280x720 (see SOURCES.md).
- Model: Ultralytics 8.4.220, YOLO-World `yolov8s-worldv2.pt` (open vocabulary, text prompts), ByteTrack, conf 0.15, imgsz 960, CPU only (8-core Intel Xeon, torch 2.15 CPU).
- Prompt -> label: "yellow minibus van" -> Danfo, "yellow three-wheeled auto rickshaw" -> Keke, "motorcycle" -> Okada, "sedan car" -> Car, "lorry" -> Truck, "person" -> Pedestrian.
- A track is counted only after it appears in 5+ frames; its class is the majority vote over its life.
- SAM 2/3 was not tried: CPU time budget. Boxes, not masks.

## Output
- Video: lagos_traffic_demo.mp4 (1280x720, 15.5 s, H.264)
- Still: lagos_traffic_still.png (frame 420)
- Raw stats: stats.json (per-track class votes); baseline-prompt run: stats_baseline.json, demo_baseline_prompts.mp4

## Speed (final run)
- 9.7 FPS for inference + tracking, 8.8 FPS end to end (incl. drawing and writing). 465 frames in about 53 s.
- An earlier full run on the same CPU measured 6.1 FPS, so expect 6-10 FPS depending on machine load. Not real time for 30 fps video.

## Unique track counts (final run)
| Class | Count |
|---|---|
| Danfo | 6 |
| Keke | 10 |
| Okada | 3 |
| Car | 17 |
| Truck | 7 |
| Pedestrian | 49 |

These are unique tracker IDs, not ground truth. They are inflated by ID switches (one object gets a new ID after occlusion), so treat them as upper-bound estimates.

## Prompt wording mattered (measured)
With the obvious prompts ("yellow minibus", "tricycle", "car", "truck"), the same clip gave Keke 3, Danfo 4, Car 25. On spot-check, keke were often boxed as "truck" and a yellow danfo as "car". Rewording to "yellow three-wheeled auto rickshaw" / "yellow minibus van" / "sedan car" / "lorry" raised Keke to 10 and Danfo to 6 and fixed most of those in the checked frames. Prompt sweep script: sweep.py (frames/sweep/).

## Spot-check by eye (frames 0, 240, 420)
- Vehicle labels: about 19 of 25 vehicle boxes looked correct (~3 in 4). Far, small vehicles are hard to judge by eye, so this is a rough estimate.
- Frame 0: danfo, lorry and parked SUV correct; a front-facing yellow danfo shown as Keke at that moment (its final majority vote is Danfo); one "Okada" box at the roadside is doubtful.
- Frame 240: keke in mid-road correct; a farther keke shown as "Truck" (its final vote is Keke 104 vs Truck 53, so the count recovered).
- Frame 420: both danfo and both keke near the camera correct, cars correct; a pale blue minibus is labelled Car in that frame and Danfo by final vote, which is wrong either way (danfo are yellow).

## Known failure cases
- Keke vs truck vs danfo confusion persists, mainly when they are small or far away.
- Truck = 7 is likely too high: only one lorry is clearly visible in the checked frames; the other six are short tracks (7-30 frames), probably far keke/danfo mislabels (not individually verified).
- Cyclist labelled Pedestrian. People next to parked motorcycles sometimes flip between Pedestrian and Okada.
- Parked vehicles are counted (e.g., the white SUV in the foreground); there is no line-crossing or moving-only filter.
- Pedestrian count includes people standing at shops, and ID switches in crowds.

## Claude Code
Claude Code 2.1.325 (`claude -p`, non-interactive, Write/Read/Edit tools only) generated track.py (tracking, counting, overlay, stats) and sweep.py (prompt-comparison debugging script) from my specs. I reviewed, ran and evaluated both; the only manual edit was swapping in the winning prompt set.
