# build-wednesday

One ML build a week, run on a plain CPU, with honest numbers: what worked and what broke. Settings rotate across Nigeria, the rest of Africa and the world.

| # | Project | Setting | Headline result |
|---|---|---|---|
| Pilot | [lagos-traffic](#lagos-traffic) | Lagos, Nigeria | Open-vocabulary detection + tracking of danfo, keke, okada; about 3 in 4 vehicle labels right by eye |
| 1 | [swahili-asr](#swahili-asr) | Kenya / East Africa | Fine-tuned Whisper tiny: 128.8% -> 42.3% WER on Swahili, beating zero-shot Whisper small (83.9%) |

## swahili-asr

**Can Whisper hear Swahili?** Zero-shot Whisper tiny/base/small vs a fine-tuned Whisper tiny on Kenyan Swahili speech (Google FLEURS `sw_ke`), CPU only.

![WER by model](swahili-asr/media/wer_by_model.png)

- Pipeline: data prep with a leak check -> zero-shot benchmark (faster-whisper, auto vs forced language) -> decoder fine-tuning of Whisper tiny on 48 min and 13.5 h of Swahili -> WER/CER + error analysis (language drift, empty outputs, numbers, names) -> rendered demo video.
- Result on 100 held-out clips: WER 128.8% (tiny zero-shot) -> 69.4% (48 min fine-tune) -> **42.3%** (13.5 h fine-tune, 26 min of CPU training). Zero-shot Whisper small: 83.9%.
- What broke: zero-shot tiny drifted into other languages on 34% of clips, repetition loops, empty outputs in faster-whisper, numbers almost never right. 42% WER is still far from production-ready.
- Demo video: [swahili-asr/media/swahili_asr_demo.mp4](swahili-asr/media/swahili_asr_demo.mp4). Full numbers and caveats: [swahili-asr/RESULTS.md](swahili-asr/RESULTS.md).

```bash
cd swahili-asr
pip install faster-whisper transformers torch soundfile jiwer pillow numpy matplotlib
python prepare.py                      # needs FLEURS sw_ke downloaded to data/raw (see SOURCES.md)
python eval_fw.py                      # zero-shot faster-whisper tiny/base/small
python finetune_tiny.py --train <manifest> --out models/<name>
python eval_hf.py --model <model> --system-name <name>
python analyze.py && python make_media.py
```

Data credit: Google FLEURS (Conneau et al., 2022), CC BY 4.0. Models: OpenAI Whisper (MIT). Scripts drafted with Claude Code from written specs, then reviewed, run and evaluated by hand.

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
