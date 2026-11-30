"""Zero-shot faster-whisper evaluation (auto language detection vs forced Swahili)."""
import argparse
import json
import time
from pathlib import Path

import soundfile as sf
from faster_whisper import WhisperModel

from common import done_pairs, load_jsonl, load_manifest, summarize


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="data/test_manifest.jsonl")
    ap.add_argument("--models", default="tiny,base,small")
    ap.add_argument("--modes", default="auto,forced")
    ap.add_argument("--out", default="results/zeroshot.jsonl")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    items = load_manifest(args.manifest)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for mode in modes:
        if mode not in ("auto", "forced"):
            ap.error(f"unknown mode: {mode}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_pairs(out)
    systems = [f"fw-{m}-{mode}" for m in models for mode in modes]

    with out.open("a", encoding="utf-8") as f:
        for name in models:
            todo = [(mode, it) for mode in modes for it in items
                    if (f"fw-{name}-{mode}", it["id"]) not in done]
            if not todo:
                print(f"[{name}] nothing to do")
                continue
            print(f"[{name}] loading model, {len(todo)} transcriptions to run")
            model = WhisperModel(name, device="cpu", compute_type="int8",
                                 cpu_threads=args.threads)
            for k, (mode, it) in enumerate(todo, 1):
                system = f"fw-{name}-{mode}"
                t0 = time.perf_counter()
                audio, sr = sf.read(it["audio"], dtype="float32")  # avoid PyAV decode (version clash)
                assert sr == 16000
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                segments, info = model.transcribe(
                    audio,
                    language="sw" if mode == "forced" else None,
                    task="transcribe",
                    beam_size=5,
                    vad_filter=False,
                    condition_on_previous_text=False,
                )
                hyp = " ".join(s.text.strip() for s in segments).strip()  # consumes generator
                sec = time.perf_counter() - t0
                row = {
                    "system": system,
                    "id": it["id"],
                    "ref": it["ref"],
                    "hyp": hyp,
                    "detected_lang": info.language,
                    "lang_prob": info.language_probability if mode == "auto" else None,
                    "sec": sec,
                    "dur": it["duration_s"],
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"  {system} {k}/{len(todo)} {it['id']} lang={info.language} "
                      f"rtf={sec / it['duration_s']:.2f}")
            del model

    ids = {it["id"] for it in items}
    rows = [r for r in load_jsonl(out) if r["system"] in systems and r["id"] in ids]
    summarize(rows)


if __name__ == "__main__":
    main()
