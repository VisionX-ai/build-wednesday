"""Evaluate a HF Whisper checkpoint with fixed decoding (forced Swahili, beam search)."""
import argparse
import json
import time
from pathlib import Path

import librosa
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from common import done_pairs, load_jsonl, load_manifest, summarize

SR = 16000
BATCH = 8


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="data/test_manifest.jsonl")
    ap.add_argument("--model", required=True, help="local path or hub id")
    ap.add_argument("--system-name", required=True)
    ap.add_argument("--out", default="results/hf.jsonl")
    ap.add_argument("--num-beams", type=int, default=5)
    args = ap.parse_args()

    torch.set_num_threads(8)
    items = load_manifest(args.manifest)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_pairs(out)
    todo = [it for it in items if (args.system_name, it["id"]) not in done]
    print(f"{args.system_name}: {len(todo)} of {len(items)} clips to transcribe")

    if todo:
        processor = WhisperProcessor.from_pretrained(args.model)
        model = WhisperForConditionalGeneration.from_pretrained(
            args.model, dtype=torch.float32).eval()

        with out.open("a", encoding="utf-8") as f:
            for b in range(0, len(todo), BATCH):
                batch = todo[b:b + BATCH]
                t0 = time.perf_counter()
                audio = [librosa.load(it["audio"], sr=SR, mono=True)[0] for it in batch]
                feats = processor.feature_extractor(
                    audio, sampling_rate=SR, return_tensors="pt").input_features
                with torch.inference_mode():
                    ids = model.generate(input_features=feats, language="sw", task="transcribe",
                                         num_beams=args.num_beams, max_new_tokens=225)
                hyps = processor.batch_decode(ids, skip_special_tokens=True)
                sec = (time.perf_counter() - t0) / len(batch)
                for it, hyp in zip(batch, hyps):
                    row = {
                        "system": args.system_name,
                        "id": it["id"],
                        "ref": it["ref"],
                        "hyp": hyp.strip(),
                        "detected_lang": "sw",
                        "lang_prob": None,
                        "sec": sec,
                        "dur": it["duration_s"],
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"  {b + len(batch)}/{len(todo)} done ({sec:.2f}s/clip)")

    ids = {it["id"] for it in items}
    rows = [r for r in load_jsonl(out) if r["system"] == args.system_name and r["id"] in ids]
    summarize(rows)


if __name__ == "__main__":
    main()
