"""Light CPU fine-tune of openai/whisper-tiny on Swahili with a plain PyTorch loop."""
import argparse
import csv
import math
import random
import time
from pathlib import Path

import soundfile as sf
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from common import load_manifest

BASE = "openai/whisper-tiny"
SR = 16000


class Collator:
    def __init__(self, processor, decoder_start_token_id):
        self.processor = processor
        self.start_id = decoder_start_token_id

    def __call__(self, batch):
        audio = [sf.read(it["audio"], dtype="float32")[0] for it in batch]  # FLEURS is 16 kHz mono; librosa.load was the bottleneck
        feats = self.processor.feature_extractor(
            audio, sampling_rate=SR, return_tensors="pt").input_features
        label_ids = [self.processor.tokenizer(it["ref"], truncation=True, max_length=448).input_ids
                     for it in batch]
        max_len = max(len(x) for x in label_ids)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, ids in enumerate(label_ids):
            labels[i, :len(ids)] = torch.tensor(ids)
        # The model prepends decoder_start_token_id itself when shifting labels right.
        if (labels[:, 0] == self.start_id).all():
            labels = labels[:, 1:]
        return feats, labels


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", default="data/train_manifest.jsonl")
    ap.add_argument("--out", default="models/whisper-tiny-sw-ft")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--freeze-encoder", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)

    processor = WhisperProcessor.from_pretrained(BASE)
    processor.tokenizer.set_prefix_tokens(language="swahili", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(BASE)
    model.generation_config.language = "sw"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    if args.freeze_encoder:
        for p in model.model.encoder.parameters():
            p.requires_grad = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in trainable):,} "
          f"(encoder frozen: {args.freeze_encoder})")

    items = load_manifest(args.train)
    loader = DataLoader(items, batch_size=args.batch, shuffle=True,
                        collate_fn=Collator(processor, model.config.decoder_start_token_id),
                        generator=torch.Generator().manual_seed(args.seed))
    total = args.max_steps or args.epochs * len(loader)
    warmup = max(1, int(0.1 * total))

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total - step) / max(1, total - warmup))

    optim = torch.optim.AdamW(trainable, lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    out = Path(args.out)
    log_path = out.parent / f"train_log_{out.name}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(items)} clips, {len(loader)} steps/epoch, {total} total steps, warmup {warmup}")

    model.train()
    step = 0
    with log_path.open("w", newline="") as lf:
        log = csv.writer(lf)
        log.writerow(["step", "epoch", "loss", "lr", "sec_per_step"])
        for epoch in range(math.ceil(total / len(loader))):
            for feats, labels in loader:
                t0 = time.perf_counter()
                loss = model(input_features=feats, labels=labels).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optim.step()
                sched.step()
                optim.zero_grad(set_to_none=True)
                step += 1
                sec = time.perf_counter() - t0
                lr = sched.get_last_lr()[0]
                log.writerow([step, epoch, f"{loss.item():.4f}", f"{lr:.2e}", f"{sec:.2f}"])
                lf.flush()
                print(f"step {step}/{total} epoch {epoch} loss {loss.item():.4f} "
                      f"lr {lr:.2e} {sec:.2f}s/step")
                if step >= total:
                    break
            if step >= total:
                break

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    processor.save_pretrained(out)
    print(f"saved model + processor to {out}; log at {log_path}")


if __name__ == "__main__":
    main()
