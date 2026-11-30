# Can Whisper hear Swahili? Results (measured 30 Nov 2026)

Build Wednesday #1. Zero-shot Whisper vs a fine-tuned Whisper tiny on Kenyan Swahili speech, everything on CPU.

## Setup
- Data: Google FLEURS `sw_ke` (CC BY 4.0). See SOURCES.md.
- Test set: 100 clips from the FLEURS `test` split, one clip per sentence, seed 0 (`prepare.py`). Same 100 clips for every system.
- Text normalisation before scoring: lowercase, punctuation stripped, curly apostrophes unified (`common.normalize`). WER/CER via jiwer.
- Hardware: 8-core Intel Xeon, no GPU. torch 2.15 (CPU), transformers 5.24.1, faster-whisper.

### Systems
| System id | What it is | Decoding |
|---|---|---|
| fw-{tiny,base,small}-auto | faster-whisper, language auto-detected | beam 5, no VAD, no conditioning on previous text |
| fw-{tiny,base,small}-forced | faster-whisper, language forced to `sw` | same |
| hf-tiny-zeroshot | `openai/whisper-tiny` in transformers, language forced to `sw` | beam 5, max 225 new tokens |
| hf-tiny-finetuned | Whisper tiny fine-tuned on FLEURS `dev` (211 clips, 48 min) | same |
| hf-tiny-finetuned-full | Whisper tiny fine-tuned on FLEURS `train` (3,070 clips, 13.5 h) | same |

### Fine-tuning (`finetune_tiny.py`)
- Encoder frozen, decoder trained (29.6M trainable params). AdamW, peak LR 3.75e-5, linear warmup (10%) then linear decay, batch 8.
- Run A (48 min of audio): 5 epochs, 135 steps, about 2 min of CPU training. Mean train loss 1.96 (epoch 1) -> 0.42 (epoch 5).
- Run B (13.5 h of audio): 3 epochs, 1,152 steps, about 26 min of CPU training. Mean train loss 1.08 -> 0.49 -> 0.32 by epoch. Log: `results/train_log_whisper-tiny-sw-ft-full.csv`.
- FLEURS splits do not share sentences, and the manifests assert no sentence_id overlap with the test set.

## Results (100 test clips, lower is better)
| System | WER | CER | Mean RTF | % empty output |
|---|---|---|---|---|
| **hf-tiny-finetuned-full (13.5 h)** | **42.3%** | **15.9%** | 0.27 | 0 |
| hf-tiny-finetuned (48 min) | 69.4% | 31.2% | 0.21 | 0 |
| fw-small-auto | 82.5% | 44.8% | 0.17 | 16 |
| fw-small-forced | 83.9% | 34.2% | 0.23 | 6 |
| fw-base-forced | 94.8% | 55.9% | 0.18 | 29 |
| fw-base-auto | 96.9% | 51.1% | 0.09 | 19 |
| fw-tiny-forced | 100.7% | 49.6% | 0.07 | 12 |
| fw-tiny-auto | 105.7% | 53.3% | 0.09 | 12 |
| hf-tiny-zeroshot | 128.8% | 64.0% | 0.37 | 0 |

RTF = processing seconds per second of audio (below 1 is faster than real time).
Full tables: `results/summary.md`, `results/analysis.md`; per-system error lists in `results/errors_*.md`.

## What worked
- Fine-tuning the smallest Whisper (39M params) on 13.5 h of Swahili cut WER from 128.8% to 42.3% on the same pipeline, and CER from 64.0% to 15.9%. It beat zero-shot Whisper small (244M params, about 6x larger) at 83.9% WER.
- Even 48 minutes of audio and 2 minutes of CPU training took WER from 128.8% to 69.4%.
- Recall of capitalised mid-sentence words (mostly names and places) went from 15.9% (tiny zero-shot) to 45.7% (fine-tuned, 13.5 h).

## What broke / caveats
- Zero-shot tiny often did not even stay in Swahili. With auto language detection, 34% of clips were detected as another language (Bengali, Portuguese, English, Arabic...). Some outputs were fluent English nonsense.
- WER above 100% means the model inserted more wrong words than there were words in the reference.
- Repetition loops: zero-shot Whisper small looped ("majia, kwa, majia, kwa...") on at least one clip.
- faster-whisper returned empty output on 6-29% of clips depending on model size, which inflates its WER. I did not tune `no_speech_threshold`.
- The two tiny zero-shot pipelines disagree (100.7% in faster-whisper vs 128.8% in transformers), so the decoder setup matters as much as the model at this error level. The fine-tune comparison uses the transformers pipeline on both sides.
- Numbers are still bad: the best model wrote only 2 of 25 number tokens exactly (FLEURS writes some numbers as digits, the model often spells them out or garbles them).
- 42% WER is still far from usable for production transcription. Only 100 test clips, one seed, read speech (FLEURS sentences are read from Wikipedia), so real conversational or noisy Swahili will be harder.
- Not tried: unfreezing the encoder, Whisper small/medium fine-tuning (CPU budget), LoRA, language-model rescoring.

## Media
- `media/swahili_asr_demo.mp4`: 1080x1080, 21.8 s, plays one FLEURS test clip (CC BY 4.0) with word-level error highlighting for three systems, then the WER chart.
- `media/swahili_asr_still.png`, `media/wer_by_model.png`.

## Code notes
Scripts were drafted with Claude Code from the written specs in `claude_prompt1.txt` / `claude_prompt2.txt`, then reviewed, run and checked by hand. Hand patches: audio loading in the training collator switched from librosa to soundfile (librosa was the bottleneck); runs were launched with explicit LR/epochs/output paths.
