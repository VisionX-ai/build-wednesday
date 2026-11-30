# Qwen2.5-0.5B-Instruct on GSM8K: LoRA SFT vs rejection-sampling SFT (CPU only), 2026-11-30

## Setup
- Hardware: 8 vCPU Intel Xeon, 15 GiB RAM, no GPU, fp32. torch 2.15.0+cpu, transformers 5.24.1, peft 0.22.0.
- Model: Qwen/Qwen2.5-0.5B-Instruct (502.8M params). LoRA r=16, alpha=32, dropout 0.05 on q,k,v,o,gate,up,down: 8,798,208 trainable params (1.750%).
- Eval: same 200 GSM8K test questions (shuffle seed=42), greedy, max 512 new tokens. The system prompt asks for a final line `#### <number>`.
  - strict accuracy: a `#### <n>` final line is present and equals the gold answer
  - lenient accuracy: the last number in the output equals the gold answer
  - format compliance: the output ends with `#### <n>`
- Training: AdamW, lr 2e-4, cosine with 5% warmup, 2 epochs, effective batch 8 (micro-batch 1 x 8 accumulation), loss on completion tokens only, max length 512.
  - A: SFT on 512 human GSM8K train solutions (train shuffle seed=0, `<<calc>>` annotations removed), 128 steps.
  - B (RFT): the base model answered the same 512 train questions greedily. I kept the 290 answers whose final number was correct and appended `#### <gold>` when it was missing, which was nearly always (the base model's format rate was 0.5%). 74 steps.

## Results (n=200)
| Variant | Strict acc | Lenient acc | Format | Mean output tokens |
|---|---|---|---|---|
| Baseline | 0/200 (0.0%) | 86/200 (43.0%) | 1/200 (0.5%) | 296.2 |
| A: SFT on human solutions | 68/200 (34.0%) | 68/200 (34.0%) | 200/200 (100%) | 84.9 |
| B: RFT (own correct answers) | 87/200 (43.5%) | 88/200 (44.0%) | 190/200 (95.0%) | 296.8 |

- Train loss A: 0.7627 at step 1, 0.3085 at step 128 (epoch means 0.5642 and 0.3690). Train loss B: 0.1612 at step 1, 0.0268 at step 74 (epoch means 0.1177 and 0.0508). B starts low because the model is learning its own text, so the two loss scales can't be compared directly.
- B's 10 format misses include 9 outputs that hit the 512-token cap.
- Wall time in seconds: baseline eval 550.5, A train 1187.1, A eval 180.0, RFT generation 1041.7, B train 1086.7, B eval 510.5, total 4556.5 (about 76 min). An earlier attempt at A with micro-batch 4 ran out of memory after step 1 and is not counted.

## Takeaways
1. A 0% strict score at baseline was a formatting failure, not a math failure: the model got 43% right but almost never wrote the requested answer line.
2. SFT on human solutions fixed the format (100%) but cut real accuracy from 43% to 34%. The human solutions are terse, so outputs shrank from about 296 to 85 tokens, and the 0.5B model lost the step-by-step reasoning it needs.
3. Training on the model's own correct answers kept its reasoning style. Accuracy stayed level (86 to 87 correct, within noise at n=200) and format rose to 95%. RFT fixed the output contract without hurting reasoning, but it did not make the model better at math.

Caveats: one seed, 200 questions (about ±7 points of sampling noise), 512 training questions and a CPU budget. The lenient metric is a last-number heuristic.

Files: results.json, results/eval_*.json (every output), results/rft_data.jsonl, logs/*.log, adapters/, chart_accuracy_loss.png, terminal_training_run.png (rendered from logs/terminal_excerpt.txt, which uses real log lines with gaps marked "...").

Note: this folder holds only the README, results.json and the chart. The scripts, logs, per-question outputs and LoRA adapters were not uploaded.
