# Analysis

## Summary (sorted by WER)

| System | n | WER | CER | Mean RTF | % non-sw detected | Top detected langs | % empty |
|---|---|---|---|---|---|---|---|
| hf-tiny-finetuned-full | 100 | 0.423 | 0.159 | 0.270 | - | - | 0.0 |
| hf-tiny-finetuned | 100 | 0.694 | 0.312 | 0.214 | - | - | 0.0 |
| fw-small-auto | 100 | 0.825 | 0.448 | 0.170 | 10.0 | sw:90, en:2, ms:1, mn:1, jw:1 | 16.0 |
| fw-small-forced | 100 | 0.839 | 0.342 | 0.232 | - | - | 6.0 |
| fw-base-forced | 100 | 0.948 | 0.559 | 0.178 | - | - | 29.0 |
| fw-base-auto | 100 | 0.969 | 0.511 | 0.094 | 20.0 | sw:80, en:4, id:2, it:2, hi:2 | 19.0 |
| fw-tiny-forced | 100 | 1.007 | 0.496 | 0.071 | - | - | 12.0 |
| fw-tiny-auto | 100 | 1.057 | 0.533 | 0.086 | 34.0 | sw:66, bn:7, pt:5, en:5, ar:3 | 12.0 |
| hf-tiny-zeroshot | 100 | 1.288 | 0.640 | 0.365 | - | - | 0.0 |

## Numbers

| System | clips w/ digits | WER w/ digits | WER w/o digits | number tokens exact in hyp |
|---|---|---|---|---|
| hf-tiny-finetuned-full | 16 | 0.501 | 0.407 | 2/25 (8.0%) |
| hf-tiny-finetuned | 16 | 0.810 | 0.669 | 1/25 (4.0%) |
| fw-small-auto | 16 | 0.892 | 0.811 | 0/25 (0.0%) |
| fw-small-forced | 16 | 0.886 | 0.829 | 1/25 (4.0%) |
| fw-base-forced | 16 | 0.981 | 0.941 | 0/25 (0.0%) |
| fw-base-auto | 16 | 1.014 | 0.959 | 0/25 (0.0%) |
| fw-tiny-forced | 16 | 1.117 | 0.983 | 0/25 (0.0%) |
| fw-tiny-auto | 16 | 0.973 | 1.074 | 0/25 (0.0%) |
| hf-tiny-zeroshot | 16 | 1.363 | 1.273 | 1/25 (4.0%) |

## Named (capitalised mid-sentence) vs other tokens: bag-of-words recall

| System | named tokens | named recall % | other tokens | other recall % |
|---|---|---|---|---|
| hf-tiny-finetuned-full | 164 | 45.7 | 1954 | 69.0 |
| hf-tiny-finetuned | 164 | 26.8 | 1954 | 50.4 |
| fw-small-auto | 164 | 32.9 | 1954 | 26.7 |
| fw-small-forced | 164 | 29.3 | 1954 | 31.0 |
| fw-base-forced | 164 | 11.6 | 1954 | 13.8 |
| fw-base-auto | 164 | 15.2 | 1954 | 14.2 |
| fw-tiny-forced | 164 | 11.6 | 1954 | 11.2 |
| fw-tiny-auto | 164 | 11.0 | 1954 | 8.5 |
| hf-tiny-zeroshot | 164 | 15.9 | 1954 | 12.7 |
