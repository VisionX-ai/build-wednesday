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
