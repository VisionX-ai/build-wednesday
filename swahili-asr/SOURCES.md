# Sources and licences

## Data
- **Google FLEURS**, Swahili (Kenya) `sw_ke` config. Conneau et al., "FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech" (2022), arXiv:2205.12446. Hugging Face: https://huggingface.co/datasets/google/fleurs. Licence: **CC BY 4.0**.
  - Evaluation: 100 clips from the `test` split (one clip per sentence, random seed 0; see `prepare.py`).
  - Fine-tuning run A: all 211 clips of the `dev` split (48 min of audio).
  - Fine-tuning run B: all 3,070 clips of the `train` split (13.5 h of audio).
  - FLEURS splits do not share sentences; `prepare.py` and the run-B manifest builder assert no sentence_id overlap with the test set.
  - Audio is not redistributed in this repo. Reference transcripts of the 100 test clips appear inside `results/` (CC BY 4.0, Google FLEURS). The demo video plays one FLEURS test clip (CC BY 4.0, credited on screen).

## Models
- OpenAI Whisper `tiny`, `base`, `small` (MIT licence): https://github.com/openai/whisper, https://huggingface.co/openai/whisper-tiny
- faster-whisper / CTranslate2 conversions by SYSTRAN (MIT): https://github.com/SYSTRAN/faster-whisper
- Hugging Face Transformers (Apache 2.0), PyTorch (BSD), jiwer (Apache 2.0).

## Code
Scripts were drafted with Claude Code from the written specs in `claude_prompt1.txt` and `claude_prompt2.txt`, then reviewed, patched, run and evaluated by hand (patches listed in RESULTS.md).
