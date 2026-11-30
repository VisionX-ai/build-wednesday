"""Shared helpers: text normalisation, manifests, jsonl I/O, WER/CER and alignments."""
import json
import re
import unicodedata
from pathlib import Path

import jiwer


def normalize(text):
    """Lowercase, NFKC, keep letters/digits/apostrophes, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = text.replace("’", "'").replace("‘", "'")
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)  # 30,000 -> 30000
    text = re.sub(r"(?<=\d)\.(?=\d)", "\x00", text)  # protect decimal points 6.5
    text = "".join(c if (c.isalnum() or c in "'\x00") else " " for c in text)
    text = text.replace("\x00", ".")
    return " ".join(text.split())


def load_manifest(path):
    return load_jsonl(path)


def load_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def done_pairs(path):
    """(system, id) pairs already present in a results file, for resume support."""
    return {(r["system"], r["id"]) for r in load_jsonl(path)}


def wer_cer(refs, hyps):
    """Corpus WER and CER on normalised strings. Empty hyps count as all deletions."""
    refs = [normalize(r) for r in refs]
    hyps = [normalize(h) for h in hyps]
    return jiwer.wer(refs, hyps), jiwer.cer(refs, hyps)


def mean_rtf(rows):
    vals = [r["sec"] / r["dur"] for r in rows if r.get("dur")]
    return sum(vals) / len(vals) if vals else float("nan")


def align_ops(ref, hyp):
    """Word alignment of normalised ref/hyp as [op, ref_word, hyp_word], op in equal/sub/del/ins."""
    ref, hyp = normalize(ref), normalize(hyp)
    if not hyp:
        return [["del", w, None] for w in ref.split()]
    out = jiwer.process_words(ref, hyp)
    r, h = out.references[0], out.hypotheses[0]
    ops = []
    for ch in out.alignments[0]:
        ri = range(ch.ref_start_idx, ch.ref_end_idx)
        hi = range(ch.hyp_start_idx, ch.hyp_end_idx)
        if ch.type in ("equal", "substitute"):
            op = "equal" if ch.type == "equal" else "sub"
            ops += [[op, r[i], h[j]] for i, j in zip(ri, hi)]
        elif ch.type == "delete":
            ops += [["del", r[i], None] for i in ri]
        elif ch.type == "insert":
            ops += [["ins", None, h[j]] for j in hi]
    return ops


def summarize(rows, label=""):
    """Print WER/CER/RTF for each system in rows."""
    systems = {}
    for r in rows:
        systems.setdefault(r["system"], []).append(r)
    print(f"\n{label}{'system':<28} {'n':>4} {'WER':>7} {'CER':>7} {'RTF':>7}")
    for name, rs in sorted(systems.items()):
        w, c = wer_cer([r["ref"] for r in rs], [r["hyp"] for r in rs])
        print(f"{name:<28} {len(rs):>4} {w:>7.3f} {c:>7.3f} {mean_rtf(rs):>7.3f}")
