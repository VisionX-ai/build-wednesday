"""Summaries, error analysis, number / named-token analysis and examples for all systems."""
import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

from common import align_ops, load_jsonl, load_manifest, mean_rtf, normalize, wer_cer


def safe_wer(rows):
    return wer_cer([r["ref"] for r in rows], [r["hyp"] for r in rows])[0] if rows else None


def system_summary(name, rows):
    w, c = wer_cer([r["ref"] for r in rows], [r["hyp"] for r in rows])
    s = {"system": name, "n": len(rows), "wer": w, "cer": c, "mean_rtf": mean_rtf(rows),
         "pct_empty": 100 * sum(not normalize(r["hyp"]) for r in rows) / len(rows),
         "pct_non_sw": None, "top_langs": None}
    if name.endswith("-auto"):
        langs = Counter(r.get("detected_lang") for r in rows)
        s["pct_non_sw"] = 100 * sum(v for k, v in langs.items() if k != "sw") / len(rows)
        s["top_langs"] = dict(langs.most_common(5))
    return s


def error_counts(rows):
    subs, dels, ins = Counter(), Counter(), Counter()
    for r in rows:
        for op, rw, hw in align_ops(r["ref"], r["hyp"]):
            if op == "sub":
                subs[(rw, hw)] += 1
            elif op == "del":
                dels[rw] += 1
            elif op == "ins":
                ins[hw] += 1
    return subs, dels, ins


def write_errors(path, name, subs, dels, ins):
    lines = [f"# Error analysis: {name}\n", "## Top 25 substitutions (ref -> hyp)\n",
             "| ref | hyp | count |", "|---|---|---|"]
    lines += [f"| {a} | {b} | {n} |" for (a, b), n in subs.most_common(25)]
    lines += ["\n## Top 15 deleted ref words\n", "| word | count |", "|---|---|"]
    lines += [f"| {w} | {n} |" for w, n in dels.most_common(15)]
    lines += ["\n## Top 15 inserted hyp words\n", "| word | count |", "|---|---|"]
    lines += [f"| {w} | {n} |" for w, n in ins.most_common(15)]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def number_analysis(rows):
    with_num = [r for r in rows if re.search(r"\d", r["ref"])]
    without = [r for r in rows if not re.search(r"\d", r["ref"])]
    total = found = 0
    for r in with_num:
        hyp_counts = Counter(normalize(r["hyp"]).split())
        ref_nums = Counter(t for t in normalize(r["ref"]).split() if re.search(r"\d", t))
        total += sum(ref_nums.values())
        found += sum(min(n, hyp_counts[t]) for t, n in ref_nums.items())
    return {"n_clips_with_digits": len(with_num), "wer_with_digits": safe_wer(with_num),
            "n_clips_without_digits": len(without), "wer_without_digits": safe_wer(without),
            "ref_number_tokens": total, "number_tokens_exact_in_hyp": found,
            "pct_number_tokens_exact": 100 * found / total if total else None}


def named_analysis(rows):
    hits = {"named": [0, 0], "other": [0, 0]}  # [found, total]
    for r in rows:
        hyp = set(normalize(r["hyp"]).split())
        for i, tok in enumerate(r["ref"].split()):
            first_alpha = next((c for c in tok if c.isalpha()), "")
            kind = "named" if i > 0 and first_alpha.isupper() else "other"
            for w in normalize(tok).split():
                hits[kind][1] += 1
                hits[kind][0] += w in hyp
    return {f"{k}_{f}": v for k, (a, b) in hits.items()
            for f, v in (("tokens", b), ("recall_pct", 100 * a / b if b else None))}


def pick_examples(by_sys, manifest, systems, n_words=(10, 20)):
    common_ids = set.intersection(*(set(by_sys[s]) for s in systems)) if systems else set()
    cands = sorted(i for i in common_ids
                   if n_words[0] <= len(normalize(manifest[i]["ref"]).split()) <= n_words[1])
    chosen = []
    if "fw-small-forced" in by_sys and "fw-tiny-forced" in by_sys:
        def gain(i):
            t, s = by_sys["fw-tiny-forced"].get(i), by_sys["fw-small-forced"].get(i)
            return safe_wer([t]) - safe_wer([s]) if t and s else float("-inf")
        chosen = sorted(cands, key=gain, reverse=True)[:3]
    rest = [i for i in cands if i not in chosen]
    chosen += random.Random(1).sample(rest, min(3, len(rest)))
    examples = []
    for i in chosen:
        ex = {"id": i, "audio": manifest[i]["audio"], "ref": manifest[i]["ref"],
              "hyp": {}, "alignment": {}}
        for s in systems:
            ex["hyp"][s] = by_sys[s][i]["hyp"]
            ex["alignment"][s] = align_ops(manifest[i]["ref"], by_sys[s][i]["hyp"])
        examples.append(ex)
    return examples


def fmt(v, nd=3):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", nargs="+", default=["results/zeroshot.jsonl", "results/hf.jsonl"])
    ap.add_argument("--manifest", default="data/test_manifest.jsonl")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--example-systems", default="fw-tiny-forced,fw-base-forced,fw-small-forced")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    manifest = {m["id"]: m for m in load_manifest(args.manifest)}
    by_sys = {}  # system -> id -> row (last occurrence wins)
    for path in args.inputs:
        for r in load_jsonl(path):
            if r["id"] in manifest:
                by_sys.setdefault(r["system"], {})[r["id"]] = r

    summaries, analysis = [], {}
    for name, d in by_sys.items():
        rows = list(d.values())
        s = system_summary(name, rows)
        summaries.append(s)
        subs, dels, ins = error_counts(rows)
        write_errors(out / f"errors_{name}.md", name, subs, dels, ins)
        analysis[name] = {"summary": s, "numbers": number_analysis(rows),
                          "named_tokens": named_analysis(rows)}
    summaries.sort(key=lambda s: s["wer"])

    cols = ["system", "n", "wer", "cer", "mean_rtf", "pct_non_sw", "top_langs", "pct_empty"]
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for s in summaries:
            w.writerow({**s, "top_langs": json.dumps(s["top_langs"]) if s["top_langs"] else ""})

    md = ["| System | n | WER | CER | Mean RTF | % non-sw detected | Top detected langs | % empty |",
          "|---|---|---|---|---|---|---|---|"]
    for s in summaries:
        langs = ", ".join(f"{k}:{v}" for k, v in (s["top_langs"] or {}).items()) or "-"
        md.append(f"| {s['system']} | {s['n']} | {fmt(s['wer'])} | {fmt(s['cer'])} | "
                  f"{fmt(s['mean_rtf'])} | {fmt(s['pct_non_sw'], 1)} | {langs} | "
                  f"{fmt(s['pct_empty'], 1)} |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    (out / "analysis.json").write_text(json.dumps(analysis, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    lines = ["# Analysis\n", "## Summary (sorted by WER)\n", *md,
             "\n## Numbers\n",
             "| System | clips w/ digits | WER w/ digits | WER w/o digits | number tokens exact in hyp |",
             "|---|---|---|---|---|"]
    for s in summaries:
        n = analysis[s["system"]]["numbers"]
        lines.append(f"| {s['system']} | {n['n_clips_with_digits']} | {fmt(n['wer_with_digits'])} | "
                     f"{fmt(n['wer_without_digits'])} | {n['number_tokens_exact_in_hyp']}/"
                     f"{n['ref_number_tokens']} ({fmt(n['pct_number_tokens_exact'], 1)}%) |")
    lines += ["\n## Named (capitalised mid-sentence) vs other tokens: bag-of-words recall\n",
              "| System | named tokens | named recall % | other tokens | other recall % |",
              "|---|---|---|---|---|"]
    for s in summaries:
        t = analysis[s["system"]]["named_tokens"]
        lines.append(f"| {s['system']} | {t['named_tokens']} | {fmt(t['named_recall_pct'], 1)} | "
                     f"{t['other_tokens']} | {fmt(t['other_recall_pct'], 1)} |")
    (out / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    ex_systems = [s for s in args.example_systems.split(",") if s in by_sys]
    examples = pick_examples(by_sys, manifest, ex_systems)
    (out / "examples.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote summary/analysis/errors/examples to {out}/")


if __name__ == "__main__":
    main()
