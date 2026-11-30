"""Build test (100 unique sentences) and train (all dev rows) manifests from FLEURS sw_ke."""
import argparse
import random
from pathlib import Path

from common import write_jsonl

SR = 16000


def read_tsv(path, audio_dir):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 7:
                continue
            sid, wav, raw, _norm, _chars, nsamp, gender = cols[:7]
            rows.append({
                "id": Path(wav).stem,
                "audio": f"{audio_dir}/{wav}",
                "ref": raw,
                "sentence_id": sid,
                "gender": gender,
                "duration_s": int(nsamp) / SR,
            })
    return rows


def report(name, rows):
    minutes = sum(r["duration_s"] for r in rows) / 60
    print(f"{name}: {len(rows)} clips, {len({r['sentence_id'] for r in rows})} sentences, "
          f"{minutes:.1f} min audio")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tsv-dir", default="data/raw/data/sw_ke")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-out", default="data/test_manifest.jsonl")
    ap.add_argument("--train-out", default="data/train_manifest.jsonl")
    args = ap.parse_args()

    rng = random.Random(args.seed)

    # Test: group clips by sentence_id (first-seen order), pick one clip per sentence at random.
    groups = {}
    for r in read_tsv(f"{args.tsv_dir}/test.tsv", "data/test"):
        groups.setdefault(r["sentence_id"], []).append(r)
    one_per_sentence = [rng.choice(clips) for clips in groups.values()]
    test = rng.sample(one_per_sentence, min(args.n, len(one_per_sentence)))

    train = read_tsv(f"{args.tsv_dir}/dev.tsv", "data/dev")

    overlap = {r["sentence_id"] for r in test} & {r["sentence_id"] for r in train}
    assert not overlap, f"sentence_id overlap between test and train: {sorted(overlap)[:10]}"

    write_jsonl(args.test_out, test)
    write_jsonl(args.train_out, train)
    report(f"test  -> {args.test_out}", test)
    report(f"train -> {args.train_out}", train)


if __name__ == "__main__":
    main()
