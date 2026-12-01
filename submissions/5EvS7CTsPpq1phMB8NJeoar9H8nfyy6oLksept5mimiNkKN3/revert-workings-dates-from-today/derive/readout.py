"""readout: a model's answers to a check set, by family or kind, against a base model's, paired by puzzle.

    python derive/readout.py ITEMS.jsonl BASE.jsonl.gz [RUN.jsonl.gz ...]

For each group (an item's "family", else its "subject", else its "source") and over all: right % of the base, of each
run, and each run's difference with its standard error paired by item (the mean over an item's answers). Practice
puzzles only: these are the run's checks, never fitted.
"""
import gzip
import json
import math
import sys
from collections import defaultdict


def load(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def per_item(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["id"]].append(1.0 if r.get("correct") else 0.0)
    return {i: sum(v) / len(v) for i, v in by.items()}


def main():
    items = {r["id"]: r for r in load(sys.argv[1])}
    group = {i: (r.get("family") or r.get("subject") or r.get("source")) for i, r in items.items()}
    base = per_item(load(sys.argv[2]))
    runs = [(p.rsplit("/", 1)[-1], per_item(load(p))) for p in sys.argv[3:]]
    groups = sorted({group[i] for i in base}) + ["all"]
    head = f"{'group':28s} {'n':>4s} {'base':>6s}" + "".join(f" {name[:22]:>22s}" for name, _ in runs)
    print(head)
    for g in groups:
        ids = [i for i in base if (g == "all" or group[i] == g)]
        line = f"{g:28s} {len(ids):4d} {100 * sum(base[i] for i in ids) / len(ids):6.1f}"
        for _, run in runs:
            both = [i for i in ids if i in run]
            if not both:
                line += f" {'-':>22s}"
                continue
            d = [run[i] - base[i] for i in both]
            m = sum(d) / len(d)
            se = math.sqrt(sum((x - m) ** 2 for x in d) / max(1, len(d) - 1) / len(d))
            line += f" {100 * sum(run[i] for i in both) / len(both):6.1f} ({100 * m:+5.1f} ± {100 * se:3.1f})"
        print(line)


if __name__ == "__main__":
    main()
