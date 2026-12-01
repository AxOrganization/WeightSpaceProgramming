"""ldwide: ordering puzzles (logical deduction, five and seven objects) a little wider than the toolkit's practice
puzzles, written and solved by a program.

    .venv/bin/python recipe/settle/ldwide.py [--per 50] [--seed 11] [--out s198ld]

Why: PR #198 answers logical deduction of five and seven objects with a short written working (taught by its parent,
PR #194, on the toolkit's practice puzzles, wsp.puzzles.logical_deduction), as it does formal fallacies, where the
working broke as soon as an argument left the practice form (recipe/settle/ffwide.py). This set asks the same of the
ordering working. Families, --per puzzles each, for five and for seven objects (family name + "5" / "7"):

  toolkit   the toolkit's own program with new seeds (the form the working was taught on: the control)
  stated    the question asks about a position one of the clues states outright (the toolkit never asks that one)
  spare     clues the others imply are kept, not dropped, so a paragraph says more than it needs (up to three more)
  mixed     the relation clues of one paragraph use both of its words ("to the left of" and "to the right of" in
            the same paragraph, each pair said the other way round at random), and the question asks about a
            position counted from the far end when it is in the near half

Every puzzle is in the toolkit's scenes, word lists, sentence frame and option form (wsp.puzzles.ORDER_SCENES), has
exactly one order that keeps every clue (checked over every order), and is checked against the toolkit's fingerprints
of the benchmark questions (wsp.data.bench_fingerprints), as the toolkit checks its own. Writes
recipe/var/fastcheck/sets/OUT.jsonl (task "exact", the answer an option letter, "subject" the toolkit's kind, "family"
the form) and recipe/settle/sets/OUT.meta.json. No benchmark item is read or written.
"""
import argparse
import itertools
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "external" / "WeightSpaceProgramming"))
from wsp import data, puzzles  # noqa: E402  (the toolkit's scenes, its generator and its fingerprint check)

FAMILIES = ("toolkit", "stated", "spare", "mixed")
KIND = {5: "logical_deduction_five_objects", 7: "logical_deduction_seven_objects"}


def puzzle(rng, n, family):
    """One ordering puzzle of a family other than "toolkit": (problem, answer letter)."""
    setting, pool, mention, verb, before, after, rank = rng.choice(puzzles.ORDER_SCENES)
    items = rng.sample(pool, n)
    truth = rng.sample(items, n)
    pos = {x: i for i, x in enumerate(truth)}
    clues = [("rank", x, None) for x in items] + [("rel", x, y) for x in items for y in items if x != y]
    rng.shuffle(clues)
    perms = [dict(zip(items, p)) for p in itertools.permutations(range(n))]

    def holds(p, c):
        return p[c[1]] == pos[c[1]] if c[0] == "rank" else (p[c[1]] < p[c[2]]) == (pos[c[1]] < pos[c[2]])
    cands, chosen = perms, []
    for c in clues:
        if len(cands) == 1:
            break
        kept = [p for p in cands if holds(p, c)]
        if len(kept) < len(cands):
            cands, chosen = kept, chosen + [c]
    for c in list(chosen):
        rest = [d for d in chosen if d is not c]
        if sum(all(holds(p, d) for d in rest) for p in perms) == 1:
            chosen = rest
    if family == "spare":  # up to three implied clues back in, at random places
        extra = [c for c in clues if c not in chosen and (c[0] == "rank" or c[1] < c[2])][:rng.randint(2, 3)]
        for c in extra:
            chosen.insert(rng.randint(0, len(chosen)), c)
    if family == "mixed":  # say each pair clue either way round
        chosen = [(c[0], c[2], c[1]) if c[0] == "rel" and rng.random() < 0.5 else c for c in chosen]
        rels = [c for c in chosen if c[0] == "rel"]
        if len(rels) >= 2 and len({pos[c[1]] < pos[c[2]] for c in rels}) == 1:  # both words in the paragraph
            i = chosen.index(rels[0])
            chosen[i] = ("rel", rels[0][2], rels[0][1])
    assert sum(all(holds(p, d) for d in chosen) for p in perms) == 1

    def sentence(c):
        x = mention(c[1])
        s = f"{x[0].upper()}{x[1:]}{' ' + verb if verb else ''}"
        if c[0] == "rank":
            return f"{s} {'finished ' if not verb else ''}{rank(pos[c[1]], n)}."
        rel = before if pos[c[1]] < pos[c[2]] else after
        return f"{s} {rel} {mention(c[2])}."
    listing = puzzles._list([x if not verb else (x if verb == "are" else puzzles._a(x)) for x in items])
    head = (f"The following paragraphs each describe a set of {puzzles.NUMBER_WORDS[n]} objects arranged in a fixed "
            "order. The statements are logically consistent within each paragraph. ")
    text = head + setting.format(n=puzzles.NUMBER_WORDS[n], items=listing) + " " + " ".join(sentence(c) for c in chosen)
    stated = {pos[c[1]] for c in chosen if c[0] == "rank"}
    if family == "stated" and stated:
        k = rng.choice(sorted(stated))
    else:
        free = [i for i in range(n) if i not in stated] or list(range(n))
        if family == "mixed":  # a position whose phrase counts from the far end
            far = [i for i in free if i not in (0, n - 1) and (i >= n - 1 - i)]
            free = far or free
        k = rng.choice(free)
    opts = []
    for x in items:
        m = mention(x)
        opts.append(f"{m[0].upper()}{m[1:]}{' ' + verb if verb else ''} {'finished ' if not verb else ''}{rank(k, n)}")
    return puzzles._choice(text, opts, opts[items.index(truth[k])])


def make(per, seed, families=FAMILIES, prefix="ldwide", source="bbhsynth", avoid=(), sizes=(5, 7)):
    fps, rows, seen = data.bench_fingerprints(), [], set(avoid)
    for n in sizes:
        for fam in families:
            rng, i = random.Random(f"ldwide:{seed}:{fam}:{n}"), 0
            while i < per:
                problem, answer = puzzles.logical_deduction(rng, n) if fam == "toolkit" else puzzle(rng, n, fam)
                f = data.fingerprint(problem)
                if f in fps or f in seen:
                    continue
                seen.add(f)
                rows.append({"id": f"{prefix}_{fam}{n}_{i}", "source": source, "task": "exact", "subject": KIND[n],
                             "family": f"{fam}{n}", "problem": problem, "answer": answer})
                i += 1
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=50)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="s198ld")
    ap.add_argument("--families", nargs="+", default=list(FAMILIES))
    ap.add_argument("--prefix", default="ldwide")
    ap.add_argument("--source", default="bbhsynth")
    a = ap.parse_args()
    rows = make(a.per, a.seed, tuple(a.families), a.prefix, a.source)
    sets_dir = ROOT / "recipe" / "var" / "fastcheck" / "sets"
    (sets_dir / f"{a.out}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                             encoding="utf-8")
    meta = {"set": a.out, "per": a.per, "seed": a.seed, "items": len(rows), "prefix": a.prefix, "source": a.source,
            "by_family": dict(Counter(r["family"] for r in rows)),
            "answers": dict(Counter(r["answer"] for r in rows))}
    (Path(__file__).resolve().parent / "sets" / f"{a.out}.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
