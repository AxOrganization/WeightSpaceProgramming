"""kx_sets.py (ours; CPU, deterministic): the puzzle source `kx` and its two lists. Run after every other list of the
case is written (the case's dev / holdout, derive/sets.py, the `wsp.case split`s), so that it takes only what no other
list holds:

  python derive/kx_sets.py CASE --fit-in 60 --fit-out 150 --dev-per 40

Writes, next to the toolkit's own practice sets (as wsp.data.make_suggest_practice does):
  data/practice/kx.jsonl.gz   source "kx" (task "exact"):
      kxg_<f|d>_<kind>_<shape>_<j>  our generated puzzles of the eight KINDS (derive/kx_gen.py, shapes "in" and "out",
                              every answer decided by the program and again from the text), seed 101 (fit) and 202
                              (dev); a dev text is never a fit text
      kxp_<id>                the toolkit's shipped practice puzzles of the eight KINDS that no other list of the case holds
  cases/<CASE>/sets/kxfit.json  the generated fit puzzles (--fit-in / --fit-out per kind) + every kxp_ puzzle
  cases/<CASE>/sets/kxdev.json  the generated dev puzzles (--dev-per per kind and shape): the reading of our kinds
KINDS: the eight kinds the start answers with a short inherited working (section 1 of METHOD.md); the shipped puzzles
of every kind stay with their own source, held by the fit's anchors.
A generated puzzle whose text is a benchmark question (the toolkit's fingerprints) is dropped. The source is not
"bbhsynth": the fit's anchors hold the shipped puzzles (`--anchor bbhsynth`) while kx is what it moves.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kx_gen  # noqa: E402
from wsp import case as C, data, puzzles  # noqa: E402
from wsp.data import PRACTICE_DIR, bench_fingerprints, fingerprint  # noqa: E402


KINDS = ["boolean_expressions", "multistep_arithmetic_two", "web_of_lies", "navigate", "object_counting", "word_sorting",
         "hyperbaton", "geometric_shapes"]


def generated(seed, counts, tag, fps, vocab, avoid):
    out = []
    for k in KINDS:
        for shape, per in counts.items():
            rows = [r for r in kx_gen.make(k, shape, per + 8, seed, vocab, avoid) if fingerprint(r["problem"]) not in fps]
            if len(rows) < per:
                raise SystemExit(f"{k}/{shape}: only {len(rows)} generated puzzles left after the fingerprints")
            out += [{"id": f"kxg_{tag}_{k}_{shape}_{j}", "source": "kx", "task": "exact", "subject": k, "shape": shape,
                     "problem": r["problem"], "answer": r["answer"]} for j, r in enumerate(rows[:per])]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--fit-in", type=int, default=60)
    ap.add_argument("--fit-out", type=int, default=150)
    ap.add_argument("--dev-per", type=int, default=40)
    ap.add_argument("--shipped-max", type=int, default=0, help="at most this many shipped puzzles (0: all; a wiring test)")
    a = ap.parse_args()
    sets = C.cdir(a.case) / "sets"
    if (sets / "kxfit.json").exists() and (sets / "kxdev.json").exists() and (PRACTICE_DIR / "kx.jsonl.gz").exists():
        print("kx: written before")
        return
    fps, vocab = bench_fingerprints(), puzzles._vocabulary()
    known = {r["problem"] for r in data.load("practice:bbhsynth")}   # no generated text is a shipped puzzle
    fit = generated(101, {"in": a.fit_in, "out": a.fit_out}, "f", fps, vocab, known)
    dev = generated(202, {"in": a.dev_per, "out": a.dev_per}, "d", fps, vocab, known | {r["problem"] for r in fit})
    used = {i for p in sets.glob("*.json") for i in json.loads(p.read_text())}
    shipped = [r for r in data.load("practice:bbhsynth") if r["id"] not in used and r["subject"] in KINDS]
    shipped = shipped[::max(1, len(shipped) // a.shipped_max)][:a.shipped_max] if a.shipped_max else shipped
    prac = [{**r, "id": f"kxp_{r['id']}", "source": "kx", "shape": "practice"} for r in shipped]
    rows = fit + dev + prac
    tmp = PRACTICE_DIR / "kx.jsonl.gz.tmp"
    with gzip.open(tmp, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.rename(PRACTICE_DIR / "kx.jsonl.gz")
    (sets / "kxfit.json").write_text(json.dumps([r["id"] for r in fit + prac]))
    (sets / "kxdev.json").write_text(json.dumps([r["id"] for r in dev]))
    print(f"kx: {len(fit)} generated fit puzzles + {len(prac)} shipped practice puzzles in no other list (kxfit); "
          f"{len(dev)} generated dev puzzles (kxdev)")


if __name__ == "__main__":
    main()
