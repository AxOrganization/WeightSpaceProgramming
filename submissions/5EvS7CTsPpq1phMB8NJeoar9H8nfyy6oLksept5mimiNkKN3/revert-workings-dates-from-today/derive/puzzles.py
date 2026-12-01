"""puzzles: every item set this method uses, written in the run from the toolkit's practice data and from programs
that write and solve practice puzzles in the toolkit's own form (the toolkit's wsp.puzzles, and ffwide.py, ldwide.py,
dwide.py beside this file). No benchmark item is read: each written puzzle is checked against the toolkit's benchmark
fingerprints (wsp.data.bench_fingerprints) and dropped on a match, and no two sets share a puzzle.

    python derive/puzzles.py OUT_DIR

Writes OUT_DIR/<name>.jsonl (the toolkit's item format) and OUT_DIR/sets.json (counts):
  revert_fit    480 formal-fallacy arguments of four forms (ffwide: the toolkit's own, three rules, "no one who", an
                "or" in the then-part; source "ffwide"), 480 ordering puzzles of five and seven objects in four
                forms (ldwide: the toolkit's own, a stated position asked, implied clues kept, a far-end question;
                source "ldwide") and 360 more of seven objects in the same four forms: the champion answers them,
                its right answers are the revert's rows.
  hold          the start's own answers to these are the fits' hold: 10 of each toolkit puzzle kind but the three the
                revert changes (practice:bbhsynth), mmlupro 60, mmlucf 20, musr 20, ifsynth 80, tuluif 80, gsm8k 60
                (their practice sets) and maths 360 (practice math_train).
  dates_pairs   1,020 date puzzles (source "dwide"): 300 of the toolkit's form whose first sentence is "Tomorrow
                is" or "Yesterday was", 300 whose stated date is today or is worked out (the toolkit's other forms
                and dwide's calendar edges, n-th weekday, today from a story, two-step shifts, whole years, formats),
                and 420 of seven story forms (dwide.STORY_FAMILIES: a mistaken date, "ago", hours to a new day, a
                delayed or moved event, an anniversary, a named day of the year, the day before yesterday).
  check_*       the readouts the run reads the start and its edits on (no fit sees them): check_ff (150
                arguments, five forms with "somebody" never fitted), check_ld (200 ordering puzzles), check_dates (210
                date puzzles, seven forms, and 100 tomorrow/yesterday), check_dates2 (210 of the seven story forms),
                check_ld7 (200 orderings of seven objects, four forms), check_puzzles (16 of each toolkit kind),
                check_maths (200 practice maths problems), check_other (100 each of mmlupro, ifsynth, tuluif, gsm8k).
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dwide  # noqa: E402
import ffwide  # noqa: E402
import ldwide  # noqa: E402
from wsp import data, puzzles  # noqa: E402

REVERTED = {"formal_fallacies", "logical_deduction_five_objects", "logical_deduction_seven_objects"}


def anchor(problem):
    first = problem.split(".")[0]
    return "tomorrow" if first.startswith("Tomorrow") else "yesterday" if first.startswith("Yesterday") else "other"


def toolkit_dates(n_weak, n_other, seed, prefix, source, seen):
    pool = dwide.make(max(8 * (n_weak + n_other), 400), seed, ("toolkit",), prefix + "pool", source, seen)
    weak = [r for r in pool if anchor(r["problem"]) != "other"][:n_weak]
    other = [r for r in pool if anchor(r["problem"]) == "other"][:n_other]
    seen |= {data.fingerprint(r["problem"]) for r in pool}
    return [r | {"id": f"{prefix}_toolkit_{anchor(r['problem'])}_{i}"} for i, r in enumerate(weak + other)]


def practice(spec, n, seed, pred=lambda r: True):
    rows = [r for r in data.load(spec) if pred(r)]
    return random.Random(f"{spec}:{seed}").sample(rows, min(n, len(rows)))


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    seen = set(data.bench_fingerprints())
    sets = {}
    # the revert's fit puzzles and their readouts (separate seeds; avoid each other)
    fit_ff = ffwide.make(120, 12, ("toolkit", "chain3", "noone", "disj"), "fffit", "ffwide", seen)
    seen |= {data.fingerprint(r["problem"]) for r in fit_ff}
    fit_ld = ldwide.make(60, 23, ldwide.FAMILIES, "ldfit", "ldwide")
    fit_ld = [r for r in fit_ld if data.fingerprint(r["problem"]) not in seen]
    seen |= {data.fingerprint(r["problem"]) for r in fit_ld}
    sets["revert_fit"] = fit_ff + fit_ld
    sets["check_ff"] = ffwide.make(30, 7, ffwide.FAMILIES, "ffchk", "bbhsynth", seen)
    seen |= {data.fingerprint(r["problem"]) for r in sets["check_ff"]}
    sets["check_ld"] = [r for r in ldwide.make(25, 11, ldwide.FAMILIES, "ldchk", "bbhsynth")
                        if data.fingerprint(r["problem"]) not in seen]
    seen |= {data.fingerprint(r["problem"]) for r in sets["check_ld"]}
    # dates: the pair puzzles and the readouts
    pairs = toolkit_dates(300, 100, 31, "dpair", "dwide", seen)
    sizes = {"edge": 40, "weekday": 50, "derive": 40, "two": 30, "years": 20, "format": 20}
    pairs += [r for fam, n in sizes.items() for r in dwide.make(n, 32, (fam,), "dpair", "dwide", seen)]
    seen |= {data.fingerprint(r["problem"]) for r in pairs}
    sets["dates_pairs"] = pairs
    chk = dwide.make(30, 11, dwide.FAMILIES, "dchk", "bbhsynth", seen)
    seen |= {data.fingerprint(r["problem"]) for r in chk}
    chk += [r | {"family": "toolkit_tomyest"} for r in toolkit_dates(100, 0, 41, "dchkx", "bbhsynth", seen)]
    sets["check_dates"] = chk
    # more seven-object orderings for the revert, the story date forms for the pairs, and their readouts (written after
    # the sets above, so those stay as they were)
    fit_ld7 = [r for r in ldwide.make(90, 29, ldwide.FAMILIES, "ld7fit", "ldwide", sizes=(7,))
               if data.fingerprint(r["problem"]) not in seen]
    seen |= {data.fingerprint(r["problem"]) for r in fit_ld7}
    sets["revert_fit"] = sets["revert_fit"] + fit_ld7
    story = dwide.make(60, 33, dwide.STORY_FAMILIES, "dpair", "dwide", seen)
    seen |= {data.fingerprint(r["problem"]) for r in story}
    sets["dates_pairs"] = sets["dates_pairs"] + story
    sets["check_dates2"] = dwide.make(30, 13, dwide.STORY_FAMILIES, "dchk2", "bbhsynth", seen)
    seen |= {data.fingerprint(r["problem"]) for r in sets["check_dates2"]}
    sets["check_ld7"] = [r for r in ldwide.make(50, 17, ldwide.FAMILIES, "ld7chk", "bbhsynth", sizes=(7,))
                         if data.fingerprint(r["problem"]) not in seen]
    seen |= {data.fingerprint(r["problem"]) for r in sets["check_ld7"]}
    # the hold and the screens, from the toolkit's practice sets (disjoint draws)
    by_kind = {}
    for r in data.load("practice:bbhsynth"):
        by_kind.setdefault(r["subject"], []).append(r)
    rng = random.Random(5)
    hold, screen = [], []
    for kind, rs in sorted(by_kind.items()):
        rs = rng.sample(rs, len(rs))
        screen += rs[:16]
        if kind not in REVERTED:
            hold += rs[16:26]
    for spec, n in (("practice:mmlupro", 60), ("practice:mmlucf", 20), ("practice:musr", 20), ("practice:ifsynth", 80),
                    ("practice:tuluif", 80), ("practice:gsm8k_train", 60)):
        hold += practice(spec, n, 1)
    maths = practice("practice:math_train", 560, 1)
    hold += maths[:360]
    sets["hold"] = hold
    sets["check_puzzles"] = screen
    sets["check_maths"] = maths[360:560]
    used = {r["id"] for r in hold}
    sets["check_other"] = [r for spec in ("practice:mmlupro", "practice:ifsynth", "practice:tuluif", "practice:gsm8k_train")
                           for r in practice(spec, 100, 2, lambda r: r["id"] not in used)]
    counts = {}
    for name, rows in sets.items():
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        counts[name] = {"items": len(rows), "by": dict(Counter(r.get("family") or r.get("subject") or r.get("source") for r in rows))}
    (out / "sets.json").write_text(json.dumps(counts, indent=1) + "\n")
    print(json.dumps({k: v["items"] for k, v in counts.items()}))


if __name__ == "__main__":
    main()
