"""e17_sets.py (CPU, deterministic, in the run): every problem set of the method, from the toolkit's practice data and
our own generated arguments, orderings and dates only. Run after `python -m wsp.case init <case> ...`:

  python submission/derive/e17_sets.py --case e17

Writes (next to the toolkit's own practice sets, as wsp.data.make_suggest_practice does):
  data/practice/mmlupro4.jsonl.gz  the four-option STEM proxy: each ten-option chemistry / physics / engineering
                                   practice question with its right option and three wrong ones (seed "x46:<id>"),
                                   relabelled A-D
  data/practice/ffx.jsonl.gz       source ffx: our generated arguments (ff_gen.py, exact gold labels) and the shipped
                                   practice formal-fallacies puzzles not used elsewhere
  data/practice/ldx.jsonl.gz       source ldx: our generated five- and seven-object orderings (ld_gen.py, exact
                                   answers) and the shipped practice five- / seven-object puzzles not used elsewhere
  data/practice/dux.jsonl.gz       source dux: our generated date questions (du_gen.py, exact answers) and the shipped
                                   practice date puzzles not used elsewhere
and the case's sets ($WSP_CASES/<case>/sets/<name>.json), all disjoint:
  ffdev    320 generated arguments (seed 202), 40 per cell (shapes in/out x domain prac/new x gold): the dev reading
  fffit    240 generated arguments (seed 101, 30 per cell, texts unlike ffdev's): the repair's fitting problems
  ffp      the shipped practice formal-fallacies puzzles outside devguard and the anchors (ids ffp_<n>)
  devguard maths levels 3-5 (192), 10 practice puzzles of each of the 19 kinds, ifsynth 96, tuluif 96
  devmc4   the four-option STEM proxy of 160 ten-option STEM questions + 96 four-option exam questions
  devmc10  64 of those ten-option STEM questions + 64 other ten-option questions
  anchx    100 each of maths, ten-option, four-option, puzzles (formal fallacies removed), ifsynth, tuluif: the fits'
           anchors (the start's own passing answers)
  anchpz   12 practice puzzles of each of the 18 other kinds: anchors that hold the other puzzle kinds
  anch52s  every remaining chemistry / physics / engineering question, in its four- and ten-option forms (anchors)
  anch52   every remaining ten-option maths question, 150 other ten-option questions, 10 puzzles of each kind other
           than formal fallacies (20 of each logical-deduction kind), 100 tuluif, 50 ifsynth (anchors)
  lddev    320 generated orderings (seed 302), 40 per cell (shapes in/out x scene prac/new x 5/7 objects): the reading
  ldfit    240 generated orderings (seed 301, 30 per cell, texts unlike lddev's): the repair's fitting problems
  ldp      the shipped practice five- and seven-object puzzles in no other set (ids ldp_<kind>_<n>)
  dudev    200 generated date questions (seed 402), 50 per cell (shapes in/out x stated date today / other): the reading
  dufit    200 generated date questions (seed 401, 50 per cell, texts unlike dudev's): the repair's fitting problems
  dup      the shipped practice date puzzles in no other set (ids dup_<n>)
The guards and anchors are drawn exactly as in our lab (random.Random(47) over the same pools in the same order, so the
same problems); a generated argument whose text is a benchmark question (the toolkit's fingerprints) is dropped."""
import argparse
import collections
import gzip
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ff_gen  # noqa: E402
import du_gen  # noqa: E402
import ld_gen  # noqa: E402
from wsp.common import CASES, WORK  # noqa: E402
from wsp.data import PRACTICE_DIR, bench_fingerprints, fingerprint  # noqa: E402

STEM = ("chemistry", "physics", "engineering")
FF = "bbhsynth_formal_fallacies"


def rows(name):
    return [json.loads(x) for x in gzip.open(PRACTICE_DIR / f"{name}.jsonl.gz", "rt") if x.strip()]


def write(name, rs):
    tmp = PRACTICE_DIR / f".{name}.part.gz"
    with gzip.open(tmp, "wt") as f:
        for r in rs:
            f.write(json.dumps(r) + "\n")
    tmp.replace(PRACTICE_DIR / f"{name}.jsonl.gz")


def opts(r):
    return [re.sub(r"^[A-J]\.\s*", "", o) for o in r["options"].splitlines()]


def make4():
    out = []
    for r in rows("mmlupro"):
        o = opts(r)
        if r.get("category") not in STEM or len(o) != 10:
            continue
        gold = "ABCDEFGHIJ".index(r["answer"])
        rng = random.Random(f"x46:{r['id']}")
        wrong = rng.sample([i for i in range(10) if i != gold], 3)
        pick = wrong + [gold]
        rng.shuffle(pick)
        out.append({"id": "mmlupro4_" + r["id"].split("_", 1)[1], "source": "mmlupro4", "task": "choice",
                    "category": r["category"], "problem": r["problem"],
                    "options": "\n".join(f"{'ABCD'[j]}. {o[i]}" for j, i in enumerate(pick)),
                    "answer": "ABCD"[pick.index(gold)], "of": r["id"]})
    write("mmlupro4", out)
    return out


def guards_and_anchors(m4rows):
    """The lab's draw: the same pools, the same order, random.Random(47) (the word-problem draws stay in the sequence
    so every later draw is the lab's; their sets are not used here)."""
    rng = random.Random(47)
    used = set()

    def take(pool, n, tag):
        pool = [r for r in pool if r["id"] not in used]
        if len(pool) < n:
            raise SystemExit(f"{tag}: only {len(pool)} left for {n}")
        got = rng.sample(sorted(pool, key=lambda r: r["id"]), n)
        used.update(r["id"] for r in got)
        return got

    gsm, math, mp, mcf, bbh = rows("gsm8k_train"), rows("math_train"), rows("mmlupro"), rows("mmlucf"), rows("bbhsynth")
    ifs, tul, m4 = rows("ifsynth"), rows("tuluif"), {r["of"]: r for r in m4rows}
    lvl = lambda *L: [r for r in math if r.get("level") in {f"Level {x}" for x in L}]  # noqa: E731
    by_kind = collections.defaultdict(list)
    for r in bbh:
        by_kind[re.sub(r"^bbhsynth_|_\d+$", "", r["id"])].append(r)
    take(gsm, 1000, "word problems a")
    take(gsm, 800, "word problems b")
    take(gsm, 2400, "word problems c")
    guard = take(lvl(5), 120, "maths L5") + take(lvl(4), 48, "maths L4") + take(lvl(3), 24, "maths L3")
    for k in sorted(by_kind):
        guard += take(by_kind[k], 10, f"puzzles {k}")
    guard += take(ifs, 96, "ifsynth") + take(tul, 96, "tuluif")
    stem10 = take([r for r in mp if r.get("category") in STEM and len(opts(r)) == 10], 160, "stem")
    stem4 = [m4[r["id"]] for r in stem10]
    used.update(r["id"] for r in stem4)
    out = {"devguard": guard, "devmc4": stem4 + take(mcf, 96, "four-option"),
           "devmc10": stem10[:64] + take([r for r in mp if r.get("category") not in STEM + ("math",)
                                          and len(opts(r)) == 10], 64, "pro10")}
    anch = (take(lvl(3, 4, 5), 100, "anch maths") + take(mp, 100, "anch ten-option") + take(mcf, 100, "anch four-option")
            + take(bbh, 100, "anch puzzles") + take(ifs, 100, "anch ifsynth") + take(tul, 100, "anch tuluif"))
    return {k: [r["id"] for r in v] for k, v in out.items()}, [r["id"] for r in anch]


def arguments(held):
    """ffdev / fffit / ffp as rows of source ffx."""
    tmp = WORK / "e17_args"
    tmp.mkdir(parents=True, exist_ok=True)
    dev = ff_gen.make(tmp / "ffdev.jsonl.gz", 320, 202)
    fit = ff_gen.make(tmp / "fffit.jsonl.gz", 260, 101)
    seen = {i["problem"] for i in dev}
    cells, fit2 = {}, []
    for i in fit:
        c = (i["shapes"], i["domain"], i["answer"])
        if i["problem"] not in seen and cells.get(c, 0) < 30:
            cells[c] = cells.get(c, 0) + 1
            fit2.append(i)
    assert len(fit2) == 240, len(fit2)
    pff = [r for r in rows("bbhsynth") if r["subject"] == "formal_fallacies" and r["id"] not in held]
    out, sets = [], {"ffdev": [], "fffit": [], "ffp": []}
    for tag, items in (("ffdev", dev), ("fffit", fit2)):
        for j, it in enumerate(items):
            rid = f"ffx_{tag[2:]}_{j}"
            out.append({"id": rid, "source": "ffx", "task": "exact", "subject": "formal_fallacies",
                        "problem": it["problem"], "answer": it["answer"], "shapes": it["shapes"],
                        "domain": it["domain"], "n_prem": it["n_prem"], "logic": it["logic"]})
            sets[tag].append(rid)
    for r in pff:
        rid = "ffp_" + r["id"].rsplit("_", 1)[1]
        out.append({"id": rid, "source": "ffx", "task": "exact", "subject": "formal_fallacies", "problem": r["problem"],
                    "answer": r["answer"], "shapes": "practice", "domain": "practice", "of": r["id"]})
        sets["ffp"].append(rid)
    texts = [r["problem"] for r in out]
    assert len(texts) == len(set(texts)), "duplicate problem texts"
    fps = bench_fingerprints()
    bench = {r["id"] for r in out if fingerprint(r["problem"]) in fps}
    out = [r for r in out if r["id"] not in bench]
    sets = {k: [i for i in v if i not in bench] for k, v in sets.items()}
    print(f"arguments: {len(bench)} dropped as benchmark questions (fingerprints)")
    write("ffx", out)
    return sets


LD = ("logical_deduction_three_objects", "logical_deduction_five_objects", "logical_deduction_seven_objects")


def q(i):
    """The question an id is: mmlupro4_<n> is mmlupro_<n> in four options."""
    return "mmlupro_" + i[len("mmlupro4_"):] if i.startswith("mmlupro4_") else i


def anchors52(sets, anch, m4rows):
    """anch52s / anch52, drawn as in our lab (random.Random(52) over the practice problems in no other set; a question
    in its four- and ten-option forms counts once): anch52s = every unused STEM question in its four- and ten-option
    forms; anch52 = every unused ten-option maths question, 150 other ten-option ones, 10 puzzles of each kind other
    than formal fallacies (20 of each logical-deduction kind), 100 tuluif and 50 ifsynth problems."""
    used = {q(i) for v in sets.values() for i in v} | {q(i) for i in anch}
    rng = random.Random(52)

    def take(pool, n, tag):
        pool = sorted((r for r in pool if q(r["id"]) not in used), key=lambda r: r["id"])
        if n is None:
            n = len(pool)
        if len(pool) < n:
            raise SystemExit(f"{tag}: only {len(pool)} left for {n}")
        got = rng.sample(pool, n)
        used.update(q(r["id"]) for r in got)
        return got

    mp, bbh, tul, ifs = rows("mmlupro"), rows("bbhsynth"), rows("tuluif"), rows("ifsynth")
    ten = lambda r: len(opts(r)) == 10  # noqa: E731
    m4 = {r["of"]: r for r in m4rows}
    stem = take([r for r in mp if r.get("category") in STEM and ten(r) and r["id"] in m4], None, "STEM")
    new = {"anch52s": [m4[r["id"]] for r in stem] + stem}
    a = take([r for r in mp if r.get("category") == "math" and ten(r)], None, "ten-option maths")
    a += take([r for r in mp if r.get("category") not in STEM + ("math",) and ten(r)], 150, "ten-option other")
    by_kind = collections.defaultdict(list)
    for r in bbh:
        by_kind[re.sub(r"^bbhsynth_|_\d+$", "", r["id"])].append(r)
    for k in sorted(by_kind):
        if k != "formal_fallacies":
            a += take(by_kind[k], 20 if k in LD else 10, f"puzzles {k}")
    a += take(tul, 100, "tuluif") + take(ifs, 50, "ifsynth")
    new["anch52"] = a
    fps = bench_fingerprints()
    out = {}
    for name, rs in new.items():
        bench = {r["id"] for r in rs if fingerprint(r["problem"]) in fps}
        out[name] = [r["id"] for r in rs if r["id"] not in bench]
        print(f"{name}: {len(out[name])}; {len(bench)} dropped as benchmark questions (fingerprints)")
    return out


LD57 = ("logical_deduction_five_objects", "logical_deduction_seven_objects")


def orderings(held):
    """lddev / ldfit / ldp as rows of source ldx (drawn after every other set, as in our lab)."""
    tmp = WORK / "e17_orderings"
    tmp.mkdir(parents=True, exist_ok=True)
    dev = ld_gen.make(tmp / "lddev.jsonl.gz", 320, 302)
    fit = ld_gen.make(tmp / "ldfit.jsonl.gz", 280, 301)
    seen = {i["problem"] for i in dev}
    cells, fit2 = {}, []
    for i in fit:
        c = (i["shapes"], i["domain"], i["n_obj"])
        if i["problem"] not in seen and cells.get(c, 0) < 30:
            cells[c] = cells.get(c, 0) + 1
            fit2.append(i)
    assert len(fit2) == 240, len(fit2)
    pld = [r for r in rows("bbhsynth") if r["subject"] in LD57 and r["id"] not in held]
    out, sets = [], {"lddev": [], "ldfit": [], "ldp": []}
    for tag, items in (("lddev", dev), ("ldfit", fit2)):
        for j, it in enumerate(items):
            rid = f"ldx_{tag[2:]}_{j}"
            out.append({"id": rid, "source": "ldx", "task": "exact",
                        "subject": f"logical_deduction_{ld_gen.NUM[it['n_obj']]}_objects", "problem": it["problem"],
                        "answer": it["answer"], "shapes": it["shapes"], "domain": it["domain"], "n_obj": it["n_obj"],
                        "extra": it["extra"], "clues": it["clues"]})
            sets[tag].append(rid)
    for r in pld:
        rid = "ldp_" + r["id"].replace("bbhsynth_logical_deduction_", "")
        out.append({"id": rid, "source": "ldx", "task": r["task"], "subject": r["subject"], "problem": r["problem"],
                    "answer": r["answer"], "shapes": "practice", "domain": "practice",
                    "n_obj": 5 if "five" in r["subject"] else 7, "of": r["id"]})
        sets["ldp"].append(rid)
    texts = [r["problem"] for r in out]
    assert len(texts) == len(set(texts)), "duplicate ordering texts"
    fps = bench_fingerprints()
    bench = {r["id"] for r in out if fingerprint(r["problem"]) in fps}
    out = [r for r in out if r["id"] not in bench]
    sets = {k: [i for i in v if i not in bench] for k, v in sets.items()}
    print(f"orderings: {len(bench)} dropped as benchmark questions (fingerprints)")
    write("ldx", out)
    return sets


def dates(held):
    """dudev / dufit / dup as rows of source dux (drawn after every other set, as in our lab)."""
    tmp = WORK / "e17_dates"
    tmp.mkdir(parents=True, exist_ok=True)
    dev = du_gen.make(tmp / "dudev.jsonl.gz", 200, 402)
    fit = du_gen.make(tmp / "dufit.jsonl.gz", 240, 401)
    seen = {i["problem"] for i in dev}
    cells, fit2 = {}, []
    for i in fit:
        c = (i["shapes"], i["anchor"])
        if i["problem"] not in seen and cells.get(c, 0) < 50:
            cells[c] = cells.get(c, 0) + 1
            fit2.append(i)
    assert len(fit2) == 200, len(fit2)
    pdu = [r for r in rows("bbhsynth") if r["subject"] == "date_understanding" and r["id"] not in held]
    out, sets = [], {"dudev": [], "dufit": [], "dup": []}
    for tag, items in (("dudev", dev), ("dufit", fit2)):
        for j, it in enumerate(items):
            rid = f"dux_{tag[2:]}_{j}"
            out.append({"id": rid, "source": "dux", "task": "exact", "subject": "date_understanding",
                        "problem": it["problem"], "answer": it["answer"], "shapes": it["shapes"], "anchor": it["anchor"],
                        "ask": it["ask"], "trap": it["trap"]})
            sets[tag].append(rid)
    for r in pdu:
        rid = "dup_" + r["id"].rsplit("_", 1)[1]
        out.append({"id": rid, "source": "dux", "task": r["task"], "subject": r["subject"], "problem": r["problem"],
                    "answer": r["answer"], "shapes": "practice", "anchor": "practice", "of": r["id"]})
        sets["dup"].append(rid)
    texts = [r["problem"] for r in out]
    assert len(texts) == len(set(texts)), "duplicate date texts"
    fps = bench_fingerprints()
    bench = {r["id"] for r in out if fingerprint(r["problem"]) in fps}
    out = [r for r in out if r["id"] not in bench]
    sets = {k: [i for i in v if i not in bench] for k, v in sets.items()}
    print(f"dates: {len(bench)} dropped as benchmark questions (fingerprints)")
    write("dux", out)
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="e17")
    a = ap.parse_args()
    d = CASES / a.case / "sets"
    d.mkdir(parents=True, exist_ok=True)
    m4 = make4()
    out, anch = guards_and_anchors(m4)
    out.update(arguments(set(out["devguard"]) | set(anch)))
    out["anchx"] = [i for i in anch if not i.startswith(FF)]
    used = {i for v in out.values() for i in v} | set(anch)
    pz = rows("bbhsynth")
    rng = random.Random(49)
    out["anchpz"] = []
    for kind in sorted({r["subject"] for r in pz} - {"formal_fallacies"}):
        pool = sorted(r["id"] for r in pz if r["subject"] == kind and r["id"] not in used)
        out["anchpz"] += rng.sample(pool, 12)
    new = anchors52(out, anch, m4)
    old = {q(i) for v in out.values() for i in v} | {q(i) for i in anch}
    assert not {q(i) for v in new.values() for i in v} & old, "a new anchor is a question of another set"
    out.update(new)
    out.update(orderings({i for v in out.values() for i in v} | set(anch)))
    out.update(dates({i for v in out.values() for i in v} | set(anch)))
    allids = [i for v in out.values() for i in v]
    assert len(allids) == len(set(allids)), "sets overlap"
    for name, ids in out.items():
        json.dump(ids, open(d / f"{name}.json", "w"))
    print(f"mmlupro4 {len(m4)} questions; sets:", {k: len(v) for k, v in out.items()}, "disjoint:", len(allids), "ids")


if __name__ == "__main__":
    main()
