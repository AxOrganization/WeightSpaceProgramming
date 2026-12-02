"""pool.py (ours): the run's practice problems, all disjoint, written once.

  python pool.py [--case c2b] [--per-kind 128] [--screen-per-kind 40] [--extra kind=N ...] [--seed S] [--practice-dir DIR]
  python pool.py --topup [--case c2b] [--seed S]   part 2's top-up, after diag.py (the plan is in OUT/diag.json)

1. Fresh puzzles of every kind the toolkit's program poses (wsp.puzzles.generators(): all of them, no kind list),
   drawn with this entry's own random generators and seeds ("c2b-pool:<kind>", "c2b-screen:<kind>"), so none is a
   shipped practice puzzle. The toolkit's make_bbhsynth() is never called (it rewrites the shipped puzzle set):
   - pzf  the pool: --per-kind a kind (+ --extra for single kinds), source pzf_<kind>;
   - pzs  the screen puzzles: --screen-per-kind a kind, source pzs_<kind>, never in the pool.
   A drawn puzzle is kept only if its fingerprint (wsp.data.fingerprint) is in neither the toolkit's list of
   held-out questions (wsp.data.bench_fingerprints) nor the shipped practice puzzles nor the other set; every kept
   fingerprint is checked again against that list after writing. The items are the generator's output as it gives
   them (task "exact", gold "(X)", a word, a number or a word list).
   Where they are written: the canonical copy under $WSP_WORK/c2b_sets/, and the same bytes as new practice sets
   pzf.jsonl.gz / pzs.jsonl.gz beside the shipped ones, because the toolkit's case runs and fits read items from its
   practice directory only (in the sandbox that is the directory of run.py's copy of the read-only toolkit). No
   shipped file is written: a name that exists and is not this entry's is refused, and the sha256 of every other file
   in that directory is compared before and after.
2. Shipped practice problems, sampled with a fixed seed: the negatives of part 2 (which also hold the other sources
   in part 1's fit) and the screen's other sources, disjoint; and 4 word problems in neither, on which one engine is
   warmed before the others start (set "warm").
3. The case's sets (sets/pool.json, sets/neg.json, sets/scr.json, sets/warm.json): every split the run uses, written
   into the case made by `wsp.case init` (which gives empty dev/holdout here).
Prints the counts; writes OUT/pool.json with the counts and the sha256 of every file written.

--topup (part 2 only): when the pool gave fewer than `c1.topup.target_positives` answers that box an option's text,
diag.py writes a plan in OUT/diag.json: the lettered kinds where the pool showed such answers, and how many fresh
puzzles of each (one number for all of them, sized from the pool's own rates, capped). Those puzzles are drawn as
above with seed "<seed>:<kind>" (gates.json c1.topup.seed, "c2b-topup", unless --seed is given), disjoint from the
pool, the screen and the shipped puzzles, written as set pzt
(source pzt_<kind>) and as the case's set "top". The start answers them like the pool; part 2 reads their answers
(c1_probe.py), part 1 never fits them. Writes OUT/topup.json.
"""
import argparse
import gzip
import hashlib
import json
import os
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c2b_common as K  # noqa: E402


def draw(gens, kind, n, seed, banned):
    rng, out, tries = random.Random(f"{seed}:{kind}"), [], 0
    from wsp import data  # noqa: PLC0415
    while len(out) < n:
        tries += 1
        if tries > 400 * max(n, 1):
            raise SystemExit(f"{kind}: the generator gives too few new puzzles ({len(out)} of {n})")
        problem, answer = gens[kind](rng)
        f = data.fingerprint(problem)
        if f in banned:
            continue
        banned.add(f)
        out.append((problem, answer, f))
    return out


def write_gz(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz:
        gz.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canon_dir():
    return Path(os.environ.get("WSP_WORK") or K.WORK) / "c2b_sets"


def others(pdir):
    """sha256 of every file in the practice directory that is not one of this entry's sets."""
    return {p.name: sha(p) for p in sorted(Path(pdir).glob("*")) if p.is_file()
            and p.name.split(".")[0] not in K.OUR_SETS}


def install(pdir, name, rows, canon):
    """rows -> canon/<name>.jsonl.gz, then the same bytes as pdir/<name>.jsonl.gz. Refuses a name that exists in pdir
    and is not this entry's (its sha256 is neither the new file's nor the one recorded at our last install)."""
    assert name in K.OUR_SETS, name
    h = write_gz(canon / f"{name}.jsonl.gz", rows)
    man = canon / "installed.json"
    rec = json.load(open(man)) if man.exists() else {}
    tgt = Path(pdir) / f"{name}.jsonl.gz"
    if tgt.exists() and sha(tgt) not in (h, rec.get(name)):
        raise SystemExit(f"{tgt} exists and is not this entry's set: refusing to overwrite it")
    tmp = tgt.with_name(f".{tgt.name}.{os.getpid()}")
    shutil.copyfile(canon / f"{name}.jsonl.gz", tmp)
    tmp.replace(tgt)
    rec[name] = h
    K.write_json(man, rec)
    return h


def make_item(tag, kind, i, p, ans):
    return {"id": f"{tag}_{kind}_{i}", "source": f"{tag}_{kind}", "task": "exact", "subject": kind, "problem": p,
            "answer": ans}


def main_pool(a, g):
    from wsp import data, puzzles  # noqa: PLC0415

    pdir = Path(a.practice_dir) if a.practice_dir else data.PRACTICE_DIR
    before = others(pdir)
    gens = puzzles.generators()
    extra = {x.split("=")[0]: int(x.split("=")[1]) for x in a.extra}
    unknown = sorted(set(extra) - set(gens))
    if unknown:
        raise SystemExit(f"not kinds of the toolkit's program: {unknown}")
    fps = data.bench_fingerprints()
    banned = set(fps) | {data.fingerprint(r["problem"]) for r in data.load("practice:bbhsynth")}
    pool, scr = [], []
    for kind in gens:  # every kind, in the toolkit's order
        for i, (p, ans, _) in enumerate(draw(gens, kind, a.per_kind + extra.get(kind, 0), a.seed or g["seed"], banned)):
            pool.append(make_item(K.POOL_TAG, kind, i, p, ans))
        for i, (p, ans, _) in enumerate(draw(gens, kind, a.screen_per_kind, a.screen_seed, banned)):
            scr.append(make_item(K.SCREEN_TAG, kind, i, p, ans))
    clash = [r["id"] for r in pool + scr if data.fingerprint(r["problem"]) in fps]
    assert not clash, f"held-out fingerprints among the drawn puzzles: {clash[:5]}"
    assert len({data.fingerprint(r["problem"]) for r in pool + scr}) == len(pool) + len(scr), "duplicate puzzles"
    pdir.mkdir(parents=True, exist_ok=True)
    canon = canon_dir()
    shas = {"pzf.jsonl.gz": install(pdir, K.POOL_TAG, pool, canon), "pzs.jsonl.gz": install(pdir, K.SCREEN_TAG, scr, canon)}
    for name in shas:  # read back: what the toolkit will read
        back = K.read_jsonl(pdir / name)
        assert all(data.fingerprint(r["problem"]) not in fps for r in back), name
    assert others(pdir) == before, "a file of the toolkit's practice directory changed"

    rng, neg, other = random.Random(g["negatives_seed"]), [], []
    for src in sorted(set(g["negatives"]) | set(g["screen_other"])):
        rows = sorted(data.load(f"practice:{src}"), key=lambda r: r["id"])
        take = rng.sample(rows, g["negatives"].get(src, 0) + g["screen_other"].get(src, 0))
        neg += [r["id"] for r in take[:g["negatives"].get(src, 0)]]
        other += [r["id"] for r in take[g["negatives"].get(src, 0):]]
    taken = set(neg) | set(other)
    warm = [r["id"] for r in sorted(data.load("practice:gsm8k_train"), key=lambda r: r["id"]) if r["id"] not in taken][:4]
    sets = {"pool": [r["id"] for r in pool], "neg": neg, "scr": [r["id"] for r in scr] + other, "warm": warm}
    ids = [i for v in sets.values() for i in v]
    assert len(ids) == len(set(ids)), "the sets overlap"
    if a.cases:
        cdir = Path(a.cases) / a.case / "sets"
        if not (cdir.parent / "case.json").exists():
            raise SystemExit(f"no case {a.case} in {a.cases}: run wsp.case init first")
        for name, v in sets.items():
            (cdir / f"{name}.json").write_text(json.dumps(v))
    by = {}
    for r in pool:
        by[r["subject"]] = by.get(r["subject"], 0) + 1
    lett = sum(K.lettered(r) for r in pool)
    res = {"pool": len(pool), "pool_by_kind": by, "pool_lettered": lett, "screen_puzzles": len(scr),
           "negatives": len(neg), "screen_other": len(other), "warm": len(warm), "sha256": shas, "practice_dir": str(pdir),
           "canonical_dir": str(canon), "shipped_files_unchanged": len(before)}
    K.write_json(Path(a.out) / "pool.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "pool_by_kind"}))


def main_topup(a, g):
    """Part 2's top-up: the plan diag.py wrote (kinds where the pool showed content in the box; puzzles per kind)."""
    from wsp import data, puzzles  # noqa: PLC0415

    plan = (json.load(open(Path(a.out) / "diag.json")).get("c1_topup") or {})
    res = {"plan": plan, "puzzles": 0}
    if not plan.get("needed") or not plan.get("kinds") or plan.get("per_kind", 0) <= 0:
        res["why"] = "no top-up: " + (plan.get("why") or "no plan")
        K.write_json(Path(a.out) / "topup.json", res)
        print(json.dumps(res))
        return
    pdir = Path(a.practice_dir) if a.practice_dir else data.PRACTICE_DIR
    before = others(pdir)
    gens = puzzles.generators()
    fps = data.bench_fingerprints()
    banned = set(fps) | {data.fingerprint(r["problem"]) for s in ("bbhsynth", K.POOL_TAG, K.SCREEN_TAG)
                         for r in data.load(f"practice:{s}")}
    top, seed = [], getattr(a, "seed", None) or g["c1"]["topup"]["seed"]
    for kind in plan["kinds"]:
        if kind not in gens:
            raise SystemExit(f"not a kind of the toolkit's program: {kind}")
        for i, (p, ans, _) in enumerate(draw(gens, kind, plan["per_kind"], seed, banned)):
            top.append(make_item(K.TOP_TAG, kind, i, p, ans))
    assert not [r for r in top if data.fingerprint(r["problem"]) in fps], "held-out fingerprints among the top-up"
    h = install(pdir, K.TOP_TAG, top, canon_dir())
    assert others(pdir) == before, "a file of the toolkit's practice directory changed"
    if a.cases:
        cdir = Path(a.cases) / a.case / "sets"
        if not (cdir.parent / "case.json").exists():
            raise SystemExit(f"no case {a.case} in {a.cases}")
        taken = {i for s in ("pool", "neg", "scr") if (cdir / f"{s}.json").exists() for i in json.load(open(cdir / f"{s}.json"))}
        assert not taken & {r["id"] for r in top}, "the top-up overlaps a set"
        (cdir / "top.json").write_text(json.dumps([r["id"] for r in top]))
    res.update({"puzzles": len(top), "by_kind": {k: plan["per_kind"] for k in plan["kinds"]}, "seed": seed, "sha256": h})
    K.write_json(Path(a.out) / "topup.json", res)
    print(json.dumps(res))


def main():
    ap = argparse.ArgumentParser()
    gates = K.load_gates()
    g = gates["pool"]
    ap.add_argument("--case", default=K.CASE)
    ap.add_argument("--topup", action="store_true", help="part 2's top-up from OUT/diag.json (after diag.py)")
    ap.add_argument("--per-kind", type=int, default=g["per_kind"])
    ap.add_argument("--screen-per-kind", type=int, default=g["screen_per_kind"])
    ap.add_argument("--extra", nargs="*", default=[], help="kind=N: N more pool puzzles of that kind")
    ap.add_argument("--seed", default=None, help="seed of the draw (default: gates.json pool.seed for the pool, "
                    "c1.topup.seed for --topup; a practice read before the run uses its own)")
    ap.add_argument("--screen-seed", default=g["screen_seed"])
    ap.add_argument("--practice-dir", help="where the sets are installed (default: the toolkit's practice dir)")
    ap.add_argument("--cases", default=os.environ.get("WSP_CASES"), help="case records (default $WSP_CASES)")
    ap.add_argument("--out", default=str(K.OUT))
    a = ap.parse_args()
    if a.topup:
        main_topup(a, gates)
    else:
        main_pool(a, g)


if __name__ == "__main__":
    main()
