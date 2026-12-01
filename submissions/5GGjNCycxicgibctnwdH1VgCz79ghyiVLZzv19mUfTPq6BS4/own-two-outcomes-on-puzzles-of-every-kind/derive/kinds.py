#!/usr/bin/env python3
"""A habit inside a kind of puzzle: the start's own right answers preferred over its own wrong answers to fresh puzzles
of the toolkit's kinds, kind by kind, and read on puzzles no fit has seen.

  kinds.py chain --task task.json [--gpus 0,1,2,3]   everything below in order, as one resumable job (LOG.txt)
  kinds.py place                                     the start's model where the toolkit's fitter looks for it
  kinds.py pool [--pool 150] [--screen 80]           fresh puzzles of every kind -> the splits puzpool and puzscreen
  kinds.py rows [--hold 20] [--anchors 200]          the pool's answers by kind; the fit's hold rows and anchors
  kinds.py fit --name P --runs ... --anchor ...      four fits side by side, averaged -> the model <name>_d1
  kinds.py read --name P_d1                          the screen by kind, paired with the start -> results/<name>__screen.json
  kinds.py check --name P_d1                         dev by family, paired with the start -> results/<name>__devcheck.json
  kinds.py report --name P_d1                        REPORT.md as a draft: every table this job measured

The puzzles are written in the run by the toolkit's own generators (wsp.puzzles: each puzzle is posed and solved by a
program, so its answer is exact) from a seed of this entry; none is a practice puzzle or a benchmark question (the
toolkit's fingerprints). The start answers every pool puzzle POOL_N times. Where it answers one puzzle both right and
wrong, a right and a wrong answer are a pair: the fit (the toolkit's `wsp.fit`, objective pairs: a preference of the
right answer over the wrong one against the starting model, plus the right answer's own likelihood) reads the first
WINDOW tokens of each and moves one gain per MLP unit and per attention head in the layers LAYERS. Puzzles of every
kind that the start answers right every time are held (a KL to the start on its own answer), as are its right answers
to the other families. Nothing is learnt from a reference solution: the program's answer only says which of the
start's own answers is right.

Everything is by problem: a problem's score is the share of its answers that are right (an answer cut at the limit is
wrong); a gain is the mean over problems of edit - start, its error the standard error of that mean."""
import argparse
import collections
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import gen
import run

SEED = "kinds-1"            # the seed of this entry's puzzles
POOL, SCREEN = 150, 80      # fresh puzzles a kind: answered for the fit / read before and after, never fitted
POOL_N, SCREEN_N = 4, 2     # answers a pool puzzle / a screen puzzle
HOLD = 20                   # puzzles a kind, answered right every time, that enter the fit as hold rows
ANCHORS = 200               # problems of the other families whose right answer is an anchor
WINDOW, LAYERS = 2048, "4-21"   # the tokens of an answer the preference reads; the layers it moves
SEEDS, FRAC, PASSES, LR = 4, 0.8, 1.0, 0.002    # fits side by side, each on a random share of the puzzles; one pass
DEV_N = 1                   # answers a dev problem, for the start and for the edit (same seeds)
GAIN, DOWN = 2.0, 5.0       # delivery rule: all screen puzzles up by GAIN points beyond 2 SE; no kind down by DOWN beyond 2 SE
MIN_PAIRS = 100             # fewer pairs than this: the start has no such habit, nothing is fitted
RESERVE_MIN = 40            # the run's last minutes: the report and the upload
OTHERS = ("gsm8k", "math", "mmlupro", "mmlucf", "musr", "ifsynth", "tuluif")   # the other families (their answers' source)


def ok(r):
    return bool(r["correct"]) and not r.get("cut")


def by_problem(rows):
    d = collections.defaultdict(list)
    for r in rows:
        d[(r["source"], r["id"])].append(ok(r))
    return {k: sum(v) / len(v) for k, v in d.items()}


def mean_se(xs):
    n = len(xs)
    m = sum(xs) / n
    return m, (math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n) if n > 1 else float("nan"))


def kind_of():
    """id -> kind, for this case's fresh puzzles and the practice puzzles."""
    from wsp import data
    return {i: it["subject"] for i, it in (data.by_id() | run.derived_items()).items() if it.get("source") == "bbhsynth"}


# ------------------------------------------------------------------------------------------------- the puzzles
def cmd_pool(a):
    from wsp import data, puzzles
    from wsp.common import write_jsonl
    sp = run.W() / "sets.json"
    sets = json.loads(sp.read_text())
    if sets["bbhsynth"].get("puzpool"):
        run.log(f"pool: already written ({len(sets['bbhsynth']['puzpool'])} pool puzzles, {len(sets['bbhsynth']['puzscreen'])} screen puzzles)")
        return
    fps = set(data.bench_fingerprints())
    seen = {data.fingerprint(r["problem"]) for r in data.load("practice:bbhsynth")}
    rows, pool, screen, short = [], [], [], []
    for task, g in puzzles.generators().items():
        rng, got, tries = random.Random(f"{SEED}:{task}"), [], 0
        while len(got) < a.pool + a.screen and tries < 200000:
            tries += 1
            problem, answer = g(rng)
            f = data.fingerprint(problem)
            if f in fps or f in seen:       # a practice puzzle, a benchmark question, or one drawn already
                continue
            seen.add(f)
            i = f"fresh_{task}_{len(got)}"
            got.append(i)
            rows.append({"id": i, "source": "bbhsynth", "task": "exact", "subject": task, "problem": problem, "answer": answer})
        screen += got[:a.screen]
        pool += got[a.screen:]
        if len(got) < a.pool + a.screen:
            short.append(f"{task} {len(got)}")
    old = [r for r in run.derived_items().values() if not r["id"].startswith("fresh_")]
    write_jsonl(run.W() / "derived.jsonl", old + rows)
    sets["bbhsynth"]["puzpool"], sets["bbhsynth"]["puzscreen"] = pool, screen
    sp.write_text(json.dumps(sets, indent=1))
    run.log(f"pool: {len(pool)} pool puzzles and {len(screen)} screen puzzles of {len(puzzles.generators())} kinds written "
            f"(seed {SEED}; none a practice puzzle or a benchmark question)" + (f"; fewer than asked: {', '.join(short)}" if short else ""))


def cmd_rows(a):
    """The pool's answers by kind, and the fit's other rows: hold rows (runs/parent__puzhold.jsonl, source 'bbhhold')
    and the other families' anchors (runs/parent__fit.anch.jsonl)."""
    kind = kind_of()
    by = collections.defaultdict(list)
    for r in gen.read_jsonl(run.run_path("parent", "puzpool")):
        by[r["id"]].append(r)
    kinds = collections.defaultdict(list)
    for i, rs in sorted(by.items()):
        kinds[kind[i]].append(rs)
    res, right = {}, collections.defaultdict(list)
    for k, v in kinds.items():
        n_ok = [sum(map(ok, rs)) for rs in v]
        res[k] = {"puzzles": len(v), "right": sum(n_ok) / sum(len(rs) for rs in v),
                  "both": sum(1 for rs, n in zip(v, n_ok) if 0 < n < len(rs)),
                  "pairs": sum(min(n, len(rs) - n, 2) for rs, n in zip(v, n_ok)),
                  "always_right": sum(1 for rs, n in zip(v, n_ok) if n == len(rs))}
        right[k] = [rs[0] for rs, n in zip(v, n_ok) if n == len(rs)]
    rng = random.Random(f"{SEED}:hold")
    n_hold = 0
    with open(run.W() / "runs" / "parent__puzhold.jsonl", "w") as f:
        for k in sorted(right):
            for r in rng.sample(right[k], min(a.hold, len(right[k]))):
                f.write(json.dumps({**r, "source": "bbhhold"}) + "\n")
                n_hold += 1
    others = collections.defaultdict(list)
    for r in gen.read_jsonl(run.run_path("parent", "fit")):
        if r["source"] in OTHERS and ok(r):
            others[r["id"]].append(r)
    ids = rng.sample(sorted(others), min(a.anchors, len(others)))
    with open(run.W() / "runs" / "parent__fit.anch.jsonl", "w") as f:
        for i in ids:
            f.write(json.dumps(others[i][0]) + "\n")
    res["_all"] = {"pairs": sum(v["pairs"] for v in res.values()), "hold": n_hold, "anchors": len(ids)}
    (run.W() / "kinds_pool.json").write_text(json.dumps(res, indent=1))
    lines = ["| kind | pool puzzles | answers right | puzzles answered both right and wrong | pairs at most | right every time |", "|---|---|---|---|---|---|"]
    lines += [f"| {k} | {v['puzzles']} | {100 * v['right']:.1f}% | {v['both']} | {v['pairs']} | {v['always_right']} |"
              for k, v in sorted(res.items(), key=lambda kv: kv[1].get("right", 9)) if k != "_all"]
    run.log("\n" + "\n".join(lines))
    run.log(f"rows: {res['_all']['pairs']} pairs at most; {n_hold} hold rows; {len(ids)} anchors of the other families")


# ------------------------------------------------------------------------------------------------- the fit
def cmd_place(a):
    """The start's model (built at setup) where `wsp.fit` looks for the case's start, with the toolkit's mark of what it
    was built from: four fitters started side by side would otherwise each build it again on the CPU."""
    from wsp import case as C
    from wsp.common import MODELS
    spec = C._spec_of(run.CASE, C.BASE)
    if spec is None:
        run.log("place: the start is the base itself: nothing to place")
        return
    dst, digest = MODELS / f"{run.CASE}__base", C._sources_digest(spec)
    mark = dst / "wsp_sources.sha256"
    if not (mark.exists() and mark.read_text() == digest):
        tmp = dst.with_name(f".{dst.name}.copy")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(run.model_dir("parent"), tmp, symlinks=True)
        (tmp / mark.name).write_text(digest)
        if dst.exists():
            shutil.rmtree(dst)
        tmp.rename(dst)
    t = time.time()
    run.log(f"place: the start for the fitter at {C.model_path(run.CASE, C.BASE)} ({time.time() - t:.0f} s)")


def register():
    """Make this case's fresh puzzles known to the toolkit's lookup of practice problems by id (in this process)."""
    from wsp import data
    extra, orig = run.derived_items(), data.by_id
    data.by_id = lambda spec="practice:all": ({**orig(spec), **extra} if spec == "practice:all" else orig(spec))


def cmd_wspfit(argv):
    """The toolkit's fitter in this process, with this case's fresh puzzles known to its loader (it reads practice
    problems by id; the fresh puzzles are problems of the practice kind written in the run)."""
    from wsp import fit
    register()
    sys.argv = ["wsp.fit", *argv]
    fit.main()


def cmd_fit(a):
    from wsp import common
    from wsp.edits import build
    runs = common.RUNS / run.CASE
    runs.mkdir(parents=True, exist_ok=True)
    for tag in a.runs:
        src, link = run.W() / "runs" / f"{tag}.jsonl", runs / f"{tag}.jsonl"
        if not src.exists():
            raise SystemExit(f"fit: no run {tag}")
        if not link.exists():
            os.symlink(src, link)
    logs = run.W() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    me = os.path.abspath(__file__)
    fits = [f"{a.name}_s{i}" for i in range(len(a.gpus))]
    procs = []
    for i, (g, name) in enumerate(zip(a.gpus, fits)):
        cmd = [sys.executable, me, "wspfit", "run", run.CASE, name, "--runs", *a.runs, "--objective", "pairs", "--seed", str(i),
               "--frac", str(FRAC), "--epochs", str(a.passes), "--lr", str(LR), "--window", str(WINDOW), "--layers", LAYERS,
               "--anchor", *a.anchor, "--anchor-n", str(a.anchor_n)]
        procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)},
                                      stdout=open(logs / f"{name}.log", "w"), stderr=subprocess.STDOUT))
    bad = [f for f, p in zip(fits, procs) if p.wait() != 0]
    if bad:
        raise SystemExit(f"fit: {bad} failed (logs in {logs})")
    name = f"{a.name}_d1"
    subprocess.run([sys.executable, me, "wspfit", "spec", run.CASE, name, "--fits", *fits, "--dose", "1"], check=True)
    run.fresh_model(name, run.case_dir() / "edits" / f"{name}.json", build)
    counts = next((json.loads(line) for line in (logs / f"{fits[0]}.log").read_text().splitlines() if line.startswith('{"answers"')), {})
    run.log(f"fit: {name} = mean of {len(fits)} fits ({counts.get('examples')} examples in the first: "
            f"{json.dumps(counts.get('by_source'))}); model {run.model_dir(name)}")


# ------------------------------------------------------------------------------------------------- the readings
def cmd_read(a):
    """The screen (fresh puzzles no fit saw), paired with the start by puzzle, by kind -> results/<name>__screen.json
    with the delivery rule's verdict on it."""
    kind = kind_of()
    ps, es = by_problem(gen.read_jsonl(run.run_path("parent", "puzscreen"))), by_problem(gen.read_jsonl(run.run_path(a.name, "puzscreen")))
    common = sorted(k for k in es if k in ps)
    m, se = mean_se([es[k] - ps[k] for k in common])
    res = {"puzzles": len(common), "start": sum(ps[k] for k in common) / len(common), "edit": sum(es[k] for k in common) / len(common),
           "gain": m, "se": se, "kinds": {}, "down": []}
    for kd in sorted({kind[i] for _, i in common}):
        ks = [k for k in common if kind[k[1]] == kd]
        km, kse = mean_se([es[k] - ps[k] for k in ks])
        res["kinds"][kd] = {"n": len(ks), "start": sum(ps[k] for k in ks) / len(ks), "edit": sum(es[k] for k in ks) / len(ks), "gain": km, "se": kse}
        if 100 * km <= -DOWN and km <= -2 * kse:
            res["down"].append(kd)
    res["passes"] = bool(100 * m >= GAIN and m >= 2 * se and not res["down"])
    (run.W() / "results").mkdir(exist_ok=True)
    (run.W() / "results" / f"{a.name}__screen.json").write_text(json.dumps(res, indent=1))
    lines = [f"| {a.name} on the screen, by kind | puzzles | start -> edit | gain ± SE |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['n']} | {100 * v['start']:.1f}% -> {100 * v['edit']:.1f}% | {100 * v['gain']:+.1f} ± {100 * v['se']:.1f} |"
              for k, v in sorted(res["kinds"].items(), key=lambda kv: kv[1]["start"])]
    lines.append(f"| all | {len(common)} | {100 * res['start']:.1f}% -> {100 * res['edit']:.1f}% | {100 * m:+.1f} ± {100 * se:.1f} |")
    run.log("\n" + "\n".join(lines))
    run.log(f"read: {a.name} on the screen: {'PASSES' if res['passes'] else 'FAILS'} (all puzzles {100 * m:+.1f} ± {100 * se:.1f}, needed "
            f"+{GAIN:g} beyond 2 SE; kinds down by {DOWN:g} beyond 2 SE: {', '.join(res['down']) or 'none'})")


def cmd_check(a):
    """Dev by family, paired with the start by problem (same seeds) -> results/<name>__devcheck.json: passes when no
    family is worse than the start beyond 2 SE."""
    ps, es = by_problem(gen.read_jsonl(run.run_path("parent", a.split))), by_problem(gen.read_jsonl(run.run_path(a.name, a.split)))
    common = sorted(k for k in es if k in ps)
    res = {"families": {}, "worse": []}
    for fam in sorted({k[0] for k in common}) + ["all"]:
        ks = [k for k in common if fam == "all" or k[0] == fam]
        m, se = mean_se([es[k] - ps[k] for k in ks])
        res["families"][fam] = {"n": len(ks), "start": sum(ps[k] for k in ks) / len(ks), "edit": sum(es[k] for k in ks) / len(ks), "gain": m, "se": se}
        if fam != "all" and m < 0 and m < -2 * se:
            res["worse"].append(fam)
    res["passes"] = not res["worse"]
    (run.W() / "results").mkdir(exist_ok=True)
    (run.W() / "results" / f"{a.name}__devcheck.json").write_text(json.dumps(res, indent=1))
    lines = [f"| {a.name} on {a.split}, by family | problems | start -> edit | gain ± SE |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['n']} | {100 * v['start']:.1f}% -> {100 * v['edit']:.1f}% | {100 * v['gain']:+.1f} ± {100 * v['se']:.1f} |"
              for k, v in res["families"].items()]
    run.log("\n" + "\n".join(lines))
    run.log(f"check: {a.name} on {a.split}: {'PASSES' if res['passes'] else 'FAILS'} (families worse beyond 2 SE: {', '.join(res['worse']) or 'none'})")


def cmd_report(a):
    """REPORT.md as a draft: every table this job measured (the pool by kind, the fit's rows, the screen by kind, dev by
    family) and the verdicts. What was targeted and why, and what did not work, are added by hand."""
    w = run.W()
    parts = [f"# REPORT: edit `{a.name}` of case `{run.CASE}`", "",
             "(Draft assembled by `kinds.py report`: tables as measured. Add what was targeted and why, what did not work, and "
             "anything that deviated from the method.)", ""]
    if (w / "kinds_pool.json").exists():
        pool = json.loads((w / "kinds_pool.json").read_text())
        parts += ["## The start's own answers to the pool of fresh puzzles, by kind", "",
                  "| kind | pool puzzles | answers right | puzzles answered both right and wrong | pairs at most | right every time |",
                  "|---|---|---|---|---|---|"]
        parts += [f"| {k} | {v['puzzles']} | {100 * v['right']:.1f}% | {v['both']} | {v['pairs']} | {v['always_right']} |"
                  for k, v in sorted(pool.items(), key=lambda kv: kv[1].get("right", 9)) if k != "_all"]
        parts += ["", f"Pairs at most {pool['_all']['pairs']}; hold rows {pool['_all']['hold']}; anchors of the other families {pool['_all']['anchors']}.", ""]
    logs = sorted((w / "logs").glob(f"{a.name.rsplit('_d', 1)[0]}_s*.log")) if (w / "logs").exists() else []
    for f in logs:
        counts = next((json.loads(line) for line in f.read_text().splitlines() if line.startswith('{"answers"')), None)
        if counts:
            parts += [f"Fit `{f.stem}`: {counts.get('examples')} examples ({json.dumps(counts.get('by_source'))}), {counts.get('too_long')} too long.", ""]
    scr = w / "results" / f"{a.name}__screen.json"
    if scr.exists():
        r = json.loads(scr.read_text())
        parts += [f"## `{a.name}` on the screen (fresh puzzles no fit saw), paired with the start by puzzle", "",
                  "| kind | puzzles | start -> edit | gain ± SE |", "|---|---|---|---|"]
        parts += [f"| {k} | {v['n']} | {100 * v['start']:.1f}% -> {100 * v['edit']:.1f}% | {100 * v['gain']:+.1f} ± {100 * v['se']:.1f} |"
                  for k, v in sorted(r["kinds"].items(), key=lambda kv: kv[1]["start"])]
        parts += [f"| all | {r['puzzles']} | {100 * r['start']:.1f}% -> {100 * r['edit']:.1f}% | {100 * r['gain']:+.1f} ± {100 * r['se']:.1f} |", "",
                  f"Rule (+{GAIN:g} over all puzzles beyond 2 SE; no kind down by {DOWN:g} beyond 2 SE): "
                  f"{'passes' if r['passes'] else 'fails'}; kinds down: {', '.join(r['down']) or 'none'}.", ""]
    dev = w / "results" / f"{a.name}__devcheck.json"
    if dev.exists():
        r = json.loads(dev.read_text())
        parts += [f"## `{a.name}` on dev, paired with the start by problem (same seeds)", "", "| family | problems | start -> edit | gain ± SE |", "|---|---|---|---|"]
        parts += [f"| {k} | {v['n']} | {100 * v['start']:.1f}% -> {100 * v['edit']:.1f}% | {100 * v['gain']:+.1f} ± {100 * v['se']:.1f} |"
                  for k, v in r["families"].items()]
        parts += ["", f"Rule (no family worse than the start beyond 2 SE): {'passes' if r['passes'] else 'fails'}; worse: {', '.join(r['worse']) or 'none'}.", ""]
    if (w / "LOG.txt").exists():
        last = [line for line in (w / "LOG.txt").read_text().splitlines() if line.startswith("CHAIN DONE")]
        parts += ["## The job's last line", "", last[-1] if last else "(the job has not ended)", ""]
    (w / "REPORT.md").write_text("\n".join(parts))
    print(w / "REPORT.md")


# ------------------------------------------------------------------------------------------------- the chain
def _run(script, args):
    """One command of run.py or of this file in its own process -> exit code."""
    return subprocess.run([sys.executable, str(Path(__file__).resolve().parent / script), *map(str, args)]).returncode


def cmd_chain(a):
    """Everything in METHOD's order as one job (start it detached; follow LOG.txt). A step whose output exists is not
    run again: after a stop, start the chain again. It ends with a line `CHAIN DONE: ...` that names the edit to
    deliver, or says that nothing passed; with --deliver a passing edit is then uploaded by the chain itself (a last
    line `chain: delivery by the chain itself: ...` says whether it was)."""
    a.task = str(Path(a.task).resolve())
    os.chdir(Path(a.task).parent)
    run.W().mkdir(parents=True, exist_ok=True)
    sp = run.W() / "kinds_chain.json"
    state = json.loads(sp.read_text()) if sp.exists() else {}
    deadline = run._deadline(state, a.hours)
    sp.write_text(json.dumps(state, indent=1))
    left = lambda: (deadline - time.time()) / 60  # noqa: E731
    all_g = ",".join(map(str, a.gpus))
    run.log(f"chain: started with {left():.0f} min left (deadline {time.strftime('%H:%M UTC', time.gmtime(deadline))}); GPUs {all_g}")
    if left() < RESERVE_MIN:
        run.log(f"CHAIN DONE: nothing started, {left():.0f} min left: the last {RESERVE_MIN} are for the report and the upload")
        return

    def step(name, script, args, need=0):
        """Run a step unless less than `need` + RESERVE_MIN minutes are left -> exit code, or None when not started."""
        if left() < RESERVE_MIN + need:
            run.log(f"chain: {name} not started: {left():.0f} min left (it needs about {need}, and the last {RESERVE_MIN} are for the report and the upload)")
            return None
        t0 = time.time()
        run.log(f"chain: {name} starts ({left():.0f} min left)")
        rc = _run(script, args)
        state.setdefault("minutes", {})[name] = round((time.time() - t0) / 60, 1)
        sp.write_text(json.dumps(state, indent=1))
        run.log(f"chain: {name} ended, exit {rc}, {(time.time() - t0) / 60:.0f} min ({left():.0f} min left)")
        return rc

    def done(msg):
        run.log(f"CHAIN DONE: {msg}")

    def result(name, what):
        p = run.W() / "results" / f"{name}__{what}.json"
        return json.loads(p.read_text()) if p.exists() else None

    # 1. the case and the start's model
    if not (run.case_dir() / "case.json").exists():
        path, why = run.start_choice(a.task)
        run.log(f"chain: START {path or 'the base'} ({why})")
        if step("setup", "run.py", ["setup", "--task", a.task] + (["--parent", path] if path else [])) != 0:
            raise SystemExit("chain: setup failed")
    if step("place", "kinds.py", ["place"]) != 0:
        raise SystemExit("chain: the start's model could not be placed for the fitter")
    # 2. the start's own answers: the other families (anchors, and dev to compare with), the fresh puzzles
    for name, split, n in (("answers-fit", "fit", 1), ("answers-dev", "dev", DEV_N)):
        if not run.run_path("parent", split).exists():
            if step(name, "run.py", ["traces", "--split", split, "--n", n, "--gpus", all_g]) != 0:
                raise SystemExit(f"chain: the start's answers on {split} did not come out")
    if step("pool", "kinds.py", ["pool", "--pool", POOL, "--screen", SCREEN]) != 0:
        raise SystemExit("chain: the fresh puzzles could not be written")
    for name, split, n in (("answers-pool", "puzpool", POOL_N), ("answers-screen", "puzscreen", SCREEN_N)):
        if not run.run_path("parent", split).exists():
            if step(name, "run.py", ["traces", "--split", split, "--n", n, "--gpus", all_g]) != 0:
                raise SystemExit(f"chain: the start's answers on {split} did not come out")
    # 3. the rows of the fit; 4. the fit
    if step("rows", "kinds.py", ["rows", "--hold", HOLD, "--anchors", ANCHORS]) != 0:
        raise SystemExit("chain: the fit's rows could not be written")
    pool = json.loads((run.W() / "kinds_pool.json").read_text())["_all"]
    if pool["pairs"] < MIN_PAIRS:
        return done(f"nothing to deliver: the start answers only {pool['pairs']} pool puzzles both right and wrong (fewer than {MIN_PAIRS} pairs): "
                    "it has no such habit to prefer")
    P = "P_d1"
    if not (run.case_dir() / "edits" / f"{P}.json").exists():
        if step("fit", "kinds.py", ["fit", "--name", "P", "--runs", "parent__puzpool", *(["parent__puzhold"] if HOLD else []), "parent__fit.anch",
                                    "--anchor", *OTHERS, *(["bbhhold"] if HOLD else []), "--anchor-n", pool["hold"] + pool["anchors"],
                                    "--passes", PASSES, "--gpus", all_g], need=20) != 0:
            return done("nothing to deliver: the fit did not come out (its logs are in logs/P_s*.log)")
    # 5. the screen, then dev
    if not run.run_path(P, "puzscreen").exists():
        step("screen", "run.py", ["traces", "--model", P, "--split", "puzscreen", "--n", SCREEN_N, "--gpus", all_g], need=10)
    if run.run_path(P, "puzscreen").exists() and result(P, "screen") is None:
        step("read", "kinds.py", ["read", "--name", P])
    scr = result(P, "screen")
    if scr is None:
        return done("nothing to deliver: the edit was not read on the screen in time")
    if not scr["passes"]:
        return done(f"nothing to deliver: on the screen the edit reads {100 * scr['gain']:+.1f} ± {100 * scr['se']:.1f} over all puzzles "
                    f"(kinds down: {', '.join(scr['down']) or 'none'}): the rule asks +{GAIN:g} beyond 2 SE and no kind down by {DOWN:g} beyond 2 SE")
    if not run.run_path(P, "dev").exists():
        step("dev", "run.py", ["traces", "--model", P, "--split", "dev", "--n", DEV_N, "--gpus", all_g], need=20)
    if run.run_path(P, "dev").exists() and result(P, "devcheck") is None:
        step("check", "kinds.py", ["check", "--name", P])
    dev = result(P, "devcheck")
    if dev is None:
        return done("nothing to deliver: the edit was not read on dev in time (the screen alone does not show what it costs the other families)")
    if not dev["passes"]:
        return done(f"nothing to deliver: on dev {', '.join(dev['worse'])} worse than the start beyond 2 SE")
    done(f"deliver {P} (screen {100 * scr['gain']:+.1f} ± {100 * scr['se']:.1f} over {scr['puzzles']} fresh puzzles; dev: no family worse beyond 2 SE, "
         f"all {100 * dev['families']['all']['gain']:+.1f} ± {100 * dev['families']['all']['se']:.1f})")
    if getattr(a, "deliver", False):
        # The chain's own delivery, so that a passing edit is uploaded even if nobody comes back to the job: the report
        # as measured, the package, the organizer's admission check, the upload. A later `run.py deliver` with a
        # completed REPORT.md replaces the upload.
        rc = _run("kinds.py", ["report", "--name", P])
        rc = rc or _run("run.py", ["deliver", "--name", P, "--task", a.task])
        run.log(f"chain: delivery by the chain itself: UPLOADED {P} with the report as measured; complete REPORT.md and deliver again to replace it"
                if rc == 0 else
                f"chain: delivery by the chain itself: NOT uploaded (exit {rc}); run `kinds.py report --name {P}` and `run.py deliver --name {P} --task task.json` by hand")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "wspfit":
        return cmd_wspfit(sys.argv[2:])
    gp = lambda s: [int(x) for x in str(s).split(",")]  # noqa: E731
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("chain")
    s.add_argument("--task", default="task.json"); s.add_argument("--gpus", type=gp, default=[0, 1, 2, 3]); s.add_argument("--hours", type=float, default=6.0)
    s.add_argument("--deliver", action="store_true", help="when the edit passes, the chain reports, packages, checks and uploads it by itself")
    sub.add_parser("place")
    s = sub.add_parser("pool"); s.add_argument("--pool", type=int, default=POOL); s.add_argument("--screen", type=int, default=SCREEN)
    s = sub.add_parser("rows"); s.add_argument("--hold", type=int, default=HOLD); s.add_argument("--anchors", type=int, default=ANCHORS)
    s = sub.add_parser("fit")
    s.add_argument("--name", required=True); s.add_argument("--runs", nargs="+", required=True); s.add_argument("--anchor", nargs="+", required=True)
    s.add_argument("--anchor-n", type=int, default=ANCHORS); s.add_argument("--passes", type=float, default=PASSES)
    s.add_argument("--gpus", type=gp, default=list(range(SEEDS)))
    s = sub.add_parser("read"); s.add_argument("--name", required=True)
    s = sub.add_parser("check"); s.add_argument("--name", required=True); s.add_argument("--split", default="dev")
    s = sub.add_parser("report"); s.add_argument("--name", required=True)
    a = ap.parse_args()
    {"chain": cmd_chain, "place": cmd_place, "pool": cmd_pool, "rows": cmd_rows, "fit": cmd_fit, "read": cmd_read, "check": cmd_check, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
