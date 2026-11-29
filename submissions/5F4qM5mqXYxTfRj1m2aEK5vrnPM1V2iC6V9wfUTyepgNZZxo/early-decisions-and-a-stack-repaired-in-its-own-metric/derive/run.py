"""The whole run as one ordered, resumable script on 4 GPUs. Run it in the task's work directory (the one holding
task.json and the task's starts as <sid>/edit/):

  python submission/derive/run.py --upload        # as a background job; exit code 3 = "run me again" (job time)
  python submission/derive/run.py --status        # which steps are done

The start is the declared parent's model. Three gain layers are fitted on it, each on the start's own practice answers
(word own-outcome P, word question guidance Q, maths early decisions E), composed with the closed-form closing fix of the
word layers (stack S), and S is repaired by derive/proj_fix.py: the start's own right puzzle answers come back while what S
newly solves on word and maths problems is held, the change taken in the metric of S's own behaviour (edit X). X is
uploaded as soon as it exists and again with its readings. Every step writes its output once and is skipped when run again;
a job stops between steps before MAX_JOB minutes (one background job of the agent lasts at most 60 minutes) and the next
call goes on; the long steps (branches, fits, repair) run detached and are waited for across jobs. Time guards read the
run's deadline (/etc/axonry-deadline, else task.json -> run.deadline)."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

D = Path(__file__).resolve().parent
SUB = D.parent
WORK = Path(os.environ.get("WSP_WORK", "/workspace/work/wsp"))
CASES = Path(os.environ.get("WSP_CASES", "/workspace/work/cases"))
TASK = Path("task.json")
PROFILE, CASE = "qwen35-0.8b-think", "main"
PRACTICE = ["gsm8k_train", "math_train", "mmlupro", "ifsynth", "tuluif", "bbhsynth"]

# --- parameters (METHOD.md section 3) ---
SIZES = {"full": {"wpool": 1000, "wdev": 160, "mpool": 600, "mdev": 100, "phold": 30, "pdev": 40, "idev": 120, "cdev": 120, "sw": 480, "bprob": 165},
         "short": {"wpool": 800, "wdev": 120, "mpool": 480, "mdev": 80, "phold": 30, "pdev": 32, "idev": 100, "cdev": 100, "sw": 400, "bprob": 130},
         # a wiring test of this script on a few problems (AX_SIZE=tiny); never used by a run
         "tiny": {"wpool": 40, "wdev": 8, "mpool": 24, "mdev": 6, "phold": 2, "pdev": 2, "idev": 8, "cdev": 8, "sw": 16, "bprob": 6}}
P_FIT = ["--layers", "4-21", "--heads", "--beta", "0.1", "--nll-w", "0.2", "--max-pairs", "2", "--allow-think",
         "--window", "2048", "--epochs", "2", "--accum", "4", "--lr", "0.002", "--seed", "1", "--max-len", "12288"]
Q_FIT = ["--carrier", "gains", "--mismatch", "--layers", "4-21", "--lr", "2e-3", "--accum", "4", "--max-gen", "6144",
         "--max-problems", "250", "--holdout-frac", "0.15", "--eval-every", "250", "--eval-pairs", "100"]
# the early-decision layer: restarts of the start's own maths answers from 10 / 25 / 50% of their thinking (the published
# branch tool), preference of the continuations that end right, read on the first 2,048 tokens after the cut
B_CUT = ["--right", "1", "--wrong", "1", "--min-think", "3000", "--fracs", "0.1,0.25,0.5", "--j", "4", "--salt", "ed1"]
E_FIT = P_FIT + ["--holdout-frac", "0.2", "--eval-every", "300"]
FIX = ["--rounds", "3", "--ridge", "1e-3", "--levels-fix", "256", "--mode", "margin"]
# the repair of the whole stack (derive/proj_fix.py; METHOD.md section 4)
X_FIX = ["--lean", "--win", "1024", "--bp-max-ctx", "2600", "--n-pz", "480", "--rounds", "4", "--w-hold", "2.0", "--fisher-lam", "1000",
         "--fisher-n", "120", "--fisher-win", "768", "--fisher-ctx", "2600", "--pz-boost", "geometric_shapes:3",
         "logical_deduction_seven_objects:3", "logical_deduction_five_objects:2", "object_counting:2"]

# --- planned minutes (4 x RTX 4090; METHOD.md section 6 says where each figure comes from) ---
EST = {"build": 12, "wpool_half": {"full": 16, "short": 13, "tiny": 3}, "mpool": {"full": 42, "short": 34, "tiny": 3},
       "branch": {"full": 72, "short": 52, "tiny": 4}, "fits": 50, "fix": 14, "stack": {"full": 40, "short": 33, "tiny": 6},
       "xfix": 32, "check": 15, "floors": 12, "maths": 14, "word": 12, "upload": 15}
X_MIN_PUZZLES = -1.0     # the repaired stack replaces the first upload only with a puzzle reading of at least this
MAX_JOB = 52
T0 = time.time()
PEND = None


def task():
    return json.loads(TASK.read_text()) if TASK.exists() else {}


def minutes_left():
    p = Path("/etc/axonry-deadline")
    dl = int(p.read_text().strip()) if p.exists() else task().get("run", {}).get("deadline")
    return (dl - time.time()) / 60 if dl else float("inf")


def log(msg):
    print(f"[run {time.strftime('%H:%M:%S', time.gmtime())}, {minutes_left():.0f} min left] {msg}", flush=True)


def progress(line):
    """PROGRESS.md: its first line is the run's public status (one sentence)."""
    p = Path("PROGRESS.md")
    rest = p.read_text().splitlines()[1:] if p.exists() else []
    p.write_text("\n".join([line] + rest[-40:] + [f"- {time.strftime('%H:%M', time.gmtime())}Z {line}"]) + "\n")


def gate(minutes, step):
    """Stop between steps when this job would run past MAX_JOB minutes; the next call resumes here."""
    used = (time.time() - T0) / 60
    if used + minutes > MAX_JOB:
        wait_pending()
        log(f"job time: {used:.0f} min used, `{step}` needs {minutes}: stopping here, run me again to continue")
        sys.exit(3)


def run(cmd, env=None, check=True):
    cmd = [str(c) for c in cmd]
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=check, env={**os.environ, **(env or {})}).returncode


def out(cmd):
    return subprocess.run([str(c) for c in cmd], check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]


def parallel(cmds, logs=None):
    """One command per GPU, each pinned to its GPU with its own kernel cache; fails if any fails."""
    procs = []
    for g, cmd in enumerate(cmds):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "TRITON_CACHE_DIR": str(WORK / f"triton-{g}")}
        print(f"+ [GPU {g}] " + " ".join(map(str, cmd)), flush=True)
        f = open(logs[g], "w") if logs else None
        procs.append(subprocess.Popen([str(c) for c in cmd], env=env, stdout=f, stderr=subprocess.STDOUT if f else None))
    bad = [g for g, p in enumerate(procs) if p.wait() != 0]
    if bad:
        raise SystemExit(f"jobs failed on GPUs {bad}: read their logs, then run again to retry them")


def model_path(m):
    return out([sys.executable, "-c", f"from wsp import case as C; print(C.model_path({CASE!r}, {m!r}))"])


def edits():
    return CASES / CASE / "edits"


def parent_ref():
    return os.path.relpath(CASES / CASE / json.loads((CASES / CASE / "case.json").read_text())["parent"], edits())


def has(p):
    p = Path(p)
    return p.exists() and p.stat().st_size > 0


def limit():
    return task().get("limits", {}).get("max_payload_bytes", 4194304)


def rows(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def write_rows(p, rs):
    tmp = Path(f"{p}.tmp")
    with open(tmp, "w") as f:
        for r in rs:
            f.write(json.dumps(r) + "\n")
    tmp.rename(p)


def sample(model, set_name, name, n, salt, gpus=None):
    run([sys.executable, D / "ec" / "samp.py", CASE, model, set_name, "--name", name, "--n", n, "--salt", salt],
        env={"CUDA_VISIBLE_DEVICES": gpus} if gpus else None)


def wait_pending():
    global PEND
    if PEND is None:
        return
    p, marker, name = PEND
    PEND = None
    if p.wait() != 0:
        raise SystemExit(f"the check / upload of {name} failed: read its output above")
    marker.write_text(time.strftime("%H:%M:%SZ", time.gmtime()))
    log(f"{name}: checked" + (" and uploaded" if "uploaded" in marker.name else ""))


def deliver(name, notes, on, tag):
    """Package -> payload check -> axonry-check -> upload (with --upload). `tag` separates the uploads of one edit."""
    global PEND
    marker = WORK / "deliver" / f"{CASE}__{name}.{tag}.{'uploaded' if on else 'checked'}"
    if marker.exists():
        log(f"{name}: delivered before ({marker.read_text().strip()})")
        return
    wait_pending()
    rep = CASES / CASE / f"report_{name}.md"
    rep.write_text("\n".join(notes) + "\n")
    up = [sys.executable, "-m", "wsp.upload", CASE, name, "--task", TASK, "--report", rep]
    run(up + ["--dry-run"])
    pkg = WORK / "deliver" / f"{CASE}__{name}" / "edit"
    payload = int(out([sys.executable, "-c", f"from wsp.edits import spec_size; print(spec_size({str(pkg / 'edit.json')!r})[1])"]))
    log(f"{name}: payload {payload:,} bytes (limit {limit():,})")
    if payload > limit():
        raise SystemExit(f"{name}: payload over the limit: not uploaded")
    cmd = " && ".join(" ".join(map(str, c)) for c in ([["axonry-check", pkg, "--task", TASK]] + ([up] if on else [])))
    PEND = (subprocess.Popen(["bash", "-c", cmd]), marker, name)
    wait_pending()


def join(name, parts):
    """An edit that applies the given edits of the case one after another (all stand on the parent)."""
    specs = [json.loads((edits() / f"{p}.json").read_text()) for p in parts]
    spec = {"base": specs[0]["base"], "parent": specs[0]["parent"], "ops": [op for s in specs for op in s["ops"]]}
    (edits() / f"{name}.json").write_text(json.dumps(spec))
    log(f"{name} = " + " then ".join(parts) + f" ({len(spec['ops'])} ops)")


def export(fit_dir, name, levels=None):
    run([sys.executable, D / "ec" / "fit_gains.py", "export", "--fits", fit_dir, "--k", "1.0", "--name", name,
         "--spec-dir", edits(), "--parent", parent_ref()] + (["--levels", levels] if levels else []))


def pools(size, notes):
    """The start's own answers: the word-problem pool (two halves) and the maths pool, four answers a problem."""
    z, runs, sets = SIZES[size], WORK / "runs" / CASE, CASES / CASE / "sets"
    if not has(sets / "wpool.json"):
        run([sys.executable, D / "sets.py", CASE] + [x for k in ("wpool", "wdev", "mpool", "mdev", "phold", "pdev", "idev", "cdev")
                                                     for x in (f"--{k}", z[k])])
    if not has(runs / "pool__wpool.jsonl"):
        ids = json.loads((sets / "wpool.json").read_text())
        for h, part in (("a", ids[0::2]), ("b", ids[1::2])):
            if not has(sets / f"wpool_{h}.json"):
                (sets / f"wpool_{h}.json").write_text(json.dumps(part))
            if not has(runs / f"pool__wpool_{h}.jsonl"):
                gate(EST["wpool_half"][size], f"word pool half {h}")
                progress(f"The start's own answers to the word-problem pool (half {h}).")
                sample("base", f"wpool_{h}", "pool", 4, "pool")
        write_rows(runs / "pool__wpool.jsonl", rows(runs / "pool__wpool_a.jsonl") + rows(runs / "pool__wpool_b.jsonl"))
    if not has(runs / "pool__mpool.jsonl"):
        gate(EST["mpool"][size], "maths pool")
        progress("The start's own answers to the maths pool.")
        sample("base", "mpool", "pool", 4, "pool")
    # fit files: word rows without the screen part; whole answers as branch rows for the own-outcome fitter
    wdev = set(json.loads((sets / "wdev.json").read_text()))
    w = rows(runs / "pool__wpool.jsonl")
    if not has(runs / "base__wdev.jsonl"):
        write_rows(runs / "base__wdev.jsonl", [r for r in w if r["id"] in wdev])
    if not has(runs / "wfit.jsonl"):
        write_rows(runs / "wfit.jsonl", [r for r in w if r["id"] not in wdev])
    br = lambda rs: [{**r, "k": 0, "point": 0.0, "prefix": "", "correct": bool(r["correct"]) and not r["cut"]} for r in rs]
    if not has(runs / "wfit_br.jsonl"):
        write_rows(runs / "wfit_br.jsonl", br(r for r in w if r["id"] not in wdev))
    if not has(sets / "sw.json"):                      # the word problems the composed stack answers again (fit side only)
        (sets / "sw.json").write_text(json.dumps([i for i in json.loads((sets / "wpool.json").read_text()) if i not in wdev][: z["sw"]]))

    def right_answers(rs, n):          # one finished right answer per problem, of moderate length
        seen, out_ = set(), []
        for r in rs:
            if r["id"] not in seen and r["correct"] and not r["cut"] and "</think>" in r["text"] and 1500 < r["n_tokens"] < 7000:
                seen.add(r["id"])
                out_.append({"id": r["id"], "text": r["text"], "correct": True, "cut": False})
        return out_[:n]
    if not has(runs / "keep.jsonl"):
        write_rows(runs / "keep.jsonl", right_answers((r for r in w if r["id"] not in wdev), 150))
    if not has(runs / "probe.jsonl"):
        write_rows(runs / "probe.jsonl", right_answers((r for r in w if r["id"] in wdev), 120))
    both = lambda rs: sum(1 for v in _by(rs).values() if 0 < sum(bool(x["correct"]) and not x["cut"] for x in v) < len(v))
    notes.append(f"Pools ({size}): word {len(_by(w))} problems x 4 ({both(w)} answered both ways; {len(wdev)} of them kept "
                 f"out of every fit as the screen), maths {z['mpool']} x 4 ({both(rows(runs / 'pool__mpool.jsonl'))} answered both ways).")


def side_samples(notes, gpus=None):
    """The start on the puzzle rows of the repairs (phold, one answer) and on the puzzle screen (pdev, two answers)."""
    runs = WORK / "runs" / CASE
    if not has(runs / "base__phold.jsonl"):
        sample("base", "phold", "base", 1, "hold", gpus)
    if not has(runs / "base__pdev.jsonl"):
        sample("base", "pdev", "base", 2, "dev", gpus)
    ok = [{"id": r["id"], "text": r["text"], "correct": True, "cut": False} for r in rows(runs / "base__phold.jsonl")
          if r["correct"] and not r["cut"]]
    if not has(runs / "hold.jsonl"):
        write_rows(runs / "hold.jsonl", ok)
    notes.append(f"Puzzle rows of the repairs: {len(ok)} of the start's own right puzzle answers.")


def _by(rs):
    d = {}
    for r in rs:
        d.setdefault(r["id"], []).append(r)
    return d


def detached(tag, cmd, done, env=None, what="", wait=True):
    """A step longer than one job: started once as its own session (pid in <tag>.pid, log <tag>.log); a job that has to
    stop while it runs exits 3 and the next call waits again. Returns True when `done` exists."""
    pidf, logf = WORK / f"{tag}.pid", WORK / f"{tag}.log"
    pid = int(pidf.read_text()) if pidf.exists() else None
    proc = None
    if not has(done) and not (pid and _alive(pid)):
        if pid:
            log(f"{tag}: stopped without its output: starting it again")
        if what:
            progress(what)
        print("+ [detached] " + " ".join(map(str, cmd)), flush=True)
        proc = subprocess.Popen([str(c) for c in cmd], env={**os.environ, **(env or {})}, stdout=open(logf, "a"),
                                stderr=subprocess.STDOUT, start_new_session=True)
        pidf.write_text(str(proc.pid))
        pid = proc.pid
    if not wait:
        return has(done)
    while not has(done):
        if (proc.poll() is not None) if proc else not _alive(pid):
            break
        if (time.time() - T0) / 60 > MAX_JOB - 1:
            log(f"job time: {tag} is still running (detached); run me again to continue")
            sys.exit(3)
        time.sleep(20)
    if not has(done):
        tail = logf.read_text().splitlines()[-6:] if logf.exists() else []
        raise SystemExit(f"{tag} ended without {done}: " + " | ".join(tail)[:600])
    return True


def branches(size, notes):
    """Restarts of the start's own maths answers from inside their thinking (the published branch tool)."""
    runs = WORK / "runs" / CASE
    out_ = runs / "edb__mpool.jsonl"
    detached("branch", [sys.executable, D / "ec" / "branch.py", CASE, "base", "--src", "pool__mpool", "--name", "edb",
                        "--max-problems", SIZES[size]["bprob"], *B_CUT], out_,
             what="Restarting the start's own maths answers from 10, 25 and 50% of their thinking.")
    r = rows(out_)
    pts = {(x["id"], x.get("src_k"), x.get("prefix_n")) for x in r}
    notes.append(f"Early-decision branches: {len(r)} continuations from {len(pts)} cut points of {len({x['id'] for x in r})} maths "
                 f"problems; {sum(bool(x['correct']) and not x['cut'] for x in r)} end right.")
    return out_


def fits(notes):
    runs, fd = WORK / "runs" / CASE, WORK / "fits"
    fd.mkdir(parents=True, exist_ok=True)
    plan = [("P", [sys.executable, D / "ec" / "pref_gains2.py", "--branches", runs / "wfit_br.jsonl", *P_FIT]),
            ("Q", [sys.executable, D / "qg" / "qguide.py", "--pool", runs / "wfit.jsonl", *Q_FIT]),
            ("E", [sys.executable, D / "ec" / "pref_gains2h.py", "--branches", runs / "edb__mpool.jsonl", *E_FIT])]
    mark, script = fd / "fits.done", fd / "fits.sh"
    todo = [(n, c) for n, c in plan if not (fd / n / "state.pt").exists()]
    if todo and not has(script):
        start = model_path("base")
        lines = ["#!/bin/bash"]
        for g, (n, c) in enumerate(plan):
            if (n, c) in todo:
                lines.append(f"CUDA_VISIBLE_DEVICES={g} TRITON_CACHE_DIR={WORK}/triton-{g} " + " ".join(map(str, c + ["--model", start, "--out", fd / n]))
                             + f" > {fd}/{n}.log 2>&1 &")
        lines += ["wait", "ok=1", *[f"[ -f {fd}/{n}/state.pt ] || ok=0" for n, _ in plan], f"[ $ok = 1 ] && date > {mark}"]
        script.write_text("\n".join(lines) + "\n")
    if todo or not has(runs / "hold.jsonl"):
        gate(22, "fits and puzzle rows")
    if todo:
        detached("fits", ["bash", script], mark, what="Fitting the three gain layers on the start (GPUs 0-2).", wait=False)
    side_samples(notes, gpus="3")                      # the fourth GPU: the start on the puzzle rows and the puzzle screen
    if todo:
        detached("fits", ["bash", script], mark)
    for n, _ in plan:
        if not has(edits() / f"{n}.json"):
            export(fd / n, n)
    notes.append("Layers fitted on the start: P (own-outcome gains on word answer pairs), Q (question-guidance gains on the "
                 "word pool), E (early-decision gains on the maths branches).")
    for n in ("P", "E"):
        lg = fd / f"{n}.log"
        if lg.exists():
            notes += ["    " + l for l in lg.read_text().splitlines() if l.startswith(("[held]", "[pref] saved"))][-2:]
    return [n for n, _ in plan]


def fix(parts, name, notes, gpu=0):
    """The closed-form closing fix of the composition `parts`; edit `name` = parts + its fix."""
    runs, fd = WORK / "runs" / CASE, WORK / "fits"
    cf = f"CF_{name}"
    if not has(edits() / f"{name}.json"):
        if not (fd / cf / "state.pt").exists():
            cmd = [sys.executable, D / "close_fix.py", "--model", model_path("base"), "--states",
                   *[f"{p}={fd / p / 'state.pt'}" for p in parts], "--fit", runs / "hold.jsonl", "--test",
                   runs / "base__pdev.jsonl", "--probe", runs / "probe.jsonl", "--out", fd / cf, *FIX]
            print("+ " + " ".join(map(str, cmd)), flush=True)
            with open(fd / f"{cf}.log", "w") as f:
                subprocess.run([str(c) for c in cmd], check=True, stdout=f, stderr=subprocess.STDOUT,
                               env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
            for l in (fd / f"{cf}.log").read_text().splitlines():
                if l.startswith(("[cf] sum", "[cf] FIXED", "[cf] fix", "[cf] probe")):
                    print(l, flush=True)
                    notes.append("    " + l)
        export(fd / cf, cf, levels="256")
        join(name, parts + [cf])
    return name


def dev(models, sets_n, salt="dev"):
    """Screens for the given models: runs <model>__<set>.jsonl (skipped when present)."""
    runs = WORK / "runs" / CASE
    for m in models:
        for s, n in sets_n:
            if not has(runs / f"{m}__{s}.jsonl"):
                sample(m, s, m, n, salt if s != "wdev" else "pool")


def reading(m, s):
    runs = WORK / "runs" / CASE
    return out([sys.executable, D / "pairs.py", "compare", runs / f"base__{s}.jsonl", runs / f"{m}__{s}.jsonl"])


def rule(m):
    runs = WORK / "runs" / CASE
    pair = lambda s: [runs / f"base__{s}.jsonl", runs / f"{m}__{s}.jsonl"]
    cmd = [sys.executable, D / "pairs.py", "rule", "--puzzles", *pair("pdev"), "--requests", *pair("idev"), "--choice",
           *pair("cdev")]
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    print(r.stdout, flush=True)
    return r.returncode == 0, r.stdout.strip().splitlines()


def gain(m, s):
    """The paired difference (points) of model m against the start on screen s."""
    g = re.search(r"edit [\d.]+%: ([+-][\d.]+) \+- ([\d.]+)", reading(m, s))
    return float(g.group(1)) if g else float("nan")


def _alive(pid):
    try:
        st = Path(f"/proc/{pid}/stat").read_text()
        return st.split(") ", 1)[1][0] not in "ZX"
    except (OSError, IndexError):
        return False


def stack_answers(size, notes):
    """The composed stack S answers the word set and the maths pool again (x2): what it newly solves is what the repair holds."""
    runs = WORK / "runs" / CASE
    for s_, lab, share in (("sw", "word", 0.2), ("mpool", "maths", 0.8)):
        if not has(runs / f"S__{s_}.jsonl"):
            gate(max(3, int(EST["stack"][size] * share)), f"stack answers ({lab})")
            progress(f"The composed stack answers the {lab} pool again.")
            sample("S", s_, "S", 2, "st")
    for s_, lab, src in (("sw", "word", "wfit.jsonl"), ("mpool", "maths", "pool__mpool.jsonl")):
        S, B = _by(rows(runs / f"S__{s_}.jsonl")), _by(rows(runs / src))
        ok = lambda v: any(bool(x["correct"]) and not x["cut"] for x in v)
        bad = lambda v: any(not x["correct"] and not x["cut"] for x in v)
        notes.append(f"Stack on the {lab} pool: {len(S)} problems; right at least once on {sum(ok(v) for v in S.values())}; "
                     f"{sum(1 for i, v in S.items() if ok(v) and i in B and bad(B[i]))} problems give a (stack right, start wrong) pair.")


def xfix(notes):
    """The repair of the whole stack S (derive/proj_fix.py): edit X = P, Q, CF_B, E, then the repair FIX."""
    runs, fd = WORK / "runs" / CASE, WORK / "fits"
    if not has(edits() / "X.json"):
        st = fd / "XF" / "fix" / "state.pt"
        cmd = [sys.executable, D / "proj_fix.py", "--model", model_path("base"), "--profile", PROFILE, "--states",
               f"P={fd / 'P' / 'state.pt'}", f"Q={fd / 'Q' / 'state.pt'}", f"CF={fd / 'CF_B' / 'state.pt'}", f"E={fd / 'E' / 'state.pt'}",
               "--pz", runs / "hold.jsonl", "--pz-test", runs / "base__pdev.jsonl", "--pairs", f"word={runs / 'wfit.jsonl'}",
               "--gain-pairs", f"wgain={runs / 'S__sw.jsonl'}:{runs / 'wfit.jsonl'}",
               f"mgain={runs / 'S__mpool.jsonl'}:{runs / 'pool__mpool.jsonl'}", "--branch-pairs", f"maths={runs / 'edb__mpool.jsonl'}",
               "--fisher", f"mstack={runs / 'S__mpool.jsonl'}", f"wstack={runs / 'S__sw.jsonl'}", "--out", fd / "XF", *X_FIX]
        detached("xfix", cmd, st, env={"CUDA_VISIBLE_DEVICES": "0"},
                 what="Repairing the composed stack: puzzles back to the start, its own word and maths gains held.")
        export(fd / "XF" / "fix", "FIX", levels="256")
        join("X", ["P", "Q", "CF_B", "E", "FIX"])
    lg = WORK / "xfix.log"
    if lg.exists():
        keep = [l for l in lg.read_text().splitlines() if l.startswith(("[pf] states", "[pf] fisher", "[pf] STACK", "[pf] round"))]
        notes += ["The repair (teacher-forced; nats per token against the start; TEST = other problems):"] + ["    " + l for l in keep]
    return "X"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    starts = {s["role"]: s["sid"] for s in task().get("starts", [])}
    entry = json.loads((SUB / "entry.json").read_text())
    par = starts.get("parent", entry.get("parent"))
    runs = WORK / "runs" / CASE
    if a.status:
        for n in ("pool__wpool_a", "pool__wpool_b", "pool__wpool", "pool__mpool", "edb__mpool", "base__phold", "base__pdev",
                  "S__sw", "S__mpool", "X__pdev", "base__idev", "base__mdev"):
            print(f"{n:<16} {'done' if has(runs / f'{n}.jsonl') else 'todo'}")
        for n in ("P", "Q", "E", "B", "S", "FIX", "X"):
            print(f"{n:<16} {'built' if has(edits() / f'{n}.json') else 'todo'}")
        print("uploads:", " ".join(p.name for p in (WORK / "deliver").glob("*.uploaded")) if (WORK / "deliver").exists() else "")
        return
    log(f"start = parent {par}; {minutes_left():.0f} min left")
    if not (CASES / CASE / "case.json").exists():
        run([sys.executable, "-m", "wsp.case", "init", CASE, "--profile", PROFILE, "--parent",
             Path(par) / "edit" / "edit.json", "--practice", *PRACTICE, "--dev", "64", "--holdout", "64"])
    sz = WORK / "sizes.json"
    if not sz.exists():
        sz.parent.mkdir(parents=True, exist_ok=True)
        sz.write_text(json.dumps({"size": os.environ.get("AX_SIZE") or ("full" if minutes_left() >= 335 else "short")}))
    size = json.loads(sz.read_text())["size"]
    if size == "tiny":
        Q_FIT[Q_FIT.index("--max-problems") + 1] = "6"
        Q_FIT[Q_FIT.index("--eval-pairs") + 1] = "4"
        B_CUT[B_CUT.index("--min-think") + 1] = "200"
        for k, v in (("--n-pz", "24"), ("--rounds", "2"), ("--fisher-n", "6")):
            X_FIX[X_FIX.index(k) + 1] = v
        X_FIX.extend(["--n-pairs", "6"])
    up = EST["upload"]
    notes = ["# Early decisions on the champion, and a composed gain stack repaired in the metric of its own behaviour", ""]
    progress("Building the start and collecting its own answers.")
    if not has(runs / "pool__wpool_a.jsonl"):
        gate(EST["build"], "start build")
        model_path("base")
    pools(size, notes)
    branches(size, notes)
    fits(notes)
    fd = WORK / "fits"
    # ---- first upload: E alone (the early-decision layer), while the closing fix of the word layers is computed
    p0 = None
    if not has(edits() / "B.json"):
        gate(max(EST["fix"], up) + 2, "closing fix and first upload")
        progress("Uploading the early-decision layer; repairing the close of the thinking of the word layers.")
        p0 = subprocess.Popen([sys.executable, __file__, "--only-fix", "B"])
    deliver("E", notes + ["", "First upload: `E` (the early-decision layer alone), not yet measured in this run."], a.upload, "first")
    if p0 is not None and p0.wait() != 0:
        raise SystemExit("the closing fix of the word layers failed: read fits/CF_B.log")
    lg = fd / "CF_B.log"
    if lg.exists():
        notes += ["Closing fix of the word layers (teacher-forced; TEST = other problems):"] + [
            "    " + l for l in lg.read_text().splitlines() if l.startswith(("[cf] sum", "[cf] FIXED", "[cf] fix", "[cf] probe"))]
    if not has(edits() / "S.json"):
        join("S", ["P", "Q", "CF_B", "E"])
    # ---- the repaired stack X: built only while the time left covers its remaining steps and its upload
    chosen, done_x = "E", (WORK / "deliver" / f"{CASE}__X.second.{'uploaded' if a.upload else 'checked'}").exists()
    need = {"stack": EST["stack"][size] + EST["xfix"] + EST["check"] + up, "xfix": EST["xfix"] + EST["check"] + up, "check": EST["check"] + up}
    verdict = WORK / "x_check.json"
    if done_x:
        chosen = "X"
    elif verdict.exists() and not json.loads(verdict.read_text())["holds"]:
        notes.append("`X` did not hold on the puzzle screen in this run: `E` stays (see the line of the check below).")
        notes += ["    " + l for l in json.loads(verdict.read_text())["lines"]]
    else:
        have_stack = has(runs / "S__sw.jsonl") and has(runs / "S__mpool.jsonl")
        if not have_stack and minutes_left() < need["stack"]:
            notes.append(f"{minutes_left():.0f} minutes left: not enough for the stack's answers, the repair, its check and an upload: `E` stays.")
        else:
            stack_answers(size, notes)
            if not has(edits() / "X.json") and minutes_left() < need["xfix"]:
                notes.append(f"{minutes_left():.0f} minutes left: not enough for the repair, its check and an upload: `E` stays.")
            else:
                xfix(notes)
                if minutes_left() < need["check"]:
                    notes.append(f"{minutes_left():.0f} minutes left: not enough to check and upload `X`: `E` stays.")
                else:
                    if not verdict.exists():
                        if not has(runs / "X__pdev.jsonl"):
                            gate(EST["check"], "puzzle check of X")
                            progress("Checking the repaired stack on the puzzle screen before it replaces the first upload.")
                            dev(["X"], [("pdev", 2)])
                        r = subprocess.run([str(c) for c in [sys.executable, D / "pairs.py", "rule", "--puzzles",
                                                             runs / "base__pdev.jsonl", runs / "X__pdev.jsonl"]], capture_output=True, text=True)
                        print(r.stdout, flush=True)
                        g = re.search(r"edit [\d.]+%: ([+-][\d.]+) \+- ([\d.]+)", r.stdout)
                        holds = r.returncode == 0 and g is not None and float(g.group(1)) >= X_MIN_PUZZLES
                        verdict.write_text(json.dumps({"holds": holds, "lines": r.stdout.strip().splitlines()
                                                       + [f"X replaces E: {holds} (the rule of pairs.py and a puzzle reading of at least {X_MIN_PUZZLES})"]}))
                    v = json.loads(verdict.read_text())
                    notes += ["`X` against the start on the puzzle screen (the check that decides whether it replaces `E`):"] + ["    " + l for l in v["lines"]]
                    if v["holds"]:
                        gate(up, "second upload")
                        deliver("X", notes + ["", "Second upload: `X` (the repaired stack) replaces `E`: it held on the puzzle screen."], a.upload, "second")
                        chosen = "X"
                    else:
                        notes.append("`X` did not hold on the puzzle screen: `E` stays.")
    log(f"delivered: {chosen}")
    # ---- readings of the delivered edit, while time allows (reported; the delivery does not depend on them)
    floors = [("pdev", 2), ("idev", 2), ("cdev", 2)]
    for m in ("base", chosen):
        if not all(has(runs / f"{m}__{s}.jsonl") for s, _ in floors) and minutes_left() > 2 * up + EST["floors"]:
            gate(EST["floors"], f"floors of {m}")
            progress(f"Measuring {m} on puzzles, requests and multiple choice.")
            dev([m], floors)
    if all(has(runs / f"{m}__{s}.jsonl") for m in ("base", chosen) for s, _ in floors):
        ok, lines = rule(chosen)
        notes += [f"`{chosen}` against the start (floors; reported, the delivery does not depend on them):"] + ["    " + l for l in lines]
    for m in ("base", chosen):
        if not has(runs / f"{m}__mdev.jsonl") and minutes_left() > 2 * up + EST["maths"]:
            gate(EST["maths"], f"maths screen of {m}")
            progress(f"Measuring {m} on maths.")
            dev([m], [("mdev", 4)])
    if has(runs / f"{chosen}__mdev.jsonl") and has(runs / "base__mdev.jsonl"):
        notes.append(f"`{chosen}` maths: " + reading(chosen, "mdev"))
    if minutes_left() > 2 * up + EST["word"] or has(runs / f"{chosen}__wdev.jsonl"):
        if not has(runs / f"{chosen}__wdev.jsonl"):
            gate(EST["word"], "word screen")
            progress(f"Measuring {chosen} on word problems.")
            dev([chosen], [("wdev", 4)])
        notes.append(f"`{chosen}` word problems: " + reading(chosen, "wdev"))
    read_after = has(runs / f"{chosen}__mdev.jsonl") or has(runs / f"{chosen}__wdev.jsonl") or has(runs / f"{chosen}__idev.jsonl")
    if read_after and minutes_left() > up + 5:
        notes += ["", f"Final upload: `{chosen}` (the same edit as delivered above, with the readings of this run)."]
        deliver(chosen, notes, a.upload, "final")
    else:
        (CASES / CASE / f"report_{chosen}_notes.md").write_text("\n".join(notes) + "\n")
    progress(f"Done: {chosen} is uploaded.")
    log("RUN_END")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--only-fix":
        fix(["P", "Q"], sys.argv[2], [], gpu=0)
    else:
        main()
