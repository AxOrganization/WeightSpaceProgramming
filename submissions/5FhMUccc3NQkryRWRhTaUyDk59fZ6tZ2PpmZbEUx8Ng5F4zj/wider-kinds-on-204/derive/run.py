"""One puzzle layer on the parent, as one ordered, resumable script on 4 GPUs. Run it in the task's work directory (the
one holding task.json and the task's starts as <sid>/edit/):

  python submission/derive/run.py --upload        # as a background job; exit code 3 = "run me again" (job time)
  python submission/derive/run.py --status        # which steps are done

The start is the declared parent's model. K: its own whole answers to puzzles of 8 kinds in and out of the practice
shapes (our generated puzzles, derive/kx_gen.py, every answer exact) and to the shipped practice puzzles no other list
holds, 4 answers each; for every puzzle it answers both ways, a right answer preferred to a wrong one (the toolkit's
`wsp.fit run --objective pairs` on whole samples), every other task type and the shipped puzzles held by a KL to the
start's own right answers. Two seeds averaged; delivered at dose 1 (`K`) or 0.5 (`Kh`) by the fixed rule of METHOD.md
after practice screens against the start. Every step writes its output once and is skipped when run again; a job stops
between steps before MAX_JOB minutes and the next call goes on. Time guards read the run's deadline
(/etc/axonry-deadline, else task.json -> run.deadline).

The job, delivery and floor machinery is that of the driver of the finished entry 0009605366-0002 (its derive/run.py:
`detached`, `deliver`, `dev`, `rule` through derive/pairs.py; its small helpers `progress`, `minutes_left`, `has`, `out`
and the delivery markers are also in 0009605689-0025's derive/ix_run.py); every model build goes through
derive/npzcache.py (whose cache follows 0009603843-0016's derive/i168/compact.py)."""
import argparse
import collections
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

D = Path(__file__).resolve().parent
SUB = D.parent
WORK = Path(os.environ.get("WSP_WORK", "/workspace/work/wsp"))
CASES = Path(os.environ.get("WSP_CASES", "/workspace/work/cases"))
TASK = Path("task.json")


def _base():
    """the line's base: task.json, else entry.json"""
    for p in (TASK, SUB / "entry.json"):
        if p.exists() and json.loads(p.read_text()).get("base"):
            return json.loads(p.read_text())["base"]
    return "qwen35-2b-think"


PROFILE, CASE = _base(), "main"
PRACTICE = ["gsm8k_train", "math_train", "mmlupro", "mmlucf", "ifsynth", "tuluif", "bbhsynth"]

# --- parameters (METHOD.md section 3) ---
# the screens' lists (derive/sets.py of 0009605366-0002): word problems (wdev), maths (mdev), shipped puzzles of all
# 19 kinds (pdev), requests (idev), ten-option multiple choice (cdev); wpool / mpool / phold are not sampled here
SETS = {"full": {"wpool": 400, "wdev": 300, "mpool": 10, "mdev": 150, "phold": 1, "pdev": 30, "idev": 200, "cdev": 200},
        "short": {"wpool": 300, "wdev": 240, "mpool": 10, "mdev": 120, "phold": 1, "pdev": 24, "idev": 160, "cdev": 160},
        "tiny": {"wpool": 12, "wdev": 8, "mpool": 2, "mdev": 6, "phold": 1, "pdev": 2, "idev": 8, "cdev": 8}}
# the toolkit's splits (each disjoint from every other list): anchors (keep), ten- and four-option questions (mcq: only
# held, never fitted), four-option questions (mcdev: a screen); then ours (derive/kx_sets.py): kxfit (generated
# puzzles per kind and shape + the shipped puzzles no other list holds), kxdev (generated puzzles: the reading)
SIZES = {"full": {"keep": 420, "mcq": 300, "mcdev": 200, "fit_in": 60, "fit_out": 150, "dev_per": 40},
         "short": {"keep": 280, "mcq": 200, "mcdev": 160, "fit_in": 40, "fit_out": 100, "dev_per": 30},
         "tiny": {"keep": 14, "mcq": 6, "mcdev": 4, "fit_in": 1, "fit_out": 1, "dev_per": 1, "shipped_max": 24}}
SPLITS = {"keep": PRACTICE, "mcq": ["mmlupro", "mmlucf"], "mcdev": ["mmlucf"]}
# every task type and the shipped puzzles held by a KL to the start's own right answers, one per problem of keep and
# mcq (--anchor-n); source kx (this entry's puzzles) is what the fit moves
HOLD = ["--anchor", "gsm8k", "math", "mmlupro", "mmlucf", "ifsynth", "tuluif", "bbhsynth", "--anchor-n", "600"]
# K: preference pairs of whole answers of one puzzle (a right one preferred to a wrong one, at most 2 pairs per
# puzzle), the first 4096 tokens of each, gains of MLP units and heads in layers 4-21
K_FIT = ["--objective", "pairs", "--window", "4096", "--params", "gains", "--layers", "4-21", "--max-len", "16000"]
K_RUNS = ["base__kxfit", "base__keep", "base__mcq"]
SEEDS = {1: "2", 2: "3"}        # seed: GPU (the two fits side by side); averaged by `wsp.fit spec`
DOSES = {"K": 1.0, "Kh": 0.5}   # the candidates, in the rule's order
K_MIN = 30                      # K is fitted if at least this many puzzles of kxfit are answered both ways (tiny: 1)
STAGE1 = [("keep", 2), ("mcq", 2), ("kxfit", 4)]   # (set, answers)
START_SCREENS = [("kxdev", 2), ("pdev", 2), ("idev", 2), ("cdev", 2), ("mcdev", 2), ("mdev", 4), ("wdev", 4)]
FLOORS = [("kxdev", 2), ("pdev", 2), ("idev", 2), ("cdev", 2), ("mcdev", 2), ("mdev", 4)]
FULL_FROM = 300                 # minutes left at the start of the run for the full sizes

# --- planned minutes (4 x RTX 4090) ---
EST = {"build": 8, "floors": 35, "word": 10, "upload": 15}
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


def writable_toolkit():
    """kx_sets.py writes data/practice/kx.jsonl.gz next to the toolkit's own practice sets. When the toolkit's directory
    is read-only, an unchanged copy of it is made once (WORK/WSP-rw) and this script runs again with that copy first on
    PYTHONPATH (every step it starts inherits it)."""
    from wsp.data import PRACTICE_DIR  # noqa: PLC0415  (wsp is a namespace package: its data module locates it)
    repo = Path(PRACTICE_DIR).resolve().parent.parent
    probe = Path(PRACTICE_DIR) / f".kx-probe-{os.getpid()}"
    try:
        probe.write_text("")
        probe.unlink()
        return
    except OSError:
        pass
    rw = WORK / "WSP-rw"
    if os.environ.get("KX_RW") == "1":
        raise SystemExit(f"the toolkit copy {rw} is not writable either")
    if not (rw / "wsp").exists():
        log(f"the toolkit at {repo} is read-only: an unchanged copy at {rw}")
        shutil.rmtree(rw, ignore_errors=True)
        shutil.copytree(repo, rw, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    env = {**os.environ, "KX_RW": "1", "PYTHONPATH": os.pathsep.join([str(rw), os.environ.get("PYTHONPATH", "")]),
           "WSP_REPO": str(rw)}
    sys.stdout.flush()
    os.execve(sys.executable, [sys.executable, __file__, *sys.argv[1:]], env)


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


def detached(tag, jobs, may_fail=()):
    """Jobs that may outlive one agent job, each on its own GPUs and with its own kernel cache, started detached from
    this process (pids in WORK/jobs/<tag>.json) and waited for; when this job has to stop while they run it exits 3,
    and the next call waits again. A job that ended without its output is started once more; a second time stops the
    run, unless the job is one of `may_fail` (then it is left out: the names returned). jobs: [(name, cmd, gpus, logfile,
    output)]"""
    jd = WORK / "jobs"
    jd.mkdir(parents=True, exist_ok=True)
    sp = jd / f"{tag}.json"
    st = json.loads(sp.read_text()) if sp.exists() else {}
    gave_up = []
    for name, cmd, gpus, logf, outp in jobs:
        s = st.get(name, {})
        if has(outp) or (s.get("pid") and _alive(s["pid"])):
            continue
        if s.get("tries", 0) >= 2:
            if name in may_fail:
                gave_up.append(name)
                continue
            raise SystemExit(f"{tag}/{name} ended twice without its output: read {logf}")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpus, "TRITON_CACHE_DIR": str(WORK / f"triton-{gpus.replace(',', '')}")}
        print(f"+ [GPU {gpus}, detached] " + " ".join(map(str, cmd)), flush=True)
        p = subprocess.Popen([str(c) for c in cmd], env=env, stdout=open(logf, "a"), stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
        st[name] = {"pid": p.pid, "tries": s.get("tries", 0) + 1, "started": time.strftime("%H:%M:%SZ", time.gmtime())}
        sp.write_text(json.dumps(st))
    while True:
        todo = [n for n, _, _, _, o in jobs if not has(o) and n not in gave_up]
        if not todo:
            return gave_up
        if not any(_alive(st[n]["pid"]) for n in todo):
            return detached(tag, jobs, may_fail)   # the ones that ended without their output: once more (or give up)
        if (time.time() - T0) / 60 > MAX_JOB - 1:
            wait_pending()
            log(f"job time: {tag} still running (detached: {', '.join(todo)}); run me again to continue")
            sys.exit(3)
        time.sleep(30)


def model_path(m):
    """the case's model m, built once with the edits' .npz opened once per file (derive/npzcache.py)"""
    return out([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(D)!r}); import npzcache; npzcache.install(); "
                f"from wsp import case as C; print(C.model_path({CASE!r}, {m!r}))"])


def edits():
    return CASES / CASE / "edits"


def has(p):
    p = Path(p)
    return p.exists() and p.stat().st_size > 0


def limit():
    return task().get("limits", {}).get("max_payload_bytes", 4194304)


def rows(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def sample(model, set_name, name, n, salt):
    run([sys.executable, D / "ec" / "samp.py", CASE, model, set_name, "--name", name, "--n", n, "--salt", salt])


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
    """Package -> payload and file-size checks -> axonry-check -> upload (with --upload). `tag` separates the uploads of
    one edit. -> False (nothing uploaded) when the package's files are over the line's limit, else True."""
    global PEND
    marker = WORK / "deliver" / f"{CASE}__{name}.{tag}.{'uploaded' if on else 'checked'}"
    if marker.exists():
        log(f"{name}: delivered before ({marker.read_text().strip()})")
        return True
    wait_pending()
    rep = CASES / CASE / f"report_{name}.md"
    rep.write_text("\n".join(notes) + "\n")
    up = [sys.executable, "-m", "wsp.upload", CASE, name, "--task", TASK, "--report", rep]
    run(up + ["--dry-run"])
    pkg = WORK / "deliver" / f"{CASE}__{name}" / "edit"
    payload = int(out([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(D)!r}); import npzcache; npzcache.install(); "
                       f"from wsp.edits import spec_size; print(spec_size({str(pkg / 'edit.json')!r})[1])"]))   # each .npz opened once
    log(f"{name}: payload {payload:,} bytes (limit {limit():,})")
    files = sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file())   # what the line's limit counts: every file
    log(f"{name}: files {files:,} bytes (limit {limit():,})")
    if payload > limit() or files > limit():
        log(f"{name}: over the line's limit: not uploaded")
        return False
    chk = [sys.executable, D / "npzcache.py", "check", pkg, "--task", TASK]     # axonry-check, its build cached
    cmd = " && ".join(" ".join(map(str, c)) for c in ([chk] + ([up] if on else [])))
    PEND = (subprocess.Popen(["bash", "-c", cmd]), marker, name)
    wait_pending()
    return True


def dev(models, sets_n, salt="dev"):
    """Screens for the given models: runs <model>__<set>.jsonl (skipped when present)."""
    runs = WORK / "runs" / CASE
    for m in models:
        for s, n in sets_n:
            if not has(runs / f"{m}__{s}.jsonl"):
                model_path(m)
                sample(m, s, m, n, salt if s != "wdev" else "pool")


def reading(m, s):
    runs = WORK / "runs" / CASE
    return out([sys.executable, D / "pairs.py", "compare", runs / f"base__{s}.jsonl", runs / f"{m}__{s}.jsonl"])


def rule(m):
    runs = WORK / "runs" / CASE
    pair = lambda s: [runs / f"base__{s}.jsonl", runs / f"{m}__{s}.jsonl"]  # noqa: E731
    cmd = [sys.executable, D / "pairs.py", "rule", "--puzzles", *pair("pdev"), "--requests", *pair("idev"), "--choice",
           *pair("cdev")]
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    print(r.stdout, flush=True)
    return r.returncode == 0, r.stdout.strip().splitlines()


def _alive(pid):
    try:
        st = Path(f"/proc/{pid}/stat").read_text()
        return st.split(") ", 1)[1][0] not in "ZX"
    except (OSError, IndexError):
        return False


def floor_ok(m, s):
    """(holds, reading) on screen s: not lower than the start by more than 2 standard errors nor by more than 3.0 points"""
    line = reading(m, s)
    g = re.search(r"edit [\d.]+%: ([+-][\d.]+) \+- ([\d.]+)", line)
    if not g:
        return False, line
    d, se = float(g.group(1)), float(g.group(2))
    return (d >= -2 * se and d >= -3.0), line


def _ok(r):
    return bool(r["correct"]) and not r["cut"]


def _lost():
    p = WORK / "jobs" / "lost.json"
    return json.loads(p.read_text()) if p.exists() else []


def kx_table(models):
    """the reading of our kinds, per kind and shape: share right of each model on kxdev (practice puzzles of ours)"""
    from wsp import data  # noqa: PLC0415
    idx = data.by_id()
    runs = WORK / "runs" / CASE
    acc = {m: collections.defaultdict(list) for m in models}
    for m in models:
        for r in rows(runs / f"{m}__kxdev.jsonl"):
            it = idx[r["id"]]
            acc[m][(it["subject"], it["shape"])].append(_ok(r))
    keys = sorted(acc[models[0]])
    lines = ["| kind | shape | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
    for k in keys:
        lines.append(f"| {k[0]} | {k[1]} | " + " | ".join(
            f"{100 * sum(acc[m][k]) / max(1, len(acc[m][k])):.1f}%" for m in models) + " |")
    return lines


def lists(size):
    """the screens' lists (derive/sets.py), the toolkit's splits (`wsp.case split`), then ours (derive/kx_sets.py),
    each disjoint from every list before it"""
    sets = CASES / CASE / "sets"
    if not has(sets / "wdev.json"):
        z = SETS[size]
        run([sys.executable, D / "sets.py", CASE] + [x for k in ("wpool", "wdev", "mpool", "mdev", "phold", "pdev", "idev", "cdev")
                                                     for x in (f"--{k}", z[k])])
    for name, n in SIZES[size].items():
        if name in SPLITS and not has(sets / f"{name}.json"):
            run([sys.executable, "-m", "wsp.case", "split", CASE, name, "--n", n, "--practice", *SPLITS[name]])
    z = SIZES[size]
    run([sys.executable, D / "kx_sets.py", CASE, "--fit-in", z["fit_in"], "--fit-out", z["fit_out"], "--dev-per", z["dev_per"],
         "--shipped-max", SIZES[size].get("shipped_max", 0)])


def stage1_job():
    """(a detached job, all GPUs) the start's own answers (derive/psamp.py); salt = the set's name"""
    runs = WORK / "runs" / CASE
    for s, n in STAGE1:
        if not has(runs / f"base__{s}.jsonl"):
            run([sys.executable, D / "psamp.py", CASE, s, "--n", n, "--salt", s])
    (runs / "stage1.done").write_text(time.strftime("%H:%M:%SZ", time.gmtime()))


def stage(n, what):
    runs = WORK / "runs" / CASE
    if not has(runs / f"stage{n}.done"):
        progress(what)
        detached(f"stage{n}", [(f"stage{n}", [sys.executable, __file__, f"--stage{n}"], "0,1,2,3",
                                WORK / "jobs" / f"stage{n}.log", runs / f"stage{n}.done")])


def fit_job(k):
    """(a detached job, one GPU) K, one seed: `wsp.fit run`"""
    if not has(edits() / f"K{k}.json"):
        run([sys.executable, "-m", "wsp.fit", "run", CASE, f"K{k}", "--runs", *K_RUNS, *K_FIT, *HOLD, "--seed", k])


def fits(notes):
    """the seeds of K on GPUs 2 and 3 (detached), the start's screens on GPUs 0 and 1 beside them -> the seeds fitted"""
    fd = WORK / "fits"
    fd.mkdir(parents=True, exist_ok=True)
    names = [f"K{k}" for k in SEEDS]
    need = [n for n in names if not has(edits() / f"{n}.json") and n not in _lost()]
    if need or not has(WORK / "jobs" / "screens.done"):
        progress("Fitting K (two seeds) on GPUs 2-3, the start's screens on GPUs 0-1.")
        model_path("base")
        jobs = [(f"K{k}", [sys.executable, __file__, "--fit", k], g, fd / f"K{k}.log", edits() / f"K{k}.json")
                for k, g in SEEDS.items()]
        jobs.append(("screens", [sys.executable, __file__, "--dev", "base", *[f"{s}:{k}" for s, k in START_SCREENS]],
                     "0,1", WORK / "jobs" / "screens.log", WORK / "jobs" / "screens.done"))
        lost = detached("fits", jobs, may_fail=tuple(names))
        if lost:
            (WORK / "jobs" / "lost.json").write_text(json.dumps(sorted(set(lost) | set(_lost()))))
    done = [n for n in names if n not in _lost() and has(edits() / f"{n}.json")]
    if _lost():
        notes.append(f"Fit {', '.join(_lost())} ended twice without its output (see its log): left out.")
    for n in done:
        lg = fd / f"{n}.log"
        counts = [l.strip() for l in lg.read_text().splitlines() if l.startswith('{"answers"')] if lg.exists() else []
        notes.append(f"`{n}` examples: " + (" | ".join(counts) or "see its log"))
    if not done:
        raise SystemExit("every seed of K ended twice without its output: read the fits' logs")
    return done


def main():
    global K_MIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    starts = {s["role"]: s["sid"] for s in task().get("starts", [])}
    entry = json.loads((SUB / "entry.json").read_text())
    par = starts.get("parent", entry.get("parent"))
    runs = WORK / "runs" / CASE
    if a.status:
        for s, _ in STAGE1:
            print(f"{'base__' + s:<32} {'done' if has(runs / f'base__{s}.jsonl') else 'todo'}")
        for n in [f"K{k}" for k in SEEDS] + list(DOSES):
            print(f"{n:<32} {'built' if has(edits() / f'{n}.json') else 'todo'}")
        print("uploads:", " ".join(p.name for p in (WORK / "deliver").glob("*.uploaded")) if (WORK / "deliver").exists() else "")
        return
    writable_toolkit()
    log(f"start = parent {par}; {minutes_left():.0f} min left")
    if not (CASES / CASE / "case.json").exists():
        run([sys.executable, "-m", "wsp.case", "init", CASE, "--profile", PROFILE, "--parent",
             Path(par) / "edit" / "edit.json", "--practice", *PRACTICE, "--dev", "64", "--holdout", "64"])
    sz = WORK / "sizes.json"
    if not sz.exists():
        sz.parent.mkdir(parents=True, exist_ok=True)
        sz.write_text(json.dumps({"size": os.environ.get("AX_SIZE") or ("full" if minutes_left() >= FULL_FROM else "short")}))
    size = json.loads(sz.read_text())["size"]
    if size == "tiny":
        K_MIN = 1                # a wiring test: K is fitted from one puzzle answered both ways
    notes = [f"# A puzzle layer on the parent {par}: whole answers of 8 kinds in and out of the practice shapes", ""]
    progress("Building the start and the problem lists.")
    if not has(runs / "stage1.done"):
        gate(EST["build"], "start build")
        model_path("base")
    lists(size)
    stage("1", "The start's own answers: anchors and multiple choice x2, our puzzles and the free shipped ones x4.")
    notes.append(f"Pools ({size}): " + "; ".join(
        f"base on {s}: {len(rows(runs / f'base__{s}.jsonl'))} answers, "
        f"{100 * sum(map(_ok, rows(runs / f'base__{s}.jsonl'))) / max(1, len(rows(runs / f'base__{s}.jsonl'))):.1f}% right"
        for s, _ in STAGE1) + ".")
    by = collections.defaultdict(list)
    for r in rows(runs / "base__kxfit.jsonl"):
        by[r["id"]].append(_ok(r))
    mixed = [i for i, v in by.items() if 0 < sum(v) < len(v)]
    kinds = collections.Counter(re.sub(r"^kxg_f_|^kxp_bbhsynth_|_(in|out)_\d+$|_\d+$", "", i) for i in mixed)
    notes.append(f"kxfit: {len(by)} puzzles x 4, {len(mixed)} answered both ways (generated "
                 f"{sum(i.startswith('kxg_') for i in mixed)}, shipped {sum(i.startswith('kxp_') for i in mixed)}); by kind: "
                 + ", ".join(f"{k} {v}" for k, v in kinds.most_common()) + ".")
    log(notes[-1])
    if len(mixed) < K_MIN:
        notes.append(f"Fewer than {K_MIN} puzzles answered both ways: K is not fitted.")
        raise SystemExit(notes[-1])
    done = fits(notes)
    for c, dose in DOSES.items():
        if not has(edits() / f"{c}.json"):
            run([sys.executable, "-m", "wsp.fit", "spec", CASE, c, "--fits", *done, "--dose", dose, "--levels", "32"]
                + (["--min-change", "0"] if size == "tiny" else []))   # a wiring test: every op
    cands = list(DOSES)
    # first upload: the first candidate whose package is within the line's limit, before any screen of it
    first = None
    for c in cands:
        if deliver(c, notes + ["", f"First upload: `{c}`, not yet measured in this run."], a.upload, "first"):
            first = c
            break
        notes.append(f"`{c}` is over the line's file limit: left out.")
        cands = [x for x in cands if x != c]
    if first is None:
        raise SystemExit("no candidate is within the line's file limit")
    # the rule (fixed before any reading): a candidate holds when it holds on puzzles, requests and ten-option multiple
    # choice (pairs.py rule, that of 0009605366-0002), on four-option multiple choice and maths it is not lower than the
    # start by more than twice that reading's standard error nor by more than 3.0 points, and on our puzzles (kxdev) it
    # is not lower than the start. Delivered: the first candidate that holds, in the order K, Kh; if none holds, Kh.
    chosen_c, held = None, []
    for c in cands:
        if not all(has(runs / f"{c}__{s}.jsonl") for s, _ in FLOORS):
            if minutes_left() < EST["upload"] + EST["floors"]:
                notes.append(f"`{c}`: no time left to measure it.")
                break
            gate(EST["floors"], f"floors of {c}")
            progress(f"Measuring {c} on our puzzles, shipped puzzles, requests, both kinds of multiple choice and maths.")
            dev([c], FLOORS)
        ok, lines = rule(c)
        extra = [(s, floor_ok(c, s)) for s in ("mcdev", "mdev")]
        kx = reading(c, "kxdev")
        g = re.search(r"edit [\d.]+%: ([+-][\d.]+)", kx)
        kx_ok = bool(g) and float(g.group(1)) >= 0
        notes += [f"`{c}` against the start (floors):"] + ["    " + l for l in lines] + [
            f"    {'four-option choice' if s == 'mcdev' else 'maths'}: {r[1]} -> {'holds' if r[0] else 'LOWER'}" for s, r in extra] + [
            f"    our puzzles (kxdev): {kx} -> {'holds' if kx_ok else 'LOWER'}"]
        if ok and kx_ok and all(r[0] for _, r in extra):
            held.append(c)
            chosen_c = c
            break
    if chosen_c is None:
        chosen_c = "Kh" if "Kh" in cands else cands[-1]
    log(f"candidates that hold: {held or 'none'}; chosen: {chosen_c}")
    measured = ["base"] + [c for c in DOSES if has(runs / f"{c}__kxdev.jsonl")]
    notes += ["", "Our puzzles (kxdev, x2) per kind and shape, share right:"] + kx_table(measured)
    if minutes_left() > EST["upload"] + EST["word"]:
        if not has(runs / f"{chosen_c}__wdev.jsonl"):
            gate(EST["word"], "word screen")
            progress(f"Measuring {chosen_c} on word problems.")
            dev([chosen_c], [("wdev", 4)])
        notes.append(f"`{chosen_c}` word problems: " + reading(chosen_c, "wdev"))
    notes += ["", f"Final upload: `{chosen_c}`" + ("." if held else " (no candidate held on every floor: see the readings).")]
    deliver(chosen_c, notes, a.upload, "final")
    progress(f"Done: {chosen_c} is uploaded.")
    log("RUN_END")


def dev_job(model, sets_n):
    """(a detached job) the screens of one model, then a marker"""
    dev([model], [(s, int(n)) for s, n in (x.split(":") for x in sets_n)])
    (WORK / "jobs" / "screens.done").write_text(time.strftime("%H:%M:%SZ", time.gmtime()))


if __name__ == "__main__":
    if sys.argv[1:] == ["--stage1"]:
        stage1_job()
    elif len(sys.argv) == 3 and sys.argv[1] == "--fit":
        fit_job(sys.argv[2])
    elif len(sys.argv) >= 4 and sys.argv[1] == "--dev":
        dev_job(sys.argv[2], sys.argv[3:])
    else:
        main()
