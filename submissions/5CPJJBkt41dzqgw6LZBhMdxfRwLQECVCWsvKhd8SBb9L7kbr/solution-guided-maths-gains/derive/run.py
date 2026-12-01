"""The whole run as one ordered, resumable script on 4 GPUs. Run it in the task's work directory (the one holding
task.json and the task's starts as <sid>/edit/):

  setsid nohup python3 submission/derive/drive.py --upload > drive.log 2>&1 < /dev/null &
                                                  # ONCE: the supervisor starts this script again after every job
  python submission/derive/run.py --upload        # by hand, one job: exit code 3 = "run me again" (job time),
                                                  # 4 = another run.py is running (the supervisor's): leave it alone
  python submission/derive/run.py --status        # which steps are done

The start is the declared parent's model. One gain layer is fitted on it, on the start's own answers to maths practice
problems, by solution guidance (derive/sg/sguide.py): along the start's own answers to the problems it gets wrong at
least once, the target of every next token is the start's own distribution moved by what the practice set's worked
solution of THAT problem adds once the solution alone is discounted. The layer Dm is uploaded as soon as it exists,
checked on screens of the other kinds of task, replaced by the same layer at half strength (Dmh) if it does not hold
there, and uploaded again with its readings on the maths and word screens.

This file is an adaptation of derive/run.py of entry 0009611954-0015 (credited in METHOD.md, "Credits and
contribution"). Every function carries a mark on the line above it: "[0009611954-0015, unchanged]" (that entry's
function as it is there), "[0009611954-0015, adapted: ...]" (that entry's function with changes of ours: its structure
and many of its lines remain that entry's; the mark says what was changed) or "[ours]" (written for this entry, without
a counterpart in that file). The module head follows that entry's (the paths, PROFILE, CASE, PRACTICE, MAX_JOB, and
SIZES and EST as tables, whose values are this entry's); the imports hashlib and math and the names S_FIT, FLOORS,
HALF, RESERVE, SEND, LAST, REHEARSAL and SIDE_GPUS are this entry's. Inside the adapted functions the lines
we changed are marked "changed here". Every step writes its output once and is skipped when run again; a job stops
between steps before MAX_JOB minutes and the next call goes on; the long step (the fit) runs detached and is waited for
across jobs. The records of what was delivered (deliver/) belong to one work directory and one destination: a work
directory is not reused for another task.
Time guards read the run's deadline (/etc/axonry-deadline, else task.json -> run.deadline)."""
import argparse
import hashlib
import json
import math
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

# --- parameters (METHOD.md, "Method") ---
# the word list is only a screen here: sets.py makes it as the tail of its word pool, so pool and screen are the same size
SIZES = {"full": {"wpool": 300, "wdev": 300, "mpool": 500, "mdev": 200, "phold": 1, "pdev": 30, "idev": 120, "cdev": 120},
         "short": {"wpool": 240, "wdev": 240, "mpool": 380, "mdev": 160, "phold": 1, "pdev": 24, "idev": 100, "cdev": 100},
         # a wiring test of this script on a few problems (AX_SIZE=tiny); never used by a run
         "tiny": {"wpool": 8, "wdev": 8, "mpool": 24, "mdev": 6, "phold": 1, "pdev": 2, "idev": 8, "cdev": 8}}
S_FIT = ["--carrier", "gains", "--ref-src", "solution", "--wrong-once", "--layers", "4-21", "--lr", "2e-3", "--accum", "4",
         "--max-gen", "6144", "--max-problems", "250", "--holdout-frac", "0.15", "--eval-every", "250", "--eval-pairs", "100"]
FLOORS = [("pdev", 2), ("idev", 2), ("cdev", 2)]

# --- planned minutes (4 x RTX 4090) ---
EST = {"build": 12, "mpool": {"full": 38, "short": 30, "tiny": 3}, "fits": 45, "floors": 12, "maths": 16, "word": 12, "upload": 15, "export": 4}
HALF = "0.5"                                           # the strength of the fallback Dmh
MAX_JOB = 52
RESERVE = 30                                           # minutes kept for packaging, checking and sending what a step leaves to upload
SEND = 8                                               # minutes a send needs before the deadline to be started at all
LAST = EST["upload"] + 5 + EST["export"]               # the first upload's gate and the export before it: a fit still running with less cannot be delivered
T0 = time.time()
PEND = None
REHEARSAL = bool(os.environ.get("AX_REHEARSAL"))     # our own rehearsals: nothing is packaged, checked or uploaded
SIDE_GPUS = os.environ.get("AX_SIDE_GPUS", "1,2,3")     # the GPUs that sample the start's screens while the fits run


# [0009611954-0015, unchanged]
def task():
    return json.loads(TASK.read_text()) if TASK.exists() else {}


# [0009611954-0015, unchanged]
def minutes_left():
    p = Path("/etc/axonry-deadline")
    dl = int(p.read_text().strip()) if p.exists() else task().get("run", {}).get("deadline")
    return (dl - time.time()) / 60 if dl else float("inf")


# [0009611954-0015, unchanged]
def log(msg):
    print(f"[run {time.strftime('%H:%M:%S', time.gmtime())}, {minutes_left():.0f} min left] {msg}", flush=True)


# [0009611954-0015, unchanged]
def progress(line):
    """PROGRESS.md: its first line is the run's public status (one sentence)."""
    p = Path("PROGRESS.md")
    rest = p.read_text().splitlines()[1:] if p.exists() else []
    p.write_text("\n".join([line] + rest[-40:] + [f"- {time.strftime('%H:%M', time.gmtime())}Z {line}"]) + "\n")


# [ours]
class OutOfTime(Exception):
    """The time left of the whole run does not cover a step (and the upload after it): the run ends where it is."""


# [0009611954-0015, adapted: also asks whether the step and the upload after it fit the time left of the whole run]
def gate(minutes, step, reserve=RESERVE):
    """Stop between steps when this job would run past MAX_JOB minutes; the next call resumes here.
    changed here: a step is not started either when it, and `reserve` minutes for the upload after it, do not fit the
    time left of the whole run: starting the script again cannot help then, so the run ends (OutOfTime)."""
    if minutes_left() < minutes + reserve:
        wait_pending()
        raise OutOfTime(f"`{step}` needs {minutes} min and {reserve} min after it; {minutes_left():.0f} min are left")
    used = (time.time() - T0) / 60
    if used + minutes > MAX_JOB:
        wait_pending()
        log(f"job time: {used:.0f} min used, `{step}` needs {minutes}: stopping here, run me again to continue")
        sys.exit(3)


# [0009611954-0015, unchanged]
def run(cmd, env=None, check=True):
    cmd = [str(c) for c in cmd]
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=check, env={**os.environ, **(env or {})}).returncode


# [0009611954-0015, unchanged]
def out(cmd):
    return subprocess.run([str(c) for c in cmd], check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]


# [0009611954-0015, unchanged]
def model_path(m):
    return out([sys.executable, "-c", f"from wsp import case as C; print(C.model_path({CASE!r}, {m!r}))"])


# [0009611954-0015, unchanged]
def edits():
    return CASES / CASE / "edits"


# [0009611954-0015, unchanged]
def parent_ref():
    return os.path.relpath(CASES / CASE / json.loads((CASES / CASE / "case.json").read_text())["parent"], edits())


# [0009611954-0015, unchanged]
def has(p):
    p = Path(p)
    return p.exists() and p.stat().st_size > 0


# [0009611954-0015, unchanged]
def limit():
    return task().get("limits", {}).get("max_payload_bytes", 4194304)


# [0009611954-0015, unchanged]
def rows(p):
    return [json.loads(l) for l in open(p) if l.strip()]


# [0009611954-0015, unchanged]
def write_rows(p, rs):
    tmp = Path(f"{p}.tmp")
    with open(tmp, "w") as f:
        for r in rs:
            f.write(json.dumps(r) + "\n")
    tmp.rename(p)


# [0009611954-0015, unchanged]
def sample(model, set_name, name, n, salt, gpus=None):
    run([sys.executable, D / "ec" / "samp.py", CASE, model, set_name, "--name", name, "--n", n, "--salt", salt],
        env={"CUDA_VISIBLE_DEVICES": gpus} if gpus else None)


# [0009611954-0015, unchanged]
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


# [ours]
def edit_id(name):
    """The identity of an edit of this case: sha256 over its spec and its arrays (what an upload of it carries)."""
    h = hashlib.sha256()
    for suffix in (".json", ".npz"):
        h.update((edits() / f"{name}{suffix}").read_bytes())
    return h.hexdigest()


# [ours]
def package_id(pkg):
    """The identity of a packaged upload: sha256 of the manifest the toolkit wrote beside it (path, size and sha256 of
    every file it sends). After a send that ended well this is the manifest the toolkit read back from the remote."""
    return hashlib.sha256((Path(pkg) / "manifest.json").read_bytes()).hexdigest()


# [ours]
def edit_files(pkg):
    """The manifest's entries of a packaged upload without its report: what the admission check is about."""
    files = json.loads((Path(pkg) / "manifest.json").read_text())["files"]
    return sorted((f["path"], f.get("size"), f.get("sha256")) for f in files if not f["path"].endswith("REPORT.md"))


# [ours]
def target_id():
    """Where this run uploads to, as a hash without any secret: endpoint, bucket and prefix of task.json -> r2, the
    values the toolkit's uploader itself uses with --task (an empty prefix stays an empty prefix). A record of an
    upload counts only for the destination it was sent to."""
    r = task().get("r2")
    try:
        where = [r["endpoint"], r["bucket"], r["prefix"]]
    except (TypeError, KeyError):
        raise SystemExit("task.json has no complete r2 section (endpoint, bucket, prefix): where an upload goes cannot be told")
    return hashlib.sha256(json.dumps(where, separators=(",", ":")).encode()).hexdigest()[:16]


# [ours]
def remote():
    """What is known of the remote package: {"state": "UPLOADED" | "UPLOADING" | "UNKNOWN", name, tag, id (the edit's
    identity), package (the manifest's identity: everything that was sent), at, "last_ok": the last upload that ended
    well, as history only} or None when nothing was ever sent."""
    p = WORK / "deliver" / "remote.json"
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except (OSError, ValueError):
        return {"state": "UNKNOWN", "why": "remote.json could not be read"}


# [ours]
def set_remote(**kw):
    p = WORK / "deliver" / "remote.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({**kw, "target": target_id()}))
    os.replace(tmp, p)


# [ours]
def is_live(name):
    """True only when the last send ended well AND it carried exactly the edit `name` as it is now in this case."""
    r = remote()
    return (bool(r) and r.get("state") == "UPLOADED" and r.get("name") == name and r.get("id") == edit_id(name)
            and r.get("target") == target_id())


# [ours]  (the marker file's name is that entry's)
def delivered(name, tag, on):
    """True when this step delivered exactly the edit `name` as it is now: its marker carries the edit's identity,
    and (with --upload) the remote package is, as far as this run knows, still that edit."""
    marker = WORK / "deliver" / f"{CASE}__{name}.{tag}.{'uploaded' if on else 'checked'}"
    try:
        return marker.read_text().split()[:1] == [edit_id(name)] and (not on or is_live(name))
    except OSError:
        return False


# [0009611954-0015, adapted: the admission check on its own, the time read again before a send, one send, and the record of what is remote]
def deliver(name, notes, on, tag):
    """Package -> payload check -> axonry-check -> upload (with --upload). `tag` separates the uploads of one edit.
    changed here: it says what happened: "UPLOADED" (sent, and the send ended well), "CHECKED" (without --upload),
    "SKIPPED" (checked but not sent: too little time left). What is remote is kept in deliver/remote.json: UPLOADING
    from the moment a send starts, UPLOADED only after it ended well, UNKNOWN after a send that failed (the files of
    the upload before it may be overwritten in part); the last upload that ended well stays there as history only.
    A send is tried once: a failed one is not repeated here (the toolkit packages again on every call, so a second
    send would not be the package that was checked)."""
    marker = WORK / "deliver" / f"{CASE}__{name}.{tag}.{'uploaded' if on else 'checked'}"
    ident = edit_id(name)
    if delivered(name, tag, on):
        log(f"{name}: delivered before ({tag})")
        return "UPLOADED" if on else "CHECKED"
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
    # changed here: the admission check first, on its own; then the time left is read again, and a send is not started
    # with less than SEND minutes left (a send still on its way at the deadline does not count and may spoil the upload
    # before it; this lowers that risk, it does not remove it).
    if subprocess.run(["axonry-check", str(pkg), "--task", str(TASK)]).returncode != 0:
        raise SystemExit(f"{name}: the admission check failed: not uploaded (read its output above)")
    stamp = lambda: time.strftime("%H:%M:%SZ", time.gmtime())  # noqa: E731
    if not on:
        marker.write_text(f"{ident} {stamp()}")
        log(f"{name}: checked")
        return "CHECKED"
    before, checked, checked_edit = remote(), package_id(pkg.parent), edit_files(pkg.parent)
    if minutes_left() < SEND:
        log(f"{name}: checked, but {minutes_left():.0f} min are left: NOT sent ({tag}); remote: {before}")
        return "SKIPPED"
    last_ok = before if before and before.get("state") == "UPLOADED" else (before or {}).get("last_ok")
    last_ok = {k: v for k, v in (last_ok or {}).items() if k != "last_ok"} or None
    set_remote(state="UPLOADING", name=name, tag=tag, id=ident, package=checked, at=stamp(), last_ok=last_ok)
    if subprocess.run([str(c) for c in up]).returncode != 0:
        set_remote(state="UNKNOWN", name=name, tag=tag, id=ident, package=checked, at=stamp(), last_ok=last_ok, why="the send failed")
        raise SystemExit(f"{name}: the upload failed ({tag}): read its output above; the remote package is UNKNOWN now")
    sent = package_id(pkg.parent)                       # the manifest of the send itself: the toolkit read it back from the remote
    if edit_files(pkg.parent) != checked_edit:          # the edit that went out is not the edit that was checked
        set_remote(state="UNKNOWN", name=name, tag=tag, id=ident, package=sent, checked=checked, at=stamp(), last_ok=last_ok,
                   transport_completed=True, why="the edit files of the sent package differ from the checked ones")
        raise SystemExit(f"{name}: the send ended, but the edit files that were sent differ from the ones that were checked: "
                         f"NOT confirmed ({tag}); nothing is sent again")
    if sent != checked:                                 # the same edit files; only the report's text differs
        log(f"{name}: note: the report of the sent package ({sent[:12]}) differs from the checked one ({checked[:12]}); the edit files are the same")
    set_remote(state="UPLOADED", name=name, tag=tag, id=ident, package=sent, checked=checked, at=stamp(), last_ok=last_ok)
    marker.write_text(f"{ident} {stamp()} {sent}")
    log(f"{name}: checked and uploaded ({tag}); edit {ident[:12]}, package {sent[:12]}")
    return "UPLOADED"


# [0009611954-0015, unchanged]
def join(name, parts):
    """An edit that applies the given edits of the case one after another (all stand on the parent)."""
    specs = [json.loads((edits() / f"{p}.json").read_text()) for p in parts]
    spec = {"base": specs[0]["base"], "parent": specs[0]["parent"], "ops": [op for s in specs for op in s["ops"]]}
    (edits() / f"{name}.json").write_text(json.dumps(spec))
    log(f"{name} = " + " then ".join(parts) + f" ({len(spec['ops'])} ops)")


# [0009611954-0015, adapted: the base profile is passed]
def export(fit_dir, name, levels=None):
    run([sys.executable, D / "ec" / "fit_gains.py", "export", "--base", PROFILE, "--fits", fit_dir, "--k", "1.0", "--name", name,
         "--spec-dir", edits(), "--parent", parent_ref()] + (["--levels", levels] if levels else []))


# [0009611954-0015, unchanged]
def _by(rs):
    d = {}
    for r in rs:
        d.setdefault(r["id"], []).append(r)
    return d


# [0009611954-0015, adapted: the wait ends when too little time is left for an upload]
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
        if minutes_left() < LAST:                       # changed here: what it would leave could not be uploaded any more
            raise OutOfTime(f"{tag} is still running with {minutes_left():.0f} min left; the upload after it needs {LAST}")
        if (time.time() - T0) / 60 > MAX_JOB - 1:
            log(f"job time: {tag} is still running (detached); run me again to continue")
            sys.exit(3)
        time.sleep(20)
    if not has(done):
        tail = logf.read_text().splitlines()[-6:] if logf.exists() else []
        raise SystemExit(f"{tag} ended without {done}: " + " | ".join(tail)[:600])
    return True


# [0009611954-0015, unchanged]
def dev(models, sets_n, salt="dev"):
    """Screens for the given models: runs <model>__<set>.jsonl (skipped when present)."""
    runs = WORK / "runs" / CASE
    for m in models:
        for s, n in sets_n:
            if not has(runs / f"{m}__{s}.jsonl"):
                sample(m, s, m, n, salt if s != "wdev" else "pool")


# [0009611954-0015, unchanged]
def reading(m, s):
    runs = WORK / "runs" / CASE
    return out([sys.executable, D / "pairs.py", "compare", runs / f"base__{s}.jsonl", runs / f"{m}__{s}.jsonl"])


# [0009611954-0015, unchanged]
def rule(m):
    runs = WORK / "runs" / CASE
    pair = lambda s: [runs / f"base__{s}.jsonl", runs / f"{m}__{s}.jsonl"]
    cmd = [sys.executable, D / "pairs.py", "rule", "--puzzles", *pair("pdev"), "--requests", *pair("idev"), "--choice",
           *pair("cdev")]
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    print(r.stdout, flush=True)
    return r.returncode == 0, r.stdout.strip().splitlines()


# [ours]
def fit_running():
    """True while the detached fit (started by this job or an earlier one) is alive."""
    try:
        return _alive(int((WORK / "fits.pid").read_text()))
    except (OSError, ValueError):
        return False


# [0009611954-0015, unchanged]
def _alive(pid):
    try:
        st = Path(f"/proc/{pid}/stat").read_text()
        return st.split(") ", 1)[1][0] not in "ZX"
    except (OSError, IndexError):
        return False


# [0009611954-0015, adapted: one pool (maths) instead of that entry's several]
def pools(size, notes):
    """The start's own answers to the maths pool, four answers a problem."""
    z, runs, sets = SIZES[size], WORK / "runs" / CASE, CASES / CASE / "sets"
    if not has(sets / "mpool.json"):
        run([sys.executable, D / "sets.py", CASE] + [x for k in ("wpool", "wdev", "mpool", "mdev", "phold", "pdev", "idev", "cdev")
                                                     for x in (f"--{k}", z[k])])
    if not has(runs / "pool__mpool.jsonl"):
        gate(EST["mpool"][size], "maths pool")
        progress("The start's own answers to the maths pool.")
        sample("base", "mpool", "pool", 4, "pool")
    complete("pool", "mpool", 4)
    kinds = lambda rs: (sum(1 for v in _by(rs).values() if 0 < sum(bool(x["correct"]) and not x["cut"] for x in v) < len(v)),
                        sum(1 for v in _by(rs).values() if not any(bool(x["correct"]) and not x["cut"] for x in v)))
    m = rows(runs / "pool__mpool.jsonl")
    notes.append(f"Pool ({size}): maths {len(_by(m))} problems x 4: {kinds(m)[0]} answered both ways, {kinds(m)[1]} never right.")


# [0009611954-0015, adapted: one fit (the solution-guidance layer); only its start is gated; the screens beside it are the three the choice needs]
def fits(notes):
    """Dm on GPU 0 (detached); meanwhile the start answers the screens on the other GPUs."""
    runs, fd = WORK / "runs" / CASE, WORK / "fits"
    fd.mkdir(parents=True, exist_ok=True)
    complete("pool", "mpool", 4)                        # a pool file restored short would be fitted as if it were whole
    mark, script = fd / "fits.done", fd / "fits.sh"
    todo = not has(fd / "Dm.ok")                        # state.pt alone is not the end: it is also written midway
    if todo and not has(script):
        cmd = [sys.executable, D / "sg" / "sguide.py", "--pool", runs / "pool__mpool.jsonl", *S_FIT, "--profile", PROFILE, "--model", model_path("base"), "--out", fd / "Dm"]
        script.write_text("\n".join([
            "#!/bin/bash",
            f"[ -s {fd}/Dm.ok ] || ( CUDA_VISIBLE_DEVICES=0 TRITON_CACHE_DIR={WORK}/triton-0 " + " ".join(map(str, cmd))
            + f" > {fd}/Dm.log 2>&1 && grep -q '^\\[sd\\] done' {fd}/Dm.log && [ -f {fd}/Dm/state.pt ] && date > {fd}/Dm.ok )",
            f"[ -s {fd}/Dm.ok ] && date > {mark}"]) + "\n")
    # changed here: beside the fit, the start answers only the three screens the choice needs (puzzles, requests,
    # multiple choice); its maths and word screens are read later, with the delivered edit's (they decide nothing)
    side = [(s_, n, "dev") for s_, n in FLOORS]
    if todo and not fit_running():                      # changed here: only the START of the fit is gated; a fit that
        gate(30, "the fit")                             # is done goes to its export, one that runs is waited for
    if todo:
        detached("fits", ["bash", script], mark, what="Fitting the solution-guidance layer on the start (GPU 0).", wait=False)
    for s_, n, salt in side:                            # the other GPUs: the start on the screens, while the fit runs
        # changed here: once the fit is done, its export and the first upload come first, and a screen that no longer
        # fits the time left is not started beside the fit (that would end the run): screens() takes the rest afterwards
        if has(mark) or minutes_left() < EST["floors"] + RESERVE:
            break
        if not has(runs / f"base__{s_}.jsonl"):
            gate(EST["floors"], f"the start on {s_}")
            sample("base", s_, "base", n, salt, SIDE_GPUS)
    if not has(mark):
        detached("fits", ["bash", script], mark)
    if not has(fd / "Dm.ok") or not has(fd / "Dm" / "state.pt"):
        raise SystemExit("the fit's end marker or its final state is missing although the fit step reported done: nothing is exported")
    if not has(edits() / "Dm.json"):
        export(fd / "Dm", "Dm")
    if not has(edits() / "Dmh.json"):                   # the same layer at half strength: the fallback of the check
        run([sys.executable, D / "ec" / "fit_gains.py", "export", "--base", PROFILE, "--fits", fd / "Dm", "--k", HALF, "--name", "Dmh",
             "--spec-dir", edits(), "--parent", parent_ref()])
    lg = fd / "Dm.log"
    if lg.exists():
        notes += ["Fit Dm:"] + ["    " + l for l in lg.read_text().splitlines() if l.startswith(("[sd] pool", "[sd-held]"))][-3:]


# [ours]
def screens():
    """The start's three floor screens that the fit's time did not cover (all GPUs are free now)."""
    runs = WORK / "runs" / CASE
    for s_, n, salt in [(s_, n, "dev") for s_, n in FLOORS]:
        if not has(runs / f"base__{s_}.jsonl"):
            gate(EST["floors"], f"the start on {s_}")
            progress("The start's own answers on the screens.")
            sample("base", s_, "base", n, salt)


# [ours]
def complete(m, s, n):
    """Run <m>__<s> holds every problem of screen s with draws 0..n-1 exactly once (pairs.py reads only the overlap)."""
    ids = json.loads((CASES / CASE / "sets" / f"{s}.json").read_text())
    got = [(r["id"], r["k"]) for r in rows(WORK / "runs" / CASE / f"{m}__{s}.jsonl")]
    if len(got) != len(set(got)) or set(got) != {(i, k) for i in ids for k in range(n)}:
        raise SystemExit(f"{m}__{s}: {len(got)} rows, {len(set(got))} distinct, expected {len(ids)} problems x {n}: not read")


# [ours]
def put(name, notes, on, tag):
    """-> "UPLOADED" | "CHECKED" | "SKIPPED" (see deliver); a rehearsal of ours says "REHEARSAL"."""
    if REHEARSAL:
        (CASES / CASE / f"report_{name}.{tag}.md").write_text("\n".join(notes) + "\n")
        log(f"rehearsal: {name} ({tag}) would be delivered here")
        return "REHEARSAL"
    return deliver(name, notes, on, tag)


# [0009611954-0015, adapted: the floor rule applied to one edit, on complete rows only]
def floors_of(m):
    """The rule of pairs.py on puzzles, requests and multiple choice -> (holds, summed difference in points)."""
    runs = WORK / "runs" / CASE
    if not all(has(runs / f"{m}__{s}.jsonl") for s, _ in FLOORS):
        gate(EST["floors"], f"floors of {m}")
        progress(f"Checking {m} on puzzles, requests and multiple choice.")
        dev([m], FLOORS)
    for s, n in FLOORS:
        complete("base", s, n)
        complete(m, s, n)
    ok, lines = rule(m)
    return ok, sum(gain(m, s) for s, _ in FLOORS)


# [ours]
def floor_notes(m, notes):
    """The readings behind the check, from the rows on disk (complete rows only)."""
    runs = WORK / "runs" / CASE
    if not all(has(runs / f"{x}__{s}.jsonl") for x in ("base", m) for s, _ in FLOORS):
        raise SystemExit(f"the rows behind the check of {m} are missing: its saved verdict is not reported without them")
    for s, n in FLOORS:
        complete("base", s, n)
        complete(m, s, n)
    ok, lines = rule(m)
    notes += [f"`{m}` against the start on the screens it must hold (puzzles, requests, multiple choice): {'HOLDS' if ok else 'DOES NOT HOLD'}"] + ["    " + l for l in lines]


# [0009611954-0015, unchanged]
def gain(m, s):
    """The paired difference (points) of model m against the start on screen s."""
    g = re.search(r"edit [\d.]+%: ([+-][\d.]+) \+- ([\d.]+)", reading(m, s))
    return float(g.group(1)) if g else float("nan")


# [ours]
def stopped(why):
    """The public status line of a job that ends by an error, with what is known of the remote package."""
    try:
        r = remote()
        progress(f"Stopped by an error: {why[:140]} Remote state: {(r or {}).get('state', 'nothing sent')} ({(r or {}).get('name')}).")
    except Exception:  # noqa: BLE001 - the error itself is what must reach the caller
        pass


# [0009611954-0015, adapted: one run at a time, no run without a deadline, the status on errors]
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
        for n in ("pool__mpool", "base__mdev", "base__pdev", "base__idev", "base__cdev", "base__wdev",
                  "Dm__pdev", "Dm__idev", "Dm__cdev", "Dm__mdev", "Dm__wdev"):
            print(f"{n:<16} {'done' if has(runs / f'{n}.jsonl') else 'todo'}")
        for n in ("Dm", "Dmh"):
            print(f"{n:<16} {'built' if has(edits() / f'{n}.json') else 'todo'}")
        print("uploads:", " ".join(p.name for p in (WORK / "deliver").glob("*.uploaded")) if (WORK / "deliver").exists() else "")
        return
    # changed here: one run.py at a time for this work directory (the supervisor's job and a job started by hand never
    # overlap), and no run without a deadline (a rehearsal of ours sets AX_REHEARSAL and may have none)
    import fcntl
    WORK.mkdir(parents=True, exist_ok=True)
    lock = open(WORK / "run.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another run.py is running in this work directory: this one leaves (exit code 4)", flush=True)
        sys.exit(4)
    if not REHEARSAL and not (math.isfinite(minutes_left()) and minutes_left() > 0):
        raise SystemExit("no finite deadline in the future (/etc/axonry-deadline, task.json run.deadline): not started")
    try:
        steps(a, par, runs)
    except SystemExit as e:
        if e.code not in (None, 0, 3, 4):               # an error, not "run me again": the public status says so
            stopped(str(e.code))
        raise
    except OutOfTime as e:
        wait_pending()
        r = remote()
        log(f"out of time: {e}: ending here; remote: {r}")
        progress(f"Out of time for the next step; remote state: {(r or {}).get('state', 'nothing sent')} ({(r or {}).get('name')}).")
        log(f"RUN_END (out of time; remote {r})")
    except Exception as e:  # noqa: BLE001 - a step's command that failed, or anything else: said, then raised as it is
        stopped(f"{type(e).__name__}: {e}")
        raise


# [0009611954-0015, adapted: the body of that entry's main() reduced to this entry's one layer and its delivery rule]
def steps(a, par, runs):
    log(f"start = parent {par}; {minutes_left():.0f} min left")
    if not (CASES / CASE / "case.json").exists():
        run([sys.executable, "-m", "wsp.case", "init", CASE, "--profile", PROFILE, "--parent",
             Path(par) / "edit" / "edit.json", "--practice", *PRACTICE, "--dev", "64", "--holdout", "64"])
    sz = WORK / "sizes.json"
    if not sz.exists():
        sz.parent.mkdir(parents=True, exist_ok=True)
        sz.write_text(json.dumps({"size": os.environ.get("AX_SIZE") or ("full" if minutes_left() >= 300 else "short")}))
    size = json.loads(sz.read_text())["size"]
    if size == "tiny":
        S_FIT[S_FIT.index("--max-problems") + 1] = "6"
        S_FIT[S_FIT.index("--eval-pairs") + 1] = "4"
    up = EST["upload"]
    notes = ["# Solution guidance on the parent: one maths gain layer from the practice set's own worked solutions", ""]
    progress("Building the start and collecting its own answers.")
    if not has(runs / "pool__mpool.jsonl"):
        gate(EST["build"], "start build")
        model_path("base")
    pools(size, notes)
    fits(notes)
    # ---- first upload: Dm, before any screen of it, so that the run cannot end with nothing delivered
    # changed here: only before the choice. A later job never sends Dm again over an edit that was chosen and sent.
    verdict = WORK / "d_check.json"
    if not verdict.exists() and not (not REHEARSAL and delivered("Dm", "first", a.upload)):
        gate(up + 2, "first upload", reserve=3)         # an upload keeps no time for another upload after it
        put("Dm", notes + ["", "First upload: `Dm` (the maths layer), not yet measured in this run."], a.upload, "first")
    screens()
    # ---- the check that decides what stays (fixed before any reading): Dm must hold the other kinds of task
    if not verdict.exists():
        ok, total = floors_of("Dm")
        chosen, half = "Dm", []
        if not ok:
            chosen = "Dmh"                              # the smaller change replaces it whether or not it can be checked
            if minutes_left() > 2 * up + EST["floors"]:
                half = [("Dmh", *floors_of("Dmh"))]
        verdict.write_text(json.dumps({"chosen": chosen, "d_holds": ok, "d_sum": total,
                                       "halves": [{"edit": c[0], "holds": c[1], "sum": c[2]} for c in half]}))
    v = json.loads(verdict.read_text())
    chosen = v["chosen"]
    for m in ["Dm"] + [h["edit"] for h in v.get("halves", [])]:
        floor_notes(m, notes)
    if chosen != "Dm":
        h = {c["edit"]: c for c in v.get("halves", [])}.get(chosen)
        notes.append("`Dm` did not hold the other kinds of task: `Dmh` (the same layer at half strength) replaces it; "
                     + ("it was not checked in the time left." if h is None else "it holds them." if h["holds"] else
                        "it does NOT hold them either: it is delivered as the smaller change, and this is a floor failure."))
        if REHEARSAL or not delivered(chosen, "second", a.upload):
            gate(up, "second upload", reserve=3)
            put(chosen, notes + ["", "Second upload: `Dmh` replaces `Dm`."], a.upload, "second")
    else:
        notes.append("`Dm` holds the other kinds of task: it stays.")
        # changed here: the chosen Dm is confirmed too: after a send of it that failed in an earlier job it is sent again
        if not REHEARSAL and not delivered("Dm", "first", a.upload) and not delivered("Dm", "final", a.upload):
            gate(up, "upload of the chosen Dm", reserve=3)
            put("Dm", notes + ["", "Upload of `Dm` again: its earlier upload is not confirmed."], a.upload, "first")
    log(f"chosen: {chosen}; remote now: {remote()}")
    # ---- readings of the delivered edit on the kinds it was fitted for, while time allows (reported only)
    for s, est in (("mdev", EST["maths"]), ("wdev", EST["word"])):
        todo = [m for m in ("base", chosen) if not has(runs / f"{m}__{s}.jsonl")]
        if todo and minutes_left() > 2 * up + est * len(todo):
            gate(est * len(todo), f"{s} of {' and '.join(todo)}")
            progress(f"Measuring the start and {chosen} on {'word problems' if s == 'wdev' else 'maths'}.")
            for m in todo:
                sample(m, s, m, 4, "pool" if s == "wdev" else "dev")
        if has(runs / f"{chosen}__{s}.jsonl") and has(runs / f"base__{s}.jsonl"):
            complete("base", s, 4)
            complete(chosen, s, 4)
            notes.append(f"`{chosen}` {'word problems' if s == 'wdev' else 'maths'}: " + reading(chosen, s))
    if minutes_left() > up + 15:                        # a re-upload that only renews the report must not be cut by the deadline
        notes += ["", f"Final upload: `{chosen}` (the same edit as delivered above, with the readings of this run)."]
        put(chosen, notes, a.upload, "final")
    else:
        (CASES / CASE / f"report_{chosen}_notes.md").write_text("\n".join(notes) + "\n")
    r = remote()
    if REHEARSAL:
        progress(f"Done (rehearsal): {chosen} would be uploaded.")
    elif not a.upload:
        progress(f"Done: {chosen} is packaged and checked; no upload was asked for.")
    elif is_live(chosen):
        progress(f"Done: {chosen} is uploaded.")
    else:                                               # the chosen edit is not what a finished send carried
        progress(f"Ended: {chosen} was chosen but is NOT confirmed as uploaded; remote state: {(r or {}).get('state', 'nothing sent')} ({(r or {}).get('name')}).")
    log(f"RUN_END (chosen {chosen}; remote {r})")


if __name__ == "__main__":
    main()
