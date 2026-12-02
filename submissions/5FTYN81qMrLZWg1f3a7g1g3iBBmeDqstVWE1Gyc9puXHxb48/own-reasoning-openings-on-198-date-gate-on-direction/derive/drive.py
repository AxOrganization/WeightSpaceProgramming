"""drive.py: the whole method as one resumable job (see METHOD.md).

  python submission/derive/drive.py --task task.json >> drive.log 2>&1
  python submission/derive/drive.py --status

The command starts the job in a session of its own (no time limit or closed connection of the shell that called it
reaches it) and returns; while a job runs, the same command starts nothing. Each step runs in a session of its own too:
a job started again after a stop waits for a step the stopped job left running instead of starting it twice.

The start is the parent named in entry.json, as the task places it in <sid>/edit/.
  0 toolkit  our sets are written beside the toolkit's practice sets: if those cannot be written (the sandbox mounts the
             toolkit read-only), the job and every step run on an unchanged copy of it, /workspace/work/WSP
  1 setup    the case e18 on the start (the toolkit's practice families), our sets (e18_sets.py), the start built
  2 answers  two queues side by side (GPUs 0-1 | 2-3), every run the profile's own sampling and token limit (a run that
             fails does not stop the others):
             start: ffdev x2, fffit x2, ffp x2, the argument opening on fffit + ffp x2 (e18_open.py o2), anchx x2,
             devmc4 x4, the ordering opening on ldfit + ldp x2 (L3), the date opening on dufit + dup x2 (D) |
             start: anch52s x2, anch52 x1, anchpz x1, lddev x2, ldfit x2, ldp x2, dudev x2, dufit x2, dup x2,
             devguard x4, devmc10 x4
  3 hold     the anchor runs (anchx, anchpz, anch52) without the five- and seven-object and the date puzzles: the
             layer changes those kinds, so it must not hold the start's answers to them
  4 gates    gate P (the argument opening; otherwise nothing is fitted), gate PL (the ordering opening; otherwise
             arms E and C are not fitted), gate PD (the date opening; otherwise arm E is not fitted) (e18_rules.py);
             the first two arms of E, C, B that the gates allow are fitted
  5 fits     one GPU each, two seeds an arm, on the openings' right answers with the anchors held
  6 arms     each arm the mean of its two fits at dose 1, built, read on ffdev (C and E also on lddev, E on dudev x2);
             gate R
  7 guards   the arms past gate R in their fixed order (E, C, B): devguard x2, devmc4 x2, devmc10 x2 (four GPUs);
             the first with no break on them is the one delivered, and the next arm is read only if it has a break
  8 deliver  that arm (e18_rules.py): package, admission check, upload; or nothing
A step that has ended is marked and not run again: after a stop (`--status` says no job runs), start the same command
again. Lines `drive: ...` say where it is; the last, `DRIVE DONE: ...`, names what was delivered."""
import argparse
import fcntl
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

D = Path(__file__).resolve().parent
SUB = D.parent
CASE = "e18"
OPENING = "o2"        # the argument opening our lab chose by gate P (METHOD.md); gate P is read again in the run
LD_OPENING = "L3"     # the ordering opening our lab chose by gate PL; gate PL is read again in the run
DU_OPENING = "D2"     # the date opening our lab chose; gate PD is read again in the run
RESERVE = 40          # minutes kept for the report and the upload
WORK = Path(os.environ.get("WSP_WORK", "/workspace/work/wsp"))
RUNS = WORK / "runs" / CASE
STEPS = WORK / "drive_e18"
LOGS = STEPS / "logs"
PRACTICE = ["gsm8k_train", "math_train", "mmlupro", "mmlucf", "bbhsynth", "ifsynth", "tuluif"]
HOLD = ["base__anchx", "base__anchpz", "base__anch52s", "base__anch52"]   # anchx / anchpz / anch52 after step 3
CHANGED = ("bbhsynth_logical_deduction_five_objects", "bbhsynth_logical_deduction_seven_objects",
           "bbhsynth_date_understanding")      # the kinds the layer changes: not held by the anchors
SFT = ["--objective", "sft", "--kl", "3", "--anchor", "math", "mmlu", "bbhsynth", "ifsynth", "tuluif",
       "--anchor-n", "2000", "--max-len", "20000", "--window", "128", "--params", "gains", "--layers", "4-21"]
FF_RUNS = [f"base__fffit.{OPENING}", f"base__ffp.{OPENING}"]
LD_RUNS = [f"base__ldfit.{LD_OPENING}", f"base__ldp.{LD_OPENING}"]
DU_RUNS = [f"base__dufit.{DU_OPENING}", f"base__dup.{DU_OPENING}"]
ARMS = {   # exactly as in our lab; the order is the delivery order (METHOD.md, "The layer")
    "E": ["--runs", *FF_RUNS, *LD_RUNS, *DU_RUNS, *HOLD] + SFT,
    "C": ["--runs", *FF_RUNS, *LD_RUNS, *HOLD] + SFT,
    "B": ["--runs", *FF_RUNS, *HOLD] + SFT,
}
READS = {"E": ("ffdev", "lddev", "dudev"), "C": ("ffdev", "lddev"), "B": ("ffdev",)}
PAIRS = (("0", "1", "0,1"), ("2", "3", "2,3"))   # the first / second arm fitted: fit seed 0, fit seed 1, dev reads
_LOCK = threading.Lock()


def log(msg):
    with _LOCK:
        print(f"drive: [{time.strftime('%H:%M:%S', time.gmtime())}] {msg}", flush=True)


def deadline():
    p = Path("/etc/axonry-deadline")
    if p.exists():
        return float(p.read_text().strip())
    m = STEPS / "deadline"
    if not m.exists():
        m.write_text(str(time.time() + 6 * 3600))
    return float(m.read_text())


def left():
    return (deadline() - time.time()) / 60


def done(name):
    return (STEPS / f"{name}.done").exists()


def mark(name, note=""):
    (STEPS / f"{name}.done").write_text(f"{time.strftime('%H:%M:%SZ', time.gmtime())} {note}\n")


def summary(path):
    keys = ("vs base on", " on ", "acc ", "FIT OK", "examples", "payload", "ops on", "sets:", "error", "Error")
    try:
        lines = [x for x in Path(path).read_text(errors="replace").splitlines() if any(k in x for k in keys)]
    except OSError:
        return ""
    return lines[-1][:300] if lines else ""


def step(name, cmd, need, cap, gpus=None):
    """One command; skipped when it ended before; not started when fewer than need + RESERVE minutes are left;
    stopped after `cap` minutes or when only RESERVE minutes are left. It runs in a session of its own and writes its
    exit status to <name>.rc: a step that an earlier job of this method left running is waited for, not started twice,
    and one that ended well after its job had stopped is kept."""
    if done(name):
        return True
    pidf, rcf = STEPS / f"{name}.pid", STEPS / f"{name}.rc"
    old = alive(pidf)
    if old:
        t0 = time.time()
        log(f"{name} is still running from an earlier job (pid {old}): waiting for it, not starting it again")
        while alive(pidf) and time.time() - t0 < 60 * max(1.0, min(cap, left() - RESERVE)):
            time.sleep(10)
        if alive(pidf):
            stop_group(old)
            return ended(name, 124, t0)
        if exit_status(rcf) is not None:
            return ended(name, exit_status(rcf), t0)
        log(f"{name} stopped without an exit status: it is run again")
    elif pidf.exists() and exit_status(rcf) == 0:
        log(f"{name} ended well after the job that started it had stopped: kept")
        return ended(name, 0, time.time())
    if left() < need + RESERVE:
        log(f"{name} not started: {left():.0f} min left (it needs about {need} + {RESERVE})")
        return False
    env = dict(os.environ)
    if gpus is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpus
    t0 = time.time()
    log(f"{name} starts ({left():.0f} min left){' on GPUs ' + gpus if gpus else ''}")
    rcf.unlink(missing_ok=True)
    with open(LOGS / f"{name}.log", "w") as fo:
        p = subprocess.Popen(["sh", "-c", '"$@"; r=$?; echo $r > "$0"; exit $r', str(rcf), *[str(c) for c in cmd]],
                             env=env, stdin=subprocess.DEVNULL, stdout=fo, stderr=subprocess.STDOUT,
                             start_new_session=True)
        pidf.write_text(f"{p.pid}\n")
        try:
            rc = p.wait(timeout=60 * max(1.0, min(cap, left() - RESERVE)))
        except subprocess.TimeoutExpired:
            stop_group(p.pid)
            p.wait()
            rc = 124
    return ended(name, rc, t0)


def ended(name, rc, t0):
    log(f"{name} ended, exit {rc}, {(time.time() - t0) / 60:.0f} min: {summary(LOGS / f'{name}.log')}")
    (STEPS / f"{name}.pid").unlink(missing_ok=True)
    if rc == 0:
        mark(name)
    return rc == 0


def alive(pidf):
    """The pid in pidf while that process still runs this step (its command line names the step's .rc file), else
    None."""
    try:
        pid = int(pidf.read_text().split()[0])
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (OSError, ValueError, IndexError):
        return None
    return pid if str(pidf.with_suffix(".rc")).encode() in cmdline else None


def exit_status(rcf):
    try:
        return int(rcf.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def stop_group(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass


def py(*args):
    return [sys.executable, *args]


def run(gpus, model, s, n, need, cap):
    return step(f"run_{model}__{s}", py("-m", "wsp.case", "run", CASE, model, s, "--n", n), need, cap, gpus)


def opening(name, gpus, need, cap, *sets):
    return step(f"open_{name}", py(str(D / "e18_open.py"), CASE, "base", name, 2, *sets), need, cap, gpus)


def build(name):
    return step(f"build_{name}", py("-c", f"from wsp import case as K; print(K.model_path('{CASE}', '{name}'))"),
                10, 40)


def queue(*steps):
    """Steps in order; the first that fails ends the queue -> True when all passed."""
    for s in steps:
        if not s():
            return False
    return True


def each(*steps):
    """Steps in order, every one tried whatever the others did -> True when all passed."""
    return all([s() for s in steps])


def side_by_side(*queues):
    out = [None] * len(queues)

    def go(i, q):
        out[i] = q()

    ts = [threading.Thread(target=go, args=(i, q)) for i, q in enumerate(queues)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return out


def rules(*args):
    r = subprocess.run(py(str(D / "e18_rules.py"), *args), capture_output=True, text=True)
    return r.stdout.strip()


def hold():
    """Step 3: the anchor runs anchx / anchpz / anch52 without the five- and seven-object and the date puzzles
    (rewritten under their own names: the toolkit's fit holds out every set no fitted run is named after)."""
    if done("hold"):
        return True
    n = 0
    for run_name in ("base__anchx", "base__anchpz", "base__anch52"):
        p = RUNS / f"{run_name}.jsonl"
        keep = [x for x in p.read_text().splitlines(keepends=True) if x.strip() and not json.loads(x)["id"].startswith(CHANGED)]
        tmp = p.with_suffix(".part")
        tmp.write_text("".join(keep))
        tmp.replace(p)
        n += len(keep)
    mark("hold", f"{n} anchor answers kept")
    log(f"hold: the anchor runs without the five- / seven-object and the date puzzles ({n} answers kept)")
    return True


def toolkit():
    """Step 0. Our sets (step 1) are written beside the toolkit's practice sets. If those cannot be written (the sandbox
    mounts the toolkit read-only), the job, and every step it starts, runs on an unchanged copy of the toolkit in
    WORK.parent / "WSP" (/workspace/work/WSP), made once: a job started again uses the same copy."""
    r = subprocess.run(py("-c", "import wsp.common as c, wsp.data as d; print(d.PRACTICE_DIR); print(c.REPO)"),
                       capture_output=True, text=True)
    if r.returncode:
        return log(f"toolkit: not importable ({(r.stderr.strip().splitlines() or ['?'])[-1][:200]})")
    practice, repo = (Path(x) for x in r.stdout.strip().splitlines()[-2:])
    try:
        fd, probe = tempfile.mkstemp(dir=practice)
        os.close(fd)
        os.unlink(probe)
        return log(f"toolkit: {repo} (its practice sets can be written)")
    except OSError:
        pass
    copy = WORK.parent / "WSP"
    try:
        if not (copy / "wsp" / "data.py").exists():
            part = WORK.parent / "WSP.part"
            shutil.rmtree(part, ignore_errors=True)
            subprocess.run(["cp", "-rL", str(repo), str(part)], check=True, capture_output=True)
            subprocess.run(["chmod", "-R", "u+w", str(part)], check=True, capture_output=True)
            part.rename(copy)
    except (OSError, subprocess.CalledProcessError) as e:
        return log(f"toolkit: {repo} cannot be written and no copy could be made ({str(e)[:200]})")
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(copy)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p != str(copy)])
    log(f"toolkit: {repo} cannot be written; the job and every step run on an unchanged copy of it, {copy}")


def locate(task):
    """(the start's edit.json, the start's sid, the base) as the task places them."""
    entry = json.loads((SUB / "entry.json").read_text())
    tdir = Path(task).resolve().parent
    sid = entry["parent"]
    start = tdir / sid / "edit" / "edit.json"
    t = json.loads(Path(task).read_text())
    offered = {s.get("sid") for s in t.get("starts", []) if isinstance(s, dict)}
    if offered and sid not in offered:
        raise SystemExit(f"the task does not offer the parent {sid} (starts: {sorted(offered)})")
    if not start.exists():
        raise SystemExit(f"the parent's edit is not at {start}")
    return start, sid, entry["base"]


def write_report(arm, readings):
    p = WORK / "REPORT_e18.md"
    head = (f"# Report\n\nDelivered: {arm or 'nothing'} (the arm the delivery rule of METHOD.md chooses; e18_rules.py).\n"
            f"Every reading below is on practice problems or on our generated arguments, orderings and dates, paired by "
            f"problem.\n\n")
    notes = WORK / "NOTES_e18.md"
    body = notes.read_text() + "\n\n" if notes.exists() else ""
    p.write_text(head + body + "## Readings (e18_rules.py)\n```\n" + readings + "\n```\n")
    return p


def deliver(arm, task, no_upload):
    readings = rules(str(RUNS))
    rep = write_report(arm, readings)
    up = py("-m", "wsp.upload", CASE, arm, "--report", str(rep))
    if subprocess.run(up + ["--dry-run"], stdout=subprocess.DEVNULL).returncode != 0:
        log(f"{arm}: packaging failed (wsp.upload --dry-run)")
        return False
    pkg = WORK / "deliver" / f"{CASE}__{arm}" / "edit"
    if no_upload:
        log(f"{arm} packaged at {pkg} (rehearsal: nothing checked or uploaded)")
        return True
    chk = subprocess.run(["axonry-check", str(pkg), "--task", task], capture_output=True, text=True)
    log(f"axonry-check: exit {chk.returncode}\n{chk.stdout[-1500:]}{chk.stderr[-500:]}")
    if chk.returncode != 0:
        log(f"{arm}: the admission self-check failed: nothing uploaded")
        return False
    rc = subprocess.run(up + ["--task", task]).returncode
    log(f"{arm} {'uploaded' if rc == 0 else 'NOT uploaded (wsp.upload failed: read the log)'}")
    return rc == 0


LOCK = []   # the open lock file while this process is the job


def take_lock():
    """-> True when this process now holds the job's lock (no other job of this method runs); held until it ends."""
    fd = os.open(STEPS / "drive.lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return False
    LOCK.append(fd)
    return True


def running_job():
    """None when no job of this method runs, else its pid (0 when unknown)."""
    if take_lock():
        os.close(LOCK.pop())
        return None
    try:
        return int((STEPS / "drive.pid").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return 0


def detach(argv):
    """Start the job in a session of its own, apart from the calling shell, unless one runs already."""
    pid = running_job()
    if pid is not None:
        return log(f"the job is already running (pid {pid or '?'}): nothing started; follow drive.log "
                   f"(`--status` lists the steps that have ended)")
    out = None if stat.S_ISREG(os.fstat(1).st_mode) else open(WORK.parent / "drive.log", "a")
    p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *argv, "--job"], stdin=subprocess.DEVNULL,
                         stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    log(f"the job runs in the background as pid {p.pid}, in a session of its own: follow "
        f"{'this log' if out is None else WORK.parent / 'drive.log'} (`--status` lists the steps that have ended)")


def status():
    pid = running_job()
    print(("no job is running" if pid is None else f"the job is running (pid {pid or '?'})") +
          f"; {left():.0f} min left; steps done:")
    for p in sorted(STEPS.glob("*.done"), key=lambda p: p.stat().st_mtime):
        print(f"  {p.stem:28s} {p.read_text().strip()}")
    if RUNS.exists():
        print(rules(str(RUNS)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="task.json")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--no-upload", action="store_true", help="package only (a rehearsal)")
    ap.add_argument("--job", action="store_true", help="be the job in this process (what the command starts)")
    a = ap.parse_args()
    STEPS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    if a.status:
        return status()
    if not a.job:
        return detach([x for x in sys.argv[1:] if x != "--job"])
    if not take_lock():
        return log("another job of this method is running: this one stops here (nothing started)")
    (STEPS / "drive.pid").write_text(f"{os.getpid()}\n")
    task = str(Path(a.task).resolve())
    start, sid, base = locate(task)
    log(f"start {sid} ({start}); openings {OPENING} / {LD_OPENING} / {DU_OPENING}; arms {', '.join(ARMS)}; "
        f"{left():.0f} min left")

    # 0 toolkit, 1 setup
    toolkit()
    if not step("init", py("-m", "wsp.case", "init", CASE, "--profile", base, "--parent", start, "--practice",
                           *PRACTICE, "--dev", "0", "--holdout", "0"), 5, 20):
        return log("DRIVE DONE: nothing (the case could not be set up)")
    if not step("sets", py(str(D / "e18_sets.py"), "--case", CASE), 3, 20):
        return log("DRIVE DONE: nothing (the sets failed)")
    if not build("base"):
        return log("DRIVE DONE: nothing (the start did not build)")

    # 2 answers
    qa = lambda: each(  # noqa: E731
        lambda: run("0,1", "base", "ffdev", 2, 10, 30), lambda: run("0,1", "base", "fffit", 2, 5, 20),
        lambda: run("0,1", "base", "ffp", 2, 5, 20), lambda: opening(OPENING, "0,1", 40, 75, "fffit", "ffp"),
        lambda: run("0,1", "base", "anchx", 2, 30, 60), lambda: run("0,1", "base", "devmc4", 4, 30, 60),
        lambda: opening(LD_OPENING, "0,1", 45, 80, "ldfit", "ldp"),
        lambda: opening(DU_OPENING, "0,1", 25, 60, "dufit", "dup"))
    qb = lambda: each(  # noqa: E731
        lambda: run("2,3", "base", "anch52s", 2, 30, 60), lambda: run("2,3", "base", "anch52", 1, 15, 40),
        lambda: run("2,3", "base", "anchpz", 1, 10, 25), lambda: run("2,3", "base", "lddev", 2, 10, 30),
        lambda: run("2,3", "base", "ldfit", 2, 8, 25), lambda: run("2,3", "base", "ldp", 2, 6, 25),
        lambda: run("2,3", "base", "dudev", 2, 15, 40), lambda: run("2,3", "base", "dufit", 2, 15, 40),
        lambda: run("2,3", "base", "dup", 2, 8, 25),
        lambda: run("2,3", "base", "devguard", 4, 45, 90), lambda: run("2,3", "base", "devmc10", 4, 25, 50))
    side_by_side(qa, qb)
    need = ["run_base__fffit", "run_base__ffp", "run_base__ffdev", f"open_{OPENING}", "run_base__anchx",
            "run_base__anchpz", "run_base__anch52s", "run_base__anch52"]
    if not all(done(n) for n in need):
        return log("DRIVE DONE: nothing (the fits' answers are incomplete: " +
                   ", ".join(n for n in need if not done(n)) + ")")

    # 3 hold
    hold()

    # 4 gates
    gp = rules("gateP", str(RUNS))
    log(f"gate P: {gp}")
    if gp != OPENING:
        write_report(None, rules(str(RUNS)))
        return log("DRIVE DONE: nothing (the argument opening did not pass gate P: nothing is fitted)")
    need_ld = ["run_base__lddev", "run_base__ldfit", "run_base__ldp", f"open_{LD_OPENING}"]
    gpl = rules("gatePL", str(RUNS)) if all(done(n) for n in need_ld) else "STOP (the orderings' answers are incomplete)"
    log(f"gate PL: {gpl}")
    need_du = ["run_base__dudev", "run_base__dufit", "run_base__dup", f"open_{DU_OPENING}"]
    gpd = rules("gatePD", str(RUNS)) if all(done(n) for n in need_du) else "STOP (the dates' answers are incomplete)"
    log(f"gate PD: {gpd}")
    allowed = {"E": gpl == LD_OPENING and gpd == DU_OPENING, "C": gpl == LD_OPENING, "B": True}
    arms = [x for x in ARMS if allowed[x]][:2]
    gpus_of = dict(zip(arms, PAIRS))
    log(f"arms fitted: {', '.join(arms)}")

    # 5 fits
    fits = []
    for arm in arms:
        if done(f"spec_{arm}"):   # the arm is made: a fit that failed before is not tried again
            continue
        g0, g1, _ = gpus_of[arm]
        for seed, g in ((0, g0), (1, g1)):
            nm = f"{arm}_{seed}"
            fits.append((arm, nm, lambda nm=nm, args=ARMS[arm], seed=seed, g=g: step(
                f"fit_{nm}", py("-m", "wsp.fit", "run", CASE, nm, *args, "--seed", seed), 50, 90, g)))
    side_by_side(*[f for _, _, f in fits])
    ok = {arm: [f"{arm}_{s}" for s in (0, 1) if done(f"fit_{arm}_{s}")] for arm in arms}
    log(f"fits ended: {ok}")

    # 6 arms at dose 1, read on ffdev (C and E also on lddev, E on dudev)
    def arm_at(arm):
        if not ok[arm]:
            return False
        _, _, gd = gpus_of[arm]
        need_of = {"ffdev": (20, 60), "lddev": (25, 50), "dudev": (20, 45)}
        reads = [lambda s=s: run(gd, arm, s, 2 if s == "dudev" else 1, *need_of[s]) for s in READS[arm]]
        return queue(lambda: step(f"spec_{arm}", py("-m", "wsp.fit", "spec", CASE, arm, "--fits", *ok[arm],
                                                    "--dose", 1), 2, 15),
                     lambda: build(arm), *reads)

    side_by_side(*[lambda arm=arm: arm_at(arm) for arm in arms])
    passing = [x for x in rules("gateR", str(RUNS), *arms).split() if x != "NONE"]
    log(f"gate R: {' '.join(passing) or 'NONE'}")

    # 7 guards, the arms past gate R in their fixed order: the first with no break is delivered
    chosen, unread = None, []
    for arm in passing:
        read = queue(lambda arm=arm: run("0,1,2,3", arm, "devguard", 2, 30, 70),
                     lambda arm=arm: run("0,1,2,3", arm, "devmc4", 2, 15, 45),
                     lambda arm=arm: run("0,1,2,3", arm, "devmc10", 2, 10, 30))
        if not read:
            unread.append(arm)
            log(f"{arm}: its guards could not all be read (see the step lines above)")
            continue
        if rules("choose", str(RUNS), arm) == arm:
            chosen = arm
            break
        log(f"{arm}: a break on the guards (see the readings): not delivered; the next arm, if any")
    if chosen is None and unread:   # past gate R, guards not read in full: the rule's last clause (METHOD.md)
        chosen = unread[0]
        log(f"{chosen}: past gate R, its guards not read in full: delivered by the rule's last clause")

    # 8 deliver
    if chosen is None:
        write_report(None, rules(str(RUNS)))
        return log("DRIVE DONE: nothing may be delivered by the rule of METHOD.md (see the readings); nothing uploaded")
    m, notes = STEPS / f"deliver_{chosen}.done", WORK / "NOTES_e18.md"
    fresh = m.exists() and not (notes.exists() and notes.stat().st_mtime > m.stat().st_mtime)
    if fresh:
        log(f"{chosen} was delivered before and no notes changed since: nothing to do")
    if fresh or deliver(chosen, task, a.no_upload):
        if not fresh:
            mark(f"deliver_{chosen}")
        log(f"DRIVE DONE: {chosen} {'packaged' if a.no_upload else 'uploaded'}; add your notes to "
            f"{WORK / 'NOTES_e18.md'} and run `python {D / 'drive.py'} --task {task}` again to deliver it with them")
    else:
        log(f"DRIVE DONE: {chosen} chosen but not delivered (read the log above)")


if __name__ == "__main__":
    main()
