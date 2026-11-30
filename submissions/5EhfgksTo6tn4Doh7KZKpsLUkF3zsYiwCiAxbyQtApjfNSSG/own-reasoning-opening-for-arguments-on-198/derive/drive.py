"""drive.py: the whole method as one resumable job (see METHOD.md).

  nohup python submission/derive/drive.py --task task.json > drive.log 2>&1 &
  python submission/derive/drive.py --status

The start is the parent named in entry.json, as the task places it in <sid>/edit/.
  1 setup    the case e15 on the start (the toolkit's practice families), our sets (e15_sets.py), the start built
  2 answers  two queues side by side (GPUs 0-1 | 2-3), every run the profile's own sampling and token limit:
             start: ffdev x2, fffit x2, ffp x2, the opening on fffit + ffp x2 (e15_open.py), anchx x2, devmc4 x4 |
             start: anch52s x2, anch52 x1, anchpz x1, devguard x4, devmc10 x4
  3 gate P   the opening must lift the start on fffit (e15_rules.py); otherwise nothing is fitted
  4 fits     one GPU each, two seeds an arm (ARMS), on the opening's right answers with the anchors held
  5 arms     each arm the mean of its two fits at dose 1, built, read on ffdev; gate R
  6 guards   the arms past gate R in their fixed order (B, then U): devguard x2, devmc4 x2, devmc10 x2 (four GPUs);
             the first with no break on them is the one delivered, and the next arm is read only if it has a break
  7 deliver  that arm (e15_rules.py): package, admission check, upload; or nothing
A step that has ended is marked and not run again: after a stop, start the same command again. Lines `drive: ...` say
where it is; the last, `DRIVE DONE: ...`, names what was delivered."""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

D = Path(__file__).resolve().parent
SUB = D.parent
CASE = "e15"
OPENING = "o2"        # the opening our lab chose by gate P (METHOD.md); gate P is read again in the run
RESERVE = 40          # minutes kept for the report and the upload
WORK = Path(os.environ.get("WSP_WORK", "/workspace/work/wsp"))
RUNS = WORK / "runs" / CASE
STEPS = WORK / "drive_e15"
LOGS = STEPS / "logs"
PRACTICE = ["gsm8k_train", "math_train", "mmlupro", "mmlucf", "bbhsynth", "ifsynth", "tuluif"]
SFT = ["--runs", f"base__fffit.{OPENING}", f"base__ffp.{OPENING}", "base__anchx", "base__anchpz", "base__anch52s",
       "base__anch52", "--objective", "sft", "--kl", "3",
       "--anchor", "math", "mmlu", "bbhsynth", "ifsynth", "tuluif", "--anchor-n", "2000", "--max-len", "20000"]
ARMS = {   # exactly as in our lab; the order is the delivery order (METHOD.md, "The layer")
    "B": SFT + ["--window", "128", "--params", "gains", "--layers", "4-21"],
    "U": SFT + ["--window", "512", "--params", "units", "--units", "128", "--layers", "4-19"],
}
GPUS_OF = {"B": ("0", "1", "0,1"), "U": ("2", "3", "2,3")}   # fit seed 0, fit seed 1, dev read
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
    stopped after `cap` minutes or when only RESERVE minutes are left."""
    if done(name):
        return True
    if left() < need + RESERVE:
        log(f"{name} not started: {left():.0f} min left (it needs about {need} + {RESERVE})")
        return False
    env = dict(os.environ)
    if gpus is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpus
    t0 = time.time()
    log(f"{name} starts ({left():.0f} min left){' on GPUs ' + gpus if gpus else ''}")
    with open(LOGS / f"{name}.log", "w") as fo:
        try:
            rc = subprocess.run([str(c) for c in cmd], env=env, stdout=fo, stderr=subprocess.STDOUT,
                                timeout=60 * max(1.0, min(cap, left() - RESERVE))).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    log(f"{name} ended, exit {rc}, {(time.time() - t0) / 60:.0f} min: {summary(LOGS / f'{name}.log')}")
    if rc == 0:
        mark(name)
    return rc == 0


def py(*args):
    return [sys.executable, *args]


def run(gpus, model, s, n, need, cap):
    return step(f"run_{model}__{s}", py("-m", "wsp.case", "run", CASE, model, s, "--n", n), need, cap, gpus)


def opening(gpus, need, cap):
    return step(f"open_{OPENING}", py(str(D / "e15_open.py"), CASE, "base", OPENING, 2, "fffit", "ffp"), need, cap, gpus)


def build(name):
    return step(f"build_{name}", py("-c", f"from wsp import case as K; print(K.model_path('{CASE}', '{name}'))"),
                10, 40)


def queue(*steps):
    """Steps in order; the first that fails ends the queue -> True when all passed."""
    for s in steps:
        if not s():
            return False
    return True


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
    r = subprocess.run(py(str(D / "e15_rules.py"), *args), capture_output=True, text=True)
    return r.stdout.strip()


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
    p = WORK / "REPORT_e15.md"
    head = (f"# Report\n\nDelivered: {arm or 'nothing'} (the arm the delivery rule of METHOD.md chooses; e15_rules.py).\n"
            f"Every reading below is on practice problems or on our generated arguments, paired by problem.\n\n")
    notes = WORK / "NOTES_e15.md"
    body = notes.read_text() + "\n\n" if notes.exists() else ""
    p.write_text(head + body + "## Readings (e15_rules.py)\n```\n" + readings + "\n```\n")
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


def status():
    print(f"{left():.0f} min left; steps done:")
    for p in sorted(STEPS.glob("*.done"), key=lambda p: p.stat().st_mtime):
        print(f"  {p.stem:28s} {p.read_text().strip()}")
    if RUNS.exists():
        print(rules(str(RUNS)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="task.json")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--no-upload", action="store_true", help="package only (a rehearsal)")
    a = ap.parse_args()
    STEPS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    if a.status:
        return status()
    task = str(Path(a.task).resolve())
    start, sid, base = locate(task)
    log(f"start {sid} ({start}); opening {OPENING}; arms {', '.join(ARMS)}; {left():.0f} min left")

    # 1 setup
    if not step("init", py("-m", "wsp.case", "init", CASE, "--profile", base, "--parent", start, "--practice",
                           *PRACTICE, "--dev", "0", "--holdout", "0"), 5, 20):
        return log("DRIVE DONE: nothing (the case could not be set up)")
    if not step("sets", py(str(D / "e15_sets.py"), "--case", CASE), 2, 20):
        return log("DRIVE DONE: nothing (the sets failed)")
    if not build("base"):
        return log("DRIVE DONE: nothing (the start did not build)")

    # 2 answers
    qa = lambda: queue(  # noqa: E731
        lambda: run("0,1", "base", "ffdev", 2, 10, 30), lambda: run("0,1", "base", "fffit", 2, 5, 20),
        lambda: run("0,1", "base", "ffp", 2, 5, 20), lambda: opening("0,1", 40, 75),
        lambda: run("0,1", "base", "anchx", 2, 30, 60), lambda: run("0,1", "base", "devmc4", 4, 30, 60))
    qb = lambda: queue(  # noqa: E731
        lambda: run("2,3", "base", "anch52s", 2, 30, 60), lambda: run("2,3", "base", "anch52", 1, 15, 40),
        lambda: run("2,3", "base", "anchpz", 1, 10, 25), lambda: run("2,3", "base", "devguard", 4, 45, 90),
        lambda: run("2,3", "base", "devmc10", 4, 25, 50))
    side_by_side(qa, qb)
    need = ["run_base__fffit", "run_base__ffp", "run_base__ffdev", f"open_{OPENING}", "run_base__anchx",
            "run_base__anchpz", "run_base__anch52s", "run_base__anch52"]
    if not all(done(n) for n in need):
        return log("DRIVE DONE: nothing (the fits' answers are incomplete: " +
                   ", ".join(n for n in need if not done(n)) + ")")

    # 3 gate P
    gp = rules("gateP", str(RUNS))
    log(f"gate P: {gp}")
    if gp != OPENING:
        write_report(None, rules(str(RUNS)))
        return log("DRIVE DONE: nothing (the opening did not pass gate P: nothing is fitted)")

    # 4 fits
    fits = []
    for arm, args in ARMS.items():
        if done(f"spec_{arm}"):   # the arm is made: a fit that failed before is not tried again
            continue
        g0, g1, _ = GPUS_OF[arm]
        for seed, g in ((0, g0), (1, g1)):
            nm = f"{arm}_{seed}"
            fits.append((arm, nm, lambda nm=nm, args=args, seed=seed, g=g: step(
                f"fit_{nm}", py("-m", "wsp.fit", "run", CASE, nm, *args, "--seed", seed), 50, 90, g)))
    side_by_side(*[f for _, _, f in fits])
    ok = {arm: [f"{arm}_{s}" for s in (0, 1) if done(f"fit_{arm}_{s}")] for arm in ARMS}
    log(f"fits ended: {ok}")

    # 5 arms at dose 1, read on ffdev
    def arm_at(arm):
        if not ok[arm]:
            return False
        _, _, gd = GPUS_OF[arm]
        return queue(lambda: step(f"spec_{arm}", py("-m", "wsp.fit", "spec", CASE, arm, "--fits", *ok[arm],
                                                    "--dose", 1), 2, 15),
                     lambda: build(arm), lambda: run(gd, arm, "ffdev", 1, 20, 60))

    side_by_side(*[lambda arm=arm: arm_at(arm) for arm in ARMS])
    passing = [x for x in rules("gateR", str(RUNS), *ARMS).split() if x != "NONE"]
    log(f"gate R: {' '.join(passing) or 'NONE'}")

    # 6 guards, the arms past gate R in their fixed order: the first with no break is delivered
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

    # 7 deliver
    if chosen is None:
        write_report(None, rules(str(RUNS)))
        return log("DRIVE DONE: nothing may be delivered by the rule of METHOD.md (see the readings); nothing uploaded")
    m, notes = STEPS / f"deliver_{chosen}.done", WORK / "NOTES_e15.md"
    fresh = m.exists() and not (notes.exists() and notes.stat().st_mtime > m.stat().st_mtime)
    if fresh:
        log(f"{chosen} was delivered before and no notes changed since: nothing to do")
    if fresh or deliver(chosen, task, a.no_upload):
        if not fresh:
            mark(f"deliver_{chosen}")
        log(f"DRIVE DONE: {chosen} {'packaged' if a.no_upload else 'uploaded'}; add your notes to "
            f"{WORK / 'NOTES_e15.md'} and run `python {D / 'drive.py'} --task {task}` again to deliver it with them")
    else:
        log(f"DRIVE DONE: {chosen} chosen but not delivered (read the log above)")


if __name__ == "__main__":
    main()
