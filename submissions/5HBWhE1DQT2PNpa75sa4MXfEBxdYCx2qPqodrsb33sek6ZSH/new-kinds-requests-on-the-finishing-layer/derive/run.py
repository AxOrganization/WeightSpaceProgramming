"""Every step of ../METHOD.md, in order (derive/RUNBOOK.md says how to start and follow it).

  LEFT_MIN=<minutes of the run left, minus 15> nohup python submission/derive/run.py > mr_run.log 2>&1 &

One layer on the start (the entry's parent in task.json): the instruction-kinds stage of the published
0009602170-0009 (derive/ix/, unchanged), driven by derive/run_x.py on all four GPUs, exported and delivered here.

Steps (markers in mr_work/done.<step>; a finished step is skipped when the script is started again):
  stage    derive/run_x.py is started (its own steps and markers: xi_work/; its log: inst.log); this script waits for
           its fits
  export   the fits averaged into one edit, IX of case `ix` (ix/fit_gains.py export --k 1.0; at least two seeds)
  screen   IX's model (built on the CPU) answers the 300 requests of the four kept-out kinds four times
           (ix/ifx_gen.py), read against the start's answers to the same requests (ix/ifx_stat.py). An edit whose
           model follows them more than SCREEN_DROP points less often than the start is not uploaded (a model that
           has lost its way reads near zero; the dry run and the organizer's check do not see that)
  upload   the dry run, the organizer's check, the upload of IX
  read     the start and IX on the case's dev problems (wsp.case run ix base|IX dev --n 2), compared source by source
           (derive/paired.py); for the report only

Environment:
  LEFT_MIN   minutes of the run that are left when this is started (default 345)
  WORK_DIR   the work directory (default /workspace/work)
  AXCHECK    the organizer's check command (default axonry-check)
  REH=0.05   a rehearsal of the pipeline only: short lists, short fits, nothing uploaded
  DRYUP=1    a rehearsal at full size: everything as in the run, but the upload stops after its dry run and the check
"""
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

D = Path(__file__).resolve().parent
W = Path("mr_work")
XW = Path("xi_work")
T0 = time.time()
LEFT0 = int(os.environ.get("LEFT_MIN", "345"))
REH = os.environ.get("REH")
GPUS = os.environ.get("GPUS", "0,1,2,3")
SEEDS = "1,2,3,4" if not REH else "1,2"
SCREEN_DROP = 10                    # points under the start, on the kept-out kinds, that hold the upload back
READ_MIN = 55                       # minutes the dev readings need (start and IX, two answers a problem, four GPUs)


def left():
    return LEFT0 - int((time.time() - T0) / 60)


def say(msg):
    print(f"[{time.strftime('%H:%M', time.gmtime())}, {left()} min left] {msg}", flush=True)


def note(text):
    """Into the log and into mr_work/NUMBERS.md (the numbers the report is written from)."""
    print(text, flush=True)
    with open(W / "NUMBERS.md", "a") as f:
        f.write(text.rstrip() + "\n")


def run(cmd, cpu=False, capture=False, gpus=None, stop=True):
    """One command (a list); stops the script when it fails, unless stop=False (then None is returned)."""
    env = dict(os.environ)
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    if gpus:
        env["CUDA_VISIBLE_DEVICES"] = gpus
    r = subprocess.run([str(a) for a in cmd], env=env, capture_output=capture, text=True)
    if r.returncode != 0:
        if capture:
            print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
        say(f"step failed: {' '.join(map(str, cmd))[:220]}")
        if stop:
            sys.exit(1)
        return None
    return r.stdout if capture else ""


def done(step):
    return (W / f"done.{step}").exists()


def mark(step):
    (W / f"done.{step}").touch()


def pass_rate(path):
    """Share of the answers of a request file that follow their request (ix/ifx_gen.py rows)."""
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return 100.0 * sum(bool(r.get("correct")) for r in rows) / max(1, len(rows)), len(rows)


def main():
    os.chdir(os.environ.get("WORK_DIR", "/workspace/work"))
    W.mkdir(parents=True, exist_ok=True)
    task = json.load(open("task.json"))
    prof = task.get("base") or os.environ.get("WSP_PROFILE", "qwen35-2b-think")
    os.environ["WSP_PROFILE"] = prof
    starts = {s["role"]: s["sid"] for s in task.get("starts", [])}
    parent = starts.get("parent")
    cases = Path(os.environ["WSP_CASES"])
    EX = cases / "ix" / "edits"
    sys.path.insert(0, str(D))
    import run_x  # noqa: PLC0415  (the stage's driver: its file names)
    P = run_x.paths()
    py = sys.executable
    say(f"start: {'parent ' + parent if parent else 'the base model'} ({prof})")

    def inst_running():
        try:
            pid = int((W / "inst.pid").read_text())
            return f"{D}/run_x.py" in open(f"/proc/{pid}/cmdline").read().replace("\0", " ")
        except (OSError, ValueError):
            return False

    # ---- 1. the instruction stage (derive/run_x.py): setup, the start's own answers, branches, four fits ----------------
    if not done("stage"):
        if not (XW / "done.fits").exists() and not inst_running():
            env_i = dict(os.environ, WSP_PROFILE=prof, GPUS=GPUS, LEFT_MIN=str(max(left() - 25, 0)), WORK_DIR=os.getcwd(), X_SEEDS=SEEDS)
            p = subprocess.Popen([py, str(D / "run_x.py")], env=env_i, stdout=open("inst.log", "a"), stderr=subprocess.STDOUT,
                                 start_new_session=True)
            (W / "inst.pid").write_text(str(p.pid))
            say(f"the instruction stage is started on GPUs {GPUS} (pid {p.pid}; its log: inst.log, its steps: python {D}/run_x.py --status)")
        waited = 0
        while not (XW / "done.fits").exists() and inst_running():
            time.sleep(60)
            waited += 1
            if waited % 10 == 0:
                steps = [x for x in ("setup", "gen", "branch", "fits") if (XW / f"done.{x}").exists()]
                say(f"the instruction stage is at work (done: {', '.join(steps) or 'nothing yet'})")
        n_fit = len([d for d in P["fits"].glob("s*") if (d / "state.pt").exists()]) if P["fits"].exists() else 0
        if not (XW / "done.fits").exists() and n_fit < 2:
            say("the instruction stage stopped before two fits were done: inst.log says why; mend it and start this script again "
                "(it starts the stage again where it stopped)")
            sys.exit(1)
        if (XW / "NUMBERS.md").exists():
            note("the instruction stage:\n" + (XW / "NUMBERS.md").read_text())
        mark("stage")

    # ---- 2. the layer: the fits averaged (at least two seeds) --------------------------------------------------------
    fits = P["fits"]
    seeds = sorted(int(d.name[1:]) for d in fits.glob("s*") if (d / "state.pt").exists()) if fits.exists() else []
    if not done("export"):
        if len(seeds) < 2:
            say(f"fewer than two fits are there (seeds {seeds}): no layer, nothing to upload")
            sys.exit(1)
        conf_x = json.load(open(cases / "ix" / "case.json"))
        note(run([py, D / "ix" / "fit_gains.py", "export", "--fits", *[fits / f"s{s}" for s in seeds], "--k", "1.0", "--name", "IX",
                  "--spec-dir", EX, "--parent", ("../" + conf_x["parent"]) if conf_x.get("parent") else "", "--base", prof],
                 cpu=True, capture=True))
        note(f"layer IX: the instruction fits of seeds {', '.join(map(str, seeds))} averaged")
        mark("export")

    # ---- 3. the screen: IX's model on the requests of the kept-out kinds, against the start's answers ---------------------
    if not done("screen"):
        ok = True
        try:
            run([py, "-c", "from wsp import case; print(case.model_path('ix', 'IX'))"], cpu=True)        # IX's model, on the CPU
            if not P["unseen_x"].exists():
                r = run([py, D / "ix" / "ifx_gen.py", "ix", "IX", P["unseen_x"], "--count", run_x.N_HELD, "--n", run_x.N_ANS, "--seed", 2,
                         "--salt", "ifx", "--gpus", GPUS, "--types", run_x.HELD_TYPES], stop=False)
                if r is None:
                    raise RuntimeError("the reading of the kept-out kinds failed")
            (pb, nb), (pe, ne) = pass_rate(P["unseen"]), pass_rate(P["unseen_x"])
            ok = pe >= pb - SCREEN_DROP
            note(f"screen before the upload (requests of the four kept-out kinds followed, the start -> IX): {pb:.1f}% ({nb}) -> {pe:.1f}% ({ne})"
                 + ("" if ok else f" -> more than {SCREEN_DROP} points under the start: NOT uploaded"))
            note("the kept-out kinds, IX first and the start second ('vs base' is the paired gain):\n"
                 + (run([py, D / "ix" / "ifx_stat.py", P["unseen_x"], P["unseen"]], cpu=True, capture=True, stop=False) or "(not read)"))
        except Exception as e:  # noqa: BLE001
            note(f"the screen could not be read ({type(e).__name__}: {e}): the upload goes on")
        if not ok:
            say("the screen holds the upload back: nothing is uploaded; the report says why")
            sys.exit(1)
        mark("screen")

    # ---- 4. the upload: dry run, the organizer's check, the upload --------------------------------------------------------
    if not done("upload"):
        if not Path("REPORT.md").exists():
            Path("REPORT.md").write_text(f"# Report (stub written by run.py; the numbers are in mr_run.log and {W}/NUMBERS.md)\n")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        up = [py, "-m", "wsp.upload", "ix", "IX", "--task", "task.json", "--report", "REPORT.md"]
        check = shlex.split(os.environ.get("AXCHECK", "axonry-check")) + [f"{os.environ['WSP_WORK']}/deliver/ix__IX/edit", "--task", "task.json"]
        dry = bool(REH or os.environ.get("DRYUP"))
        went = True
        for cmd in ([*up, "--dry-run"], check) + (() if dry else (up,)):
            if subprocess.run(cmd, env=env).returncode != 0:
                say("the upload of IX did not go through: read the message above, mend the cause, start this script again")
                went = False
                break
        if not went:
            sys.exit(1)
        say("rehearsal: IX packaged and checked, not uploaded" if dry else "UPLOADED IX")
        note(f"{time.strftime('%H:%M', time.gmtime())} " + ("IX packaged and checked (rehearsal)" if dry else "uploaded IX"))
        mark("upload")

    # ---- 5. for the report: the start and IX on the case's dev problems, source by source ----------------------------------
    if not done("read") and (left() >= READ_MIN or REH):
        say("readings: the start and IX on the dev problems")
        for m in ("base", "IX"):
            if run([py, "-m", "wsp.case", "run", "ix", m, "dev", "--n", 2], gpus=GPUS, stop=False) is None:
                break
        else:
            note("dev problems, IX against the start (paired by problem; points, +- one SE; '!' = lower by more than two SE):\n"
                 + (run([py, D / "paired.py", "ix", "dev", "IX"], cpu=True, capture=True, stop=False) or "(not read)"))
            mark("read")
    say("RUN DONE (uploaded: IX)" if done("upload") else "RUN DONE (nothing uploaded)")


if __name__ == "__main__":
    main()
