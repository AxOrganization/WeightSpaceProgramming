#!/usr/bin/env python3
"""run.py (ours): the whole method as one resumable job on four GPUs, with the clock of METHOD.md ("Time plan").

  cd /workspace/work && nohup python submission/derive/run.py > c2b_run.log 2>&1 &
  grep PHASE c2b_run.log          # where it is; every command's output is in c2b/logs/
  python submission/derive/run.py --status

A step that has ended leaves c2b/done.<step> and is not run again, so after a stop the same command goes on. A step
starts only if its estimated time ends `stop_margin` minutes before the deadline (task.json) and no step starts after
`last_start` minutes; a step that cannot start is skipped and the delivery rule uses what exists.

  setup   (CPU)    the toolkit copied once to WORK/WSP when its checkout is read-only (the sandbox's is: the case
                   runs read items only from the toolkit's practice directory, where pool.py adds this entry's sets);
                   wsp.case init c2b on the task's start with role "parent" (entry.json's parent; also if the champion
                   has changed), pool.py (fresh puzzles, the shipped problems, the case's sets), the start built once,
                   one engine warmed on GPU 0 before the others start (every engine shares its compile cache; four
                   engines compiling into an empty cache at once can race)
  reads   (4 GPUs) the start on the negatives (1 sample) and on the pool (4 samples), the profile's own sampling
                   (pool.py also writes the case's set scr; this run never answers it)
  diag    (CPU)    diag.py: the diagnosis of the letter in the box, the top-up plan
  topup   (4 GPUs) only if diag planned one: pool.py --topup, then the start on it (4 samples)
  c1      (GPUs 2+3) c1_probe.py on the start (4 layers; two shards, GPU 2 and GPU 3) -> c1_build.py select (CPU)
                   -> c1_build.py check (GPU 2)
  upload  (CPU)    deliver.py upload: spec C1 (the unit alone, on the start) if its checks passed, else nothing
"""
import argparse
import datetime as dt
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2b_common as K  # noqa: E402

WORK, OUT = K.WORK, K.OUT
LOGS = OUT / "logs"
T0 = time.time()
# minutes [estimates]: reads = negatives + pool on 4 GPUs; topup = the top-up puzzles drawn and answered on 4 GPUs;
# c1 = two probe shards (GPUs 2, 3), select, check
EST = {"reads": 90, "diag": 10, "topup": 30, "c1": 45, "upload": 10}
COPIED = ".c2b_copy_of"  # marker in the toolkit copy: the checkout it was copied from
STEPS = ("setup", "reads", "diag", "topup", "c1", "upload")


def task():
    return json.load(open(WORK / "task.json"))


def deadline():
    d = (task().get("run") or {}).get("deadline")
    if isinstance(d, (int, float)):
        return float(d)
    if isinstance(d, str):
        try:
            return dt.datetime.fromisoformat(d.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    return T0 + 6 * 3600


def started():
    s = (task().get("run") or {}).get("start")
    return float(s) if isinstance(s, (int, float)) else T0


def left_min():
    return (deadline() - time.time()) / 60


def elapsed_min():
    return (time.time() - started()) / 60


def phase(s):
    print(f"PHASE {s} {time.strftime('%H:%M:%SZ', time.gmtime())} (elapsed {elapsed_min():.0f} min, "
          f"{left_min():.0f} min left)", flush=True)


def done(s):
    return (OUT / f"done.{s}").exists()


def mark(s):
    (OUT / f"done.{s}").touch()


def may_start(step, clock):
    ok = elapsed_min() <= clock["last_start"] and left_min() - EST[step] >= clock["stop_margin"]
    if not ok:
        print(f"skip {step}: {left_min():.0f} min left, needs {EST[step]} + {clock['stop_margin']}; elapsed "
              f"{elapsed_min():.0f} (no start after {clock['last_start']})", flush=True)
    return ok


def env(gpus=None):
    e = dict(os.environ, WSP_PROFILE=K.PROFILE, PYTHONUNBUFFERED="1")
    e.setdefault("HF_HUB_OFFLINE", "1")   # the base and the starts are in the sandbox: never fetch a model
    e.setdefault("TRANSFORMERS_OFFLINE", "1")
    if gpus is not None:
        e["CUDA_VISIBLE_DEVICES"] = gpus
        # one vLLM compile cache for every engine: the engine warmed on GPU 0 in setup fills it, so the engines that
        # start side by side later load it instead of compiling into an empty cache at once (that can race)
        e["VLLM_CACHE_ROOT"] = str(Path.home() / ".cache" / "vllm_c2b")
        tag = gpus.replace(",", "_") or "cpu"
        e["TRITON_CACHE_DIR"] = str(Path.home() / ".triton" / f"cache-g{tag}")   # the toolkit sets one per GPU worker
    return e


def private_toolkit():
    """The sandbox's toolkit checkout is read-only, and the toolkit's case runs read items only from its practice
    directory (wsp.data.PRACTICE_DIR, next to the package), where pool.py adds this entry's puzzle sets. So when that
    directory is not writable, the toolkit is copied once to WORK/WSP (no file of it changed) and every step runs on
    the copy: PYTHONPATH points there, and env() passes it to every command. Returns the toolkit directory in use."""
    spec = importlib.util.find_spec("wsp")  # the toolkit's wsp has no __init__.py: a namespace package, by portions
    portions = [Path(x) for x in (spec.submodule_search_locations or []) if (Path(x) / "data.py").exists()] if spec else []
    if not portions:
        sys.exit("the toolkit (package wsp with wsp/data.py) is not importable: put it on PYTHONPATH; stop and report")
    tk = portions[0].resolve().parent
    cp = WORK / "WSP"
    if not ((tk / "data" / "practice").is_dir() and (tk / "rules.json").exists()):
        print(f"note: {tk} has no data/practice or rules.json: the toolkit is used as it is", flush=True)
        return tk
    if tk == cp.resolve() or os.access(tk / "data" / "practice", os.W_OK):
        return tk
    if not (cp / COPIED).exists():
        tmp = WORK / ".WSP.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(tk, tmp, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", ".git", ".work"))
        for sub in (tmp / "data", tmp / "data" / "practice"):  # the practice directory must be a real one in the copy
            if sub.is_symlink():
                target = sub.resolve()
                sub.unlink()
                shutil.copytree(target, sub, symlinks=True)
        for sub in (tmp, tmp / "data", tmp / "data" / "practice"):   # the copy is ours: writable by its owner
            sub.chmod(sub.stat().st_mode | 0o700)
        (tmp / COPIED).write_text(f"{tk}\n")
        shutil.rmtree(cp, ignore_errors=True)
        tmp.rename(cp)
    if not os.access(cp / "data" / "practice", os.W_OK):
        sys.exit(f"{cp / 'data' / 'practice'} is not writable either: stop and report")
    rest = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and Path(p).resolve() != tk]
    os.environ["PYTHONPATH"] = os.pathsep.join([str(cp)] + rest)
    print(f"toolkit: {tk} is read-only; every step runs on the copy {cp} (PYTHONPATH)", flush=True)
    return cp


def run(cmd, log, gpus=None, check=True):
    print(f"$ [{gpus if gpus is not None else 'cpu'}] {cmd}  > {log}", flush=True)
    with open(LOGS / log, "a") as f:
        rc = subprocess.run(cmd, shell=True, cwd=WORK, env=env("" if gpus is None else gpus), stdout=f,
                            stderr=subprocess.STDOUT).returncode
    if check and rc:
        print(f"FAILED rc={rc}: {cmd} (c2b/logs/{log})", flush=True)
    return rc


def start(cmd, log, gpus):
    print(f"& [{gpus}] {cmd}  > {log}", flush=True)
    return subprocess.Popen(cmd, shell=True, cwd=WORK, env=env(gpus), stdout=open(LOGS / log, "a"),
                            stderr=subprocess.STDOUT)


def note(text):
    with open(WORK / "REPORT.md", "a") as f:
        f.write(text.rstrip() + "\n")


def c1_command(py, d):
    """Part 2 on GPUs 2+3: the start's reads in two shards side by side (GPU 2, GPU 3), merged; select on the CPU;
    the held-out continuation test on GPU 2. A shard that fails stops the chain (both shards are waited for first)."""
    return (f"CUDA_VISIBLE_DEVICES=2 {py} {d}/c1_probe.py --tag start --shard 0/2 & p0=$!; "
            f"CUDA_VISIBLE_DEVICES=3 {py} {d}/c1_probe.py --tag start --shard 1/2 & p1=$!; "
            f"wait $p0; r0=$?; wait $p1; r1=$?; [ $r0 -eq 0 ] && [ $r1 -eq 0 ] && "
            f"{py} {d}/c1_probe.py --merge --tag start && "
            f"CUDA_VISIBLE_DEVICES= {py} {d}/c1_build.py select --tag start && "
            f"CUDA_VISIBLE_DEVICES=2 {py} {d}/c1_build.py check --tag start")


def status():
    for s in STEPS:
        print(f"{s:9s} {'done' if done(s) else '-'}")
    for f in ("pool.json", "diag.json", "topup.json", "c1_select.json", "c1_checks.json", "deliver.json"):
        p = OUT / f
        if p.exists():
            print(f"--- {f}: {p.read_text()[:600]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    if a.status:
        return status()
    private_toolkit()  # before any step: every command below runs with this PYTHONPATH
    gates = K.load_gates()
    clock = gates["clock_minutes"]
    py, d = sys.executable, HERE
    case = K.CASE
    if not (WORK / "REPORT.md").exists():
        (WORK / "REPORT.md").write_text("# Report\n\n(lines written by derive/run.py; replace them with the measured "
                                        "numbers, the controls and what did not work)\n\n")
    phase("start")
    starts = [s["sid"] for s in task().get("starts", []) if s.get("role") == "parent"]
    if not starts:
        sys.exit("the task has no start with role parent: this entry builds on its parent only; stop and report")
    sid = starts[0]
    if sid != K.PARENT:
        print(f"note: the parent start is {sid}; entry.json names {K.PARENT}", flush=True)

    if not done("setup"):
        phase("setup")
        cz = Path(os.environ["WSP_CASES"]) / case
        if not (cz / "case.json").exists():
            if run(f"{py} -m wsp.case init {case} --profile {K.PROFILE} --parent {sid}/edit/edit.json "
                   f"--practice gsm8k_train math_train --dev 0 --holdout 0", "setup.log"):
                sys.exit(1)
        if run(f"{py} {d}/pool.py --case {case}", "setup.log"):  # writes the case's sets, warm.json among them
            sys.exit(1)
        if run(f"{py} -c \"from wsp import case; print(case.model_path('{case}', 'base'))\"", "setup.log"):
            sys.exit(1)
        if run(f"{py} -m wsp.case run {case} base warm --n 1", "setup.log", gpus="0"):
            sys.exit(1)
        mark("setup")

    if not done("reads"):
        if not may_start("reads", clock):
            sys.exit("no time for the start's reads: nothing can be derived; report")
        phase("reads")
        for s, n in (("neg", 1), ("pool", gates["pool"]["samples"])):
            if run(f"{py} -m wsp.case run {case} base {s} --n {n}", f"reads_{s}.log", gpus="0,1,2,3"):
                sys.exit(1)
        mark("reads")

    if not done("diag"):
        phase("diag")
        if run(f"{py} {d}/diag.py --case {case}", "diag.log"):
            sys.exit(1)
        mark("diag")
    dgall = json.load(open(OUT / "diag.json"))
    dg = dgall["total"]
    note(f"- Diagnosis (c2b/diag.json): lettered answers {dg['lettered_answers']}, content in the box "
         f"{dg['content_mode']} ({100 * dg['content_share']:.2f} %), the gold option's text {dg['content_gold']}; "
         f"top-up: {json.dumps(dgall.get('c1_topup'))}.")

    plan = dgall.get("c1_topup") or {}
    if not done("topup"):
        if plan.get("needed") and may_start("topup", clock):
            phase("topup")
            if run(f"{py} {d}/pool.py --topup --case {case} && "
                   f"{py} -m wsp.case run {case} base top --n {gates['c1']['topup']['samples']}", "topup.log",
                   gpus="0,1,2,3"):
                note("- Top-up failed (c2b/logs/topup.log): the unit reads the pool only.")
        else:
            note(f"- Top-up: none ({plan.get('why', 'no plan') if not plan.get('needed') else 'no time'}).")
        mark("topup")

    if not done("c1"):
        if not may_start("c1", clock):
            note("- No time for the unit's reads and checks: nothing is uploaded.")
            mark("c1")
            phase("done (no time for the unit)")
            return
        phase("c1 (reads at the box openings, select, check)")
        run(c1_command(py, d), "c1.log", gpus="2,3")
        mark("c1")

    if not done("upload"):
        phase("upload")
        if left_min() < 5:
            note("- Too little time left for the upload: nothing is uploaded.")
        else:
            run(f"{py} {d}/deliver.py upload", "deliver.log", check=False)
        mark("upload")
    phase("done")


if __name__ == "__main__":
    main()
