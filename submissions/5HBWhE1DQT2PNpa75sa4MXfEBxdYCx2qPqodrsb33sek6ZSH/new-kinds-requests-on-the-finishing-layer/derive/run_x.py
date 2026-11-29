"""run_x.py: the instruction-kinds stage of the published 0009602170-0009 (its track A; every file of derive/ix/ is that
entry's, unchanged), run as one job that can be started again, on the GPUs named in GPUS (derive/run.py starts it
and exports its layer). This driver is ours; the commands are that entry's own, in its order.

  GPUS=0,1,2,3 LEFT_MIN=<minutes of the run left, minus 25> nohup python derive/run_x.py >> inst.log 2>&1 &
  python derive/run_x.py --status

Steps (markers in xi_work/done.<step>; a finished step is skipped when the script is started again):
  setup   the checkers' dependencies; case `ix` on the start (the eight practice sources, dev 384, holdout 256), its split
          `keep` (512 problems, 64 a source); the start's model (built on the CPU)
  gen     the start answers 660 requests of the 13 fit kinds and 300 requests of the 4 kept-out kinds, 4 answers each
          (ix/ifx_gen.py), and its keep problems twice at 16,384 tokens (wsp.case run); the hold rows: its own right
          answers, 64 a source (ix/hold_rows.py)
  branch  every finished thinking answered again 6 times (ix/ifx_branch.py)
  fits    preference fits of unit and head gains of layers 4-21 with the keep term (ix/pref_gains2x.py), four seeds as
          in that entry, one a GPU (a fit took 28 minutes on an RTX 4090 in the published run of 0009605689-0025)
It ends with "INSTRUCTION STAGE DONE". The layer itself (the fits averaged: ix/fit_gains.py export) is made by
derive/run.py from the seeds that are done.

Environment: GPUS (default 0,1,2,3), LEFT_MIN (default 300), WORK_DIR (default /workspace/work), WSP_PROFILE, X_SEEDS
(default 1,2,3,4), REH=<share> (a rehearsal of the pipeline: short lists, short fits).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

D = Path(__file__).resolve().parent
X = D / "ix"
C = "ix"
W = Path("xi_work")
T0 = time.time()
LEFT0 = int(os.environ.get("LEFT_MIN", "300"))
GPUS = [g.strip() for g in os.environ.get("GPUS", "0,1,2,3").split(",") if g.strip()]
REH = os.environ.get("REH")
SEEDS = tuple(int(x) for x in os.environ.get("X_SEEDS", "1,2,3,4").split(","))
SOURCES = "gsm8k_train math_train mmlupro mmlucf musr ifsynth tuluif bbhsynth"
# the split of the further kinds of 0009602170-0009: 13 fitted, 4 kept out of every fit (one of each family)
FIT_TYPES = ("first_word_sent,first_word_answer,last_word_answer,start_end,word_once,letter_counting,letter_counting2,"
             "counting_composition,paragraphs,paragraphs2,exclude_word_harder,punctuation_dot,square_brackets")
HELD_TYPES = "last_word_sent,word_count_different_numbers,bigram_wrapping,punctuation_exclamation"
N_REQ, N_ANS, N_KEEP, N_DEV, N_HOLD, J, TOK = ((660, 4, 512, 384, 256, 6, 16384) if not REH else (40, 2, 64, 16, 16, 3, 4096))
N_HELD = 300 if not REH else 12     # requests of the kept-out kinds (answered by the start here, by the layer's model in run.py)
# minutes a step and what must follow it need on four RTX 4090 (answers 45, branches 20, the fits 30, then 45 for the
# export, the screen and the upload, which are derive/run.py's); with less left the stage stops where it is
NEED = {"gen": 140, "branch": 95, "fits": 75}
MIN_BOTH = 80        # branch points with both outcomes needed for a fit (0009602170-0009 stops under 150; its fits had 250 to 300 pairs)


def left():
    return LEFT0 - int((time.time() - T0) / 60)


def say(msg):
    print(f"[{time.strftime('%H:%M', time.gmtime())}, {left()} min left] {msg}", flush=True)
    with open(W / "NUMBERS.md", "a") as f:
        f.write(msg.rstrip() + "\n")


def sh(cmd, env=None, capture=False, cpu=False, log=None):
    """One command; stops the script when it fails. log: its output goes to xi_work/logs/<log>.log."""
    e = dict(os.environ, **(env or {}))
    if cpu:
        e["CUDA_VISIBLE_DEVICES"] = ""
    if log:
        cmd = f"( {cmd} ) > {W.resolve()}/logs/{log}.log 2>&1"
    r = subprocess.run(cmd, shell=True, env=e, capture_output=capture, text=True)
    if r.returncode != 0:
        if capture:
            print(r.stdout[-2000:], r.stderr[-2000:], flush=True)
        say(f"step failed: {cmd[:260]}" + (f" (its log: xi_work/logs/{log}.log)" if log else ""))
        sys.exit(1)
    return r.stdout if capture else ""


def done(s):
    return (W / f"done.{s}").exists()


def mark(s):
    (W / f"done.{s}").touch()


def paths():
    """The stage's files (the names 0009602170-0009 gives them)."""
    work = Path(os.environ["WSP_WORK"])
    return {"req": work / C / "ifxA.jsonl", "br": work / C / "ifxbr.jsonl", "hold": work / C / "hold.jsonl",
            "unseen": work / C / "unseen_base.jsonl", "unseen_x": work / C / "unseen_IX.jsonl",
            "fits": work / C / "fit", "keep_run": work / "runs" / C / f"base@max_tokens={TOK}__keep.jsonl",
            "model": work / "models" / f"{C}__base"}


def fit_cmd(seed):
    """The published fit of one seed (its GPU comes from CUDA_VISIBLE_DEVICES); derive/run.py queues further seeds with it."""
    p = paths()
    short = " --epochs 1 --limit 24" if REH else " --epochs 2"
    return (f"{sys.executable} {X}/pref_gains2x.py --model {p['model']} --branches {p['br']} --layers 4-21 --heads --beta 0.1 "
            f"--nll-w 0.2 --max-pairs 2 --bad-cut{short} --keep {p['hold']} --keep-w 10 --out {p['fits']}/s{seed} --seed {seed}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    os.chdir(os.environ.get("WORK_DIR", "/workspace/work"))
    (W / "logs").mkdir(parents=True, exist_ok=True)
    if a.status:
        for s in ("setup", "gen", "branch", "fits"):
            print(f"{s:8s} {'done' if done(s) else 'waiting'}")
        return
    task = json.load(open("task.json"))
    prof = task.get("base") or os.environ.get("WSP_PROFILE", "qwen35-2b-think")
    starts = {s["role"]: s["sid"] for s in task.get("starts", [])}
    parent = starts.get("parent")
    py = sys.executable
    p = paths()
    g = ",".join(GPUS)
    say(f"instruction stage: start {'parent ' + parent if parent else 'the base model'} ({prof}), GPUs {g}")

    for d in (p["req"].parent, p["fits"]):      # the stage's own directory in the toolkit's work area (its scripts expect it)
        d.mkdir(parents=True, exist_ok=True)
    if not done("setup"):
        # the checkers' dependencies: a checker that raises would count every request as not followed
        sh(f"{py} -c \"import nltk, langdetect, immutabledict; print(nltk.word_tokenize('One two. Three.'))\"", cpu=True, capture=True)
        out = sh(f"{py} -c \"import sys; sys.path.insert(0, '{X}'); import ifx; c = ifx._cls('punctuation_dot')('punctuation_dot'); "
                 f"c.build_description(); print(c.check_following('No full stop here'), c.check_following('One. Two.'))\"",
                 cpu=True, capture=True).strip().splitlines()[-1]
        if out != "True False":
            say(f"the checkers do not answer as they should ({out!r} instead of 'True False'): the instruction stage is not run")
            sys.exit(1)
        if not (Path(os.environ["WSP_CASES"]) / C / "case.json").exists():
            sh(f"{py} -m wsp.case init {C} --profile {prof} --practice {SOURCES} --dev {N_DEV} --holdout {N_HOLD}"
               + (f" --parent {parent}/edit/edit.json" if parent else ""), cpu=True, log="init")
        if not (Path(os.environ["WSP_CASES"]) / C / "sets" / "keep.json").exists():
            sh(f"{py} -m wsp.case split {C} keep --n {N_KEEP}", cpu=True, log="split")
        sh(f"{py} -c \"from wsp import case; print(case.model_path('{C}', 'base'))\"", cpu=True, log="model")
        mark("setup")

    if not done("gen"):
        if left() < NEED["gen"] and not REH:
            say(f"{left()} min left, fewer than {NEED['gen']}: the instruction stage is not run"); return
        say(f"the start's own answers: {N_REQ} requests of the fit kinds x{N_ANS}, the keep problems x2")
        if not p["req"].exists():
            sh(f"{py} {X}/ifx_gen.py {C} base {p['req']} --count {N_REQ} --n {N_ANS} --seed 1 --salt ifx --gpus {g} --types {FIT_TYPES}",
               log="gen_requests")
        stat = sh(f"{py} {X}/ifx_stat.py {p['req']}", capture=True, cpu=True).splitlines()
        say("requests: " + next((l.strip() for l in stat if l.strip().startswith("all ")), "(no summary line)"))
        if not p["unseen"].exists():
            sh(f"{py} {X}/ifx_gen.py {C} base {p['unseen']} --count {N_HELD} --n {N_ANS} --seed 2 --salt ifx --gpus {g} --types {HELD_TYPES}",
               log="gen_unseen")
        stat = sh(f"{py} {X}/ifx_stat.py {p['unseen']}", capture=True, cpu=True).splitlines()
        say("requests of the kept-out kinds: " + next((l.strip() for l in stat if l.strip().startswith("all ")), "(no summary line)"))
        if not p["keep_run"].exists():
            sh(f"{py} -m wsp.case run {C} base@max_tokens={TOK} keep --n 2", env={"CUDA_VISIBLE_DEVICES": g}, log="gen_keep")
        say("hold rows: " + sh(f"{py} {X}/hold_rows.py {p['keep_run']} {p['hold']} --per-source 64", capture=True, cpu=True).strip().splitlines()[-1])
        mark("gen")

    if not done("branch"):
        if left() < NEED["branch"] and not REH:
            say(f"{left()} min left, fewer than {NEED['branch']}: the instruction stage stops here"); return
        if not p["br"].exists():
            sh(f"{py} {X}/ifx_branch.py {C} base {p['req']} {p['br']} --j {J} --salt ixb --gpus {g}", log="branch")
        # branch points (one finished thinking of one request) whose answers both keep and break the request: the pairs
        pts = {}
        for line in open(p["br"]):
            if line.strip():
                r = json.loads(line)
                pts.setdefault((r["id"], r["k"]), []).append(bool(r["correct"]))
        both = sum(1 for v in pts.values() if any(v) and not all(v))
        say(f"branch points: {len(pts)}, with both outcomes: {both}")
        if both < (MIN_BOTH if not REH else 2):
            say(f"fewer than {MIN_BOTH} branch points with both outcomes: nothing to fit; the instruction stage stops here"); return
        mark("branch")

    if not done("fits"):
        if left() < NEED["fits"] and not REH:
            say(f"{left()} min left, fewer than {NEED['fits']}: the instruction stage stops here"); return
        todo = [s for s in SEEDS if not (p["fits"] / f"s{s}" / "state.pt").exists()]
        say(f"fits: seeds {', '.join(map(str, todo)) or 'none left'}, one a GPU, {len(GPUS)} at a time")
        first = True
        while todo:
            if not first and left() < NEED["fits"] and not REH:
                say(f"{left()} min left, fewer than {NEED['fits']}: seeds {', '.join(map(str, todo))} are not fitted")
                break
            first = False
            batch, todo = todo[:len(GPUS)], todo[len(GPUS):]
            procs = []
            for s, gpu in zip(batch, GPUS):
                procs.append(subprocess.Popen(f"( {fit_cmd(s)} ) > {W.resolve()}/logs/fit_s{s}.log 2>&1", shell=True,
                                              env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)))
                time.sleep(15)
            if not all(q.wait() == 0 for q in procs):
                say("a fit failed: read xi_work/logs/fit_s<seed>.log, mend the cause, start this script again")
                sys.exit(1)
        have = [s for s in SEEDS if (p["fits"] / f"s{s}" / "state.pt").exists()]
        pl = [l.strip() for l in open(W / "logs" / f"fit_s{SEEDS[0]}.log") if "pairs" in l or "keep" in l.lower()][:2]
        say(f"fits done: seeds {', '.join(map(str, have))} | " + " | ".join(x[:200] for x in pl))
        mark("fits")
    say("INSTRUCTION STAGE DONE")


if __name__ == "__main__":
    main()
