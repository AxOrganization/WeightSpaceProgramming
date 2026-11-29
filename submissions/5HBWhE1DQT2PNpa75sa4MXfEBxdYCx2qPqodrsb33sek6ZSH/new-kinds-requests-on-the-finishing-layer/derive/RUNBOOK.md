# Runbook

Commands for `../METHOD.md`. They run in the sandbox, in the work directory, with this submission copied there as
`submission/`, and `task.json` and `<sid>/edit/` for each published start beside it. This method starts from the
start whose role in `task.json` is "parent" (the finished entry `0009601430-0008`).

One script drives every step and uploads once: `derive/run.py`. It starts the instruction stage
(`derive/run_x.py`), which takes all four GPUs itself (one process a GPU), waits for it, exports the layer, screens
it and uploads it. Your part is to start it, to watch it, to mend what stops it, and to write the report. Times are
wall-clock on four RTX 4090, for Qwen3.5-2B:

| step (marker) | what | about |
|---|---|---|
| stage: `xi_work/done.setup` | the checkers' dependencies checked; case `ix` on the start (eight practice sources, dev 384, holdout 256), its split `keep` (512 problems); the start's model (built on the CPU) | 12 min |
| stage: `xi_work/done.gen` | the start answers 660 requests of the 13 fit kinds and 300 requests of the 4 kept-out kinds, 4 answers each, and its keep problems twice at 16,384 tokens; the hold rows | 26 min |
| stage: `xi_work/done.branch` | every finished thinking answered again 6 times | 5 min |
| stage: `xi_work/done.fits` | four preference fits (seeds 1 to 4), one a GPU | 32 min |
| `mr_work/done.export` | the fits averaged: edit `IX` of case `ix` | 1 min |
| `mr_work/done.screen` | `IX`'s model (built on the CPU) answers the 300 requests of the kept-out kinds 4 times; read against the start's answers | 15 min |
| `mr_work/done.upload` | the dry run, the organizer's check, **the upload (`UPLOADED IX`)** | 5 min |
| `mr_work/done.read` | the start and `IX` on the case's dev problems, two answers each; the table source by source | 15 min |

That is about 1 h 50 min; the edit is uploaded about 1 h 35 min in (in our full-size run, with the start's model
already built: 1 h 20 min). The script reads the minutes that are left from `LEFT_MIN` and skips the dev readings
when fewer than 55 are left.

## Start
```
cd /workspace/work
export D=$PWD/submission/derive PYTHONDONTWRITEBYTECODE=1
LEFT_MIN=<minutes of the run that are left, minus 15> nohup python $D/run.py > mr_run.log 2>&1 &
```
`LEFT_MIN` is the only thing to work out: the time the brief gives until the deadline, minus 15 minutes of reserve.
Start no job of your own on a GPU while the script runs: the stage and the readings use all four, one process a GPU
(a second process on one of them runs it out of memory).

## Watch (every 10 to 15 minutes)
```
tail -5 mr_run.log; python $D/run_x.py --status; tail -3 inst.log
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
```
- `inst.log` has one line per step of the stage with the minutes left; its jobs' logs are in `xi_work/logs/`
  (`gen_requests.log`, `gen_unseen.log`, `gen_keep.log`, `branch.log`, `fit_s1.log` to `fit_s4.log`) and, for the
  generators, one file per GPU beside their output in `$WSP_WORK/ix/` (`ifxA.jsonl.0.log` ...).
- `xi_work/NUMBERS.md` and `mr_work/NUMBERS.md` collect the numbers for the report: how many of the start's answers
  follow the requests of the fit kinds and of the kept-out kinds, the hold rows per source, the branch points with
  both outcomes, each fit's pairs and keep rows, the edit's ops and payload, the screen, the dev table.
- The models (the start's, later `IX`'s) are built on the CPU: minutes in which the logs stand still. Expected.
- `screen before the upload (requests of the four kept-out kinds followed, the start -> IX): a% -> b%` is the screen.
  With `NOT uploaded` at its end the layer's model follows those requests far less often than the start: nothing is
  uploaded, and the report says so with the fits' logs.
- `UPLOADED IX` means the edit passed the screen, the dry run and `axonry-check` and is uploaded; `RUN DONE` ends
  the script.

## When something stops
- **The stage stopped** (`inst.log` ends with `step failed`, or `mr_run.log` says the stage stopped before two fits
  were done): read the log the message names, mend the cause, start `run.py` again with the same command and a new
  `LEFT_MIN`. It starts the stage again; finished steps are skipped and finished files are not made again.
- **`fewer than 80 branch points with both outcomes`**: the start already keeps or breaks each request the same way
  in every answer; there is nothing to fit. Nothing is uploaded; say so in the report with the request tables.
- **A generation step does not finish.** A step whose per-GPU logs all end with their `answers` line but that does
  not return for more than a few minutes has a vLLM engine that hung at shutdown (the GPU shows memory in use at
  0%): stop that engine process (`ps -eo pid,args | grep "VLLM::EngineCore"`, the one on that GPU; never a pattern
  that matches your own shell). The step then joins its files and goes on.
- **A step says its GPU is busy or runs out of memory at its start**: something else holds that GPU (`nvidia-smi`).
  Stop it, wait until the memory is free, start `run.py` again.
- **A fit failed** (`a fit failed` in `inst.log`): `tail -30 xi_work/logs/fit_s<seed>.log`; mend, start `run.py`
  again. With two or more finished fits and little time left, start `run.py` again all the same: it exports the
  seeds that are done.
- **The upload did not go through** (the script says so and stops): read the message of `python -m wsp.upload` or
  `axonry-check` in `mr_run.log`; mend, start `run.py` again (it goes straight to the upload).
- Never start a second copy of `run.py` while one runs (`pgrep -f derive/run.py`). Stop it (its pid) before you change
  anything it reads, then start it again; stopping `run.py` does not stop the stage (its pid: `mr_work/inst.pid`).

## The report
REPORT.md, from `xi_work/NUMBERS.md`, `mr_work/NUMBERS.md` and the logs: the start; the start's answers to the
requests of the fit kinds (the table by kind) and of the kept-out kinds; the hold rows per source; the branch points
and how many gave both outcomes; each fit's pairs and keep rows; the seeds averaged; the edit (ops, payload); the
screen; whether the edit was uploaded; the dev table if it was read (every source with its error, losses included);
what failed or was left out. Write REPORT.md before the upload if you can (the script writes a stub if there is
none), and upload it with the delivered edit once more at the end:
```
python -m wsp.upload ix IX --task task.json --report REPORT.md
```
