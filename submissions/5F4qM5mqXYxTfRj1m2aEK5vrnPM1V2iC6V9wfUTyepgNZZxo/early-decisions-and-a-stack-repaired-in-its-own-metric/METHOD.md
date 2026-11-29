# early-decisions-and-a-stack-repaired-in-its-own-metric: the champion's early maths decisions re-fitted on its own answers, then two word layers added through a repair that brings its puzzle answers back while moving the gains least where the stack's own answers are sensitive

This entry names the published champion `0009591920-0008` as its parent in `entry.json` and **starts from its model**.
Nothing of the parent is derived or delivered again. Three gain layers are fitted in the run, each on the start's own
answers to practice problems. The first upload is one of them alone (`E`, early decisions in maths). The second upload
(`X`) is the three layers composed and repaired; it replaces `E` only by the rule fixed below. No arrays or data are
shipped.

## Credits, and what is ours
- **The start** is `0009591920-0008`.
- **The gain format** (one factor per MLP unit and per attention head, layers 4-21, written as `scale_rows` /
  `scale_cols`) is that of `0009538688-0019` ("self-distill-gains"). **The preference fitter, the exporter and the
  sampler** (`derive/ec/pref_gains2.py`, `derive/ec/fit_gains.py`, `derive/ec/samp.py`) are the published code of
  `0009568722-0012` ("early-decision-credit") and `0009571447-0015`, unchanged.
- **Early decisions inside the thinking** (restart an answer from a point early in its thinking, prefer the
  continuations that end right) is the method of `0009568722-0012`, also described in the toolkit's playbook.
  `derive/ec/branch.py` and `derive/ec/branch_lp.py` are that entry's published code, unchanged.
  `derive/ec/pref_gains2h.py` is its fitter `pref_gains2.py` with one addition of ours: problems held out of the fit and
  scored while it runs (`--holdout-frac`, `--eval-every`); the fit itself is unchanged.
- **Solution-conditioned self-distillation** and its **thinking-safe target** come from arXiv 2607.13643 and 2607.02234.
- **Question guidance** (`derive/qg/qguide.py`), **the own-outcome layer on whole answers** and **the closed-form
  closing fix** (`derive/close_fix.py`) are from our own finished entry `0009605366-0002`
  ("question-guidance-and-own-outcomes-with-workings"), unchanged. That entry repaired its puzzle cost with the
  workings chain of `0009580621-0022`; this entry does not use that chain.
- **Ours, new here:**
  1. the early-decision layer **on this champion**, fitted on restarts of its own maths answers, and its readings;
  2. the finding that the three layers composed add up on maths and on word problems and what that costs
     (section "What we measured");
  3. **the repair** (`derive/proj_fix.py`): one step in gain space, in closed form from forward and backward passes,
     that brings the start's own right puzzle answers back **while holding what the stack newly solves** (pairs of the
     stack's own right answer against the start's wrong answer to the same problem), and that is taken **in the metric
     of the stack's own behaviour** (the diagonal Fisher information of the stack's own maths and word answers): the
     gains move least where the stack's answers are most sensitive to them;
  4. the finding that the strength of that metric decides how much of the maths gain survives the repair;
  5. the driver `derive/run.py` and the delivery rule.

## What we measured (practice problems only; every reading is paired with the start on the same problems and seeds; screens share no problem with any fit pool)
`E` = early-decision gains: 163 maths problems the start answers both ways, one right and one wrong answer each cut at
10 / 25 / 50% of the thinking, 4 continuations a cut (3,912 continuations), preference of the continuations that end
right on the first 2,048 tokens after the cut. `P` = own-outcome gains on right-against-wrong word answers. `Q` =
question guidance on 250 word-pool problems. `CF` = the closing fix of `P` then `Q`. `S` = `P`, `Q`, `CF`, `E`.
`X` = `S` + the repair (metric strength 1000).

| edit | maths (400) | word problems (600) | puzzles (1,140) | ten-option multiple choice | instruction requests (300) |
|---|---|---|---|---|---|
| `E` | +2.44 +- 1.20 | +2.62 +- 0.82 | -0.13 +- 0.52 | +1.92 +- 1.69 (391) | +0.67 +- 1.13 |
| `S` (no repair) | **+4.38 +- 1.01** | **+3.25 +- 0.90** | **-2.76 +- 0.74** | +1.46 +- 1.21 (685) | +0.00 +- 1.23 |
| `X` | +2.81 +- 1.07 | +3.12 +- 0.96 | -0.25 +- 0.39 | +1.09 +- 1.23 (685) | +0.17 +- 1.12 |

`X` on 200 four-option questions: +0.50 +- 2.10. Readings pool two to four answers a problem (three samples of the
puzzle screen for `X`). The held-out preference check of `E`'s fit did not move (0.45 of held-out pairs preferred, shift
-0.96 +- 0.75 nats); its readings on fresh problems are the table's. The two ten-option screens disagree for `X`
(+3.58 +- 1.68 on 391 questions, -2.21 +- 1.79 on 294).

**The layers add up, and the sum costs puzzles.** `S` reads higher than any layer alone on maths and word problems
and loses 2.8 points of puzzles; the loss is spread over puzzle kinds (shapes from paths, ordering deductions, object
counting), so no single decision explains it as the open close did in `0009605366-0002`.

## The repair, and what decides how much it keeps
`derive/proj_fix.py` works on the log-gains of `S`. Rows, all teacher-forced:
- **puzzles:** the mean token log-probability of the start's own right puzzle answers (480 answers; four kinds weighted
  x3 / x2: shapes, seven- and five-object deductions, object counting); target: back to the start's value;
- **held, at twice the weight:** per problem, the margin between a right and a wrong answer, kept at the stack's value:
  the start's own word answers; the start's own maths restarts from one cut point; and **gain pairs**: the stack's own
  right answer against the start's wrong answer on problems the stack newly solves (word and maths), read on the
  first 1,024 answer tokens.
The step is `delta = M^-1 J^T (J M^-1 J^T + ridge)^-1 t` with `M = 1 + lam * F`, `F` the diagonal Fisher information of
the stack's own answers (120 windows of maths answers, 120 of word answers), each family scaled to mean 1; 4 rounds.

What we read for variants of the repair (same holds; maths 400 problems, puzzles 1,140):

| repair | maths | word | puzzles | ten-option | requests |
|---|---|---|---|---|---|
| no metric (`lam` 0) | +2.31 +- 1.15 | +3.29 +- 1.06 | -0.26 +- 0.42 | -2.81 +- 2.01 (391) | -0.83 +- 1.48 |
| `lam` 10 | +1.06 +- 1.50 | +3.29 +- 1.12 | -0.22 +- 0.51 | | |
| `lam` 100 | +2.06 +- 1.11 | +4.79 +- 1.22 | -0.22 +- 0.54 | +0.29 +- 1.57 (685) | -0.17 +- 1.48 |
| `lam` 1000 (`X`) | +2.81 +- 1.07 | +3.12 +- 0.96 | -0.25 +- 0.39 | +1.09 +- 1.23 (685) | +0.17 +- 1.12 |

Every repair takes the puzzles back; each gives back part of the maths gain of `S` (+4.4); the metric's part is inside
the errors of these readings on maths and is clearest on the screens the repair never sees (multiple choice,
requests). **What did not help** (each read the same way): 2,000 puzzle rows from newly generated puzzles of the
toolkit's kinds (maths +1.44 +- 1.11 at `lam` 1000); the repaired stack at 1.3 times its strength (puzzles
-1.54 +- 0.64); keeping the gains only on units that are quiet on puzzle answers (units are not selective: the ratio
of a unit's activity on puzzle answers to its activity on maths and word answers is 0.79 to 1.11 for 80% of the
units); a metric built from the full covariance of each layer's output on maths and word tokens (it keeps the same
share of the puzzle rows' gradient as of the held rows'); a question-guidance layer fitted on instruction requests
(about 6 points lower on requests alone).

## Method
Work in `/workspace/work` (the sandbox sets `WSP_CASES`, `WSP_WORK`, `PYTHONPATH`); the bundle's `submission/`,
`task.json` and the parent's `0009591920-0008/edit/` are there. Build on the parent named here, also if the task's
champion has changed (every layer is fitted on that model's own answers). Keep `PROGRESS.md` current (the script
writes its first line).

The whole method is one resumable script. Run it as a background job and run it again whenever it ends with exit
code 3 (it stops between steps so that no job runs longer than about 50 minutes; the long steps run as detached
processes that the next call waits for):
```
python submission/derive/run.py --upload        # exit code 3 = "run me again"; RUN_END in its last line = finished
python submission/derive/run.py --status        # which steps are done
```
What it does, in order (sizes and planned minutes at the top of the script):
1. Case `main` on the parent; the start's model; the problem lists (`derive/sets.py`): a word pool of 1,000
   `gsm8k_train` problems (its last 160 are kept out of every fit and are the word screen), a maths pool of 600
   `math_train` problems, 30 puzzles per kind for the repairs, and screens for puzzles (40 per kind), instruction
   requests, multiple choice and maths.
2. The start's own answers: 4 per pool problem (word pool in two jobs, then the maths pool).
3. **Early-decision restarts** (`ec/branch.py`): for at most 165 maths problems answered both ways with at least 3,000
   thinking tokens, one right and one wrong answer are cut at 10, 25 and 50% of the thinking and continued 4 times
   each (detached; about 70 minutes on four GPUs).
4. **Three fits, one per GPU, all on the start** (detached): `P` (`ec/pref_gains2.py` on the word pool's
   right-against-wrong answer pairs), `Q` (`qg/qguide.py` on 250 word-pool problems), `E` (`ec/pref_gains2h.py` on the
   restarts, first 2,048 tokens after the cut, a fifth of the problems held out and scored). On the fourth GPU,
   meanwhile: the start's answers to the repair puzzles (1 each) and to the puzzle screen (2 each). Each fit is
   exported as its own layer on the parent (`ec/fit_gains.py export`).
5. **First upload: `E`**, before any screen, so that the run cannot end with nothing delivered. At the same time the
   closing fix of `P` then `Q` is computed (`derive/close_fix.py --mode margin`).
6. `S` = `P`, `Q`, the closing fix, `E`. The stack's own answers, 2 per problem, to 480 fit-side word problems and to
   the maths pool: the gain pairs and the Fisher windows of the repair.
7. **The repair** (`derive/proj_fix.py`, detached, one GPU, about 30 minutes) with the settings of the section above
   (`lam` 1000); `X` = `S` + the repair. Its teacher-forced readings on other puzzles and other pairs (the lines
   `[pf] STACK`, `[pf] STACK + fix`) go into the report.
8. **The check:** `X` answers the puzzle screen (2 answers a problem), paired with the start.
9. **Second upload: `X`**, if the check holds (rule below). Then, while time allows, readings of the delivered edit
   (puzzles, instruction requests, multiple choice; maths; word problems) and, when a reading was added and at least
   20 minutes are left, a final upload of the same edit with the report.

**The delivery rule (fixed before any reading).** `E` is uploaded first. `X` replaces it only when, on the puzzle
screen, `X` has no more answers ending with the thinking open than the start has plus 2, and its puzzle reading is not
lower than the start's by more than twice its standard error, nor by more than 1.0 point. The script starts a step
towards `X` only while the time left covers the remaining steps and an upload (the stack's answers need 102 minutes
left, the repair 62, the check 30); otherwise `E` stays. The readings taken after the delivery are reported and change
nothing.

When the last line is `RUN_END`: the uploaded report is `cases/main/report_X.md` (or `report_E.md` when `E` stayed):
every reading the script took. Add to it, in your own words, what was targeted, each fit's example counts, the
repair's readings, the check, every screen reading with its error (losses included), which edit was delivered and why,
and what did not work; upload again with `python -m wsp.upload main <edit> --report <file> --task task.json` if time
allows, and end the run (`axonry-done`).

**Time (4 GPUs; planned, from our own runs of each step).** Start's build 12 min; word pool two jobs of about 16 min;
maths pool 42; restarts 72; fits 50 in parallel (the puzzle rows are sampled meanwhile); `E`'s build and first upload
15 with the closing fix alongside (**about 3 h 45 min to the first upload**); the stack's build and answers 40; the
repair 32; `X`'s build and check 15; second upload 15 (**about 5 h 25 min**). The readings afterwards are taken only
while the time left covers them and a final upload.

## What to expect
- `E`: maths about +2 and word problems about +2.5 over the start, puzzles, multiple choice and instruction requests
  within their error (each reading here carries an error of about one point, and the fit of a new run is a new draw).
- `X`: maths about +2 to +3 and word problems about +3; puzzles within about half a point of the start. The fits are
  new draws: the question-guidance layer in particular differs from draw to draw in what it costs on puzzles, which
  is why `X` is checked on the puzzle screen before it replaces `E`.
- A null or a loss on any screen is a result: the report gives it with its error.
