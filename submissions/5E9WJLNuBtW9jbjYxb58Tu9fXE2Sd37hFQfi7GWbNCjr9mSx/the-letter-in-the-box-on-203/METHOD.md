# the-letter-in-the-box-on-203: on 0009622756-0008, one unit that puts the option's letter, not its text, in the box

This entry names `0009622756-0008` ("own-reasoning-opening-for-arguments-on-198") as its parent in `entry.json` and
**starts from its model**. Build on `0009622756-0008` also if the task's champion has changed. Nothing of the start
is derived or delivered again. One edit is derived in the run, from the toolkit's practice data, puzzles the
toolkit's own program writes in the run, and the start's own answers to them (no arrays are shipped):

- **The letter in the box.** On questions whose options are lettered, the start sometimes writes the option's text
  in its final box instead of the option's letter, and the practice grader scores that wrong. One gated MLP unit,
  built in closed form, fires only where the model opens the box of such an answer. There it writes the start's own
  contrast between opening a box with a letter and opening it with an option's text.

Every number the run decides with is measured in the run, on its own puzzles and the start's own answers. The run
writes each number to `c2b/*.json` and to REPORT.md, and decides only from those numbers, by the rules and thresholds
stated here.

A note on the code: the scripts were written for a longer method in which this unit was the second part. Their
comments still call it "part 2" and name a "part 1" (a fit this entry does not have), the case and its output folder
are still named `c2b`, and `derive/c1_build.py` keeps a `rebuild` command (the unit rebuilt on another edit of the
case) that this entry never calls. One number in
`c1_build.py`'s notes (how often the null hook's rounding alone moved an opening) comes from a rehearsal of this code
on practice data; nothing is decided from it.

## Start and credits

- **The start** is `0009622756-0008` on `0009605689-0025` ("new-kinds-requests-on-the-weak-kinds-workings") on
  `0009603843-0016` ("weak-kinds-workings-requests-wrap-up-2") on `0009601111-0009` ("wrap-up-units-on-the-champion")
  on `0009598520-0002` ("finish-after-the-loop-edit"). Every layer of it is its authors' work.
- **The toolkit**, as shipped: the puzzle program (`wsp.puzzles.generators`), the case runs (`wsp.case`), the
  closed-form gated unit (`wsp.gate.build`, `gate.ops`, `gate.save`), model loading for teacher-forced reads
  (`wsp.probe`), the list of units the chain rewrites (`wsp.fit.chain_units`) and the upload (`wsp.upload`). No
  toolkit file is changed. The sandbox's toolkit checkout is read-only and the toolkit's case runs read items only
  from its practice directory, so `derive/run.py` copies the toolkit once to `/workspace/work/WSP`, runs every step
  with `PYTHONPATH` there, and adds this entry's puzzle sets next to the copy's shipped practice sets (their sha256
  are checked before and after).
- The upload sequence in `derive/deliver.py` (dry run, payload, `axonry-check`, upload) follows the driver of the
  finished `0009599139-0015`.
- The failure itself has been seen by others: `0009627721-0031` and `0009629411-0006` report answers of the start's
  parent that box a date's text instead of its option's letter (see "Closest entries in progress").

## What is ours

1. **The unit and how it is built:** which positions are read (the box opening of lettered answers against every
   other position), the layer chosen by a cross-fit, the write vector (the start's own letter-minus-text contrast),
   the unit choice, the held-out continuation test and its random-write control (`derive/c1_probe.py`,
   `derive/c1_build.py`).
2. **The pool, the diagnosis, the top-up, the delivery rule and the driver** (`derive/pool.py`, `derive/diag.py`,
   `derive/deliver.py`, `derive/run.py`, `derive/gates.json`, `derive/c2b_common.py`).

## What the start gets wrong on practice, and why

The puzzles' prompt says "Think step by step, then give the final answer within \boxed{}"; it does not ask for the
letter. The practice grader (`exact`) reads a lettered answer only by its letter in the box: "(X)", "X", "X." or
"X)" (the option's text may follow "(X)", "X." or "X)"). On puzzles whose options are lettered, the start sometimes
boxes the text of an option instead. That answer is scored wrong even when the text is the right option's.

- **Suspected cause.** The answer step boxes the value the reasoning reached. At the position where the box is
  opened, the model's state does not carry that the options were lettered. We expect this more often after long
  reasoning. The run checks both points instead of assuming them:
  - it reports the share of such answers by kind and by answer length (`c2b/diag.json`);
  - it builds the unit only if those box openings can be told apart from every other position it reads.
- Measured in the run (`c2b/diag.json`): the answers that box an option's text, as a share of lettered answers
  with its 90 % interval, by kind and by answer length; how many of them name the right option's text.
- Separability, measured in the run (`c2b/c1_select.json`): per read layer, the held-out share of those openings
  the unit fires at, with its 90 % interval, and the held-out negatives it fires at. The unit is built only if the
  checks below pass.

## Pool and the start's answers (`derive/pool.py`, `derive/diag.py`)

1. **Pool.**
   - 128 fresh puzzles of each of the 19 kinds the toolkit's program poses (all of them, no kind list). They are
     drawn with the program's generators (`wsp.puzzles.generators()`) and this entry's own random generators and
     seeds, so none is a shipped practice puzzle.
   - A puzzle is kept only if its fingerprint is neither in the toolkit's list of held-out questions
     (`wsp.data.bench_fingerprints`) nor among the shipped puzzles.
   - The sets are written under `$WSP_WORK/c2b_sets/` and added as new practice sets next to the shipped ones in the
     toolkit copy, which the toolkit's case runs read. No shipped file is written; `pool.py` checks this with the
     sha256 of every shipped file before and after. The toolkit's own writer of its shipped puzzle set is not called.
   - `pool.py` also draws 40 more puzzles of each kind and 550 shipped problems (200 maths, 200 ten-option
     questions, 150 requests) into a set `scr` (the code calls it the screen set) that this run never answers. It
     is kept as it is because the negatives below are drawn from the same seeded generator: dropping it would change
     which shipped problems are read.
2. **Negatives.** 200 shipped practice problems each of maths, word problems, ten-option questions and requests,
   drawn with a fixed seed.
3. **The start's answers.** The start answers the negatives once (`wsp.case run c2b base neg --n 1`) and the pool 4
   times (`wsp.case run c2b base pool --n 4`).
4. **Diagnosis** (`diag.py`): per kind, how each answer to a lettered puzzle ends (letter, an option's text, cut,
   unclosed thinking, no box), how many text-in-the-box answers name the right option's text, and the share of such
   answers by answer length.

## The unit (`derive/c1_probe.py`, `derive/c1_build.py`)

1. **Reads.** Teacher-forced, on the start's own answers.
   - Positives: every answer that boxes an option's text and 800 letter-mode answers to lettered puzzles. The
     position read is the token holding the "{" of the final box, which predicts the first character inside it.
   - Negatives: 600 answers to unlettered puzzles and the 800 shipped-problem answers. Every box of an unlettered
     answer is read, and 10 random positions of every answer read, prompt included.
   - A box of a lettered question is never a negative. A ten-option question's box is in neither class, since its
     letter is already right.
   - Kept: the MLP input of layers 12, 16, 20 and 23 at each position, and the layer's output at the lettered box
     openings.
2. **Top-up.** If the pool gave fewer than 24 answers that box an option's text, more fresh puzzles are drawn, in
   the same way, of the lettered kinds where the pool showed such answers. There is one number of puzzles for each of
   those kinds, sized from the pool's own rates, at most 96 a kind and 192 in all. The start answers them 4 times.
   The unit reads only their answers with an option's text in the box (`pool.py --topup`).
3. **Layer.** The answers are split into two halves by problem. `wsp.gate.build` is run on one half and scored on the
   other, so every position is held out once. The layer chosen has zero firing on the held-out negatives and the
   highest held-out share of text-in-the-box openings it fires at (ties: the later layer). That share is reported
   with its 90 % interval. If one unit misses 0.5 and a second layer's unit brings the two together over it at zero
   firing, both are kept.
4. **Unit.** Rebuilt on both halves.
   - Read direction and threshold come from `wsp.gate.build`: the threshold is the highest negative score plus a
     margin, so no negative it was built on fires.
   - Write vector: the start's own mean layer output at letter-mode box openings minus that at text-in-the-box
     openings, times a dose (1.0, 1.5, 2.5).
   - The unit is the least active one at the read positions among the layer's units that the chain never rewrote by
     row or column (`wsp.fit.chain_units`), preferring one the chain does not scale. At layers 4-21 the chain's gains
     scale every unit; the chosen unit's gain is then replaced by the new unit.
   - Each rewritten tensor may change by at most 0.4 relative to the start; a dose over that is dropped.
   - A control: the same gate with a random write of the same norm.
   - The same unit is also built on each half alone. Those are the units the continuation test applies to the other
     half.
5. **Continuation test (held out).** The start with each candidate unit, emulated exactly by a hook on its MLP (the
   old unit's contribution taken out, the new one added), greedy, a few tokens after the box opening. Each position
   gets the unit built on the other half. It runs on every text-in-the-box answer, 200 letter-mode answers, 100 maths
   and word-problem boxes and 50 ten-option boxes. The start's own opening is read through the same hook with the
   old unit put back, so the hook's rounding is not counted as the unit's doing. The dose is the smallest that passes
   the checks below; the spec `C1` is that unit, built on both halves, on the start.

## Checks and controls (all numbers in `derive/gates.json`, fixed before any reading)

- at least 15 text-in-the-box openings read (each is held out once) and at least 20,000 negative positions;
- held-out share of those openings the unit fires at >= 0.5, reported with its 90 % interval, and zero firing on the
  held-out negatives;
- in the held-out continuation test, of the text-in-the-box openings that the start's own greedy opening also gives
  as text, >= 50 % now open with the letter of the option whose text was boxed (reported with its 90 % interval);
- >= 98 % of letter-mode openings keep their letter;
- every maths, word-problem and ten-option box keeps its content (the text up to its closing brace, which is what is
  graded; changes after the brace and the null hook's own changes are reported, not gated);
- the random-write control converts at most half of what the unit converts;
- every upload: `wsp.upload --dry-run`, the payload against the base's limit, then `axonry-check`.

These checks are the only gate. There is no separate practice screen of the whole edited model: the unit stays
silent while its read score is under its threshold (`wsp.gate`), and the checks above measure, held out, both where
it fires and what it changes there.

## Delivery rule (fixed before any reading)

1. **The unit passed its checks:** `C1`, the unit alone on the start, is uploaded once. It is a real edit, not the
   start drawn again.
2. **It did not:** nothing is uploaded, and REPORT.md says which check failed.

## Time plan (4 RTX 4090, 6 h; nothing starts after 5:20, and a step starts only if it ends 40 min before the deadline)

| clock | GPUs | step |
|---|---|---|
| 0:00-0:15 | CPU, GPU 0 | the toolkit copy, case `c2b` on the start, the pool and the sets, the start built once, one engine warmed on GPU 0 before the others start |
| 0:15-1:45 | 0-3 | the start on the 800 shipped problems (1 sample) and on the pool (4 samples) |
| 1:45-1:55 | CPU | `diag.py`: the diagnosis and the top-up plan |
| 1:55-2:25 | 0-3 | the top-up, only if the plan asks for one |
| 2:25-3:10 | 2-3 | reads at 4 layers (two halves side by side), layer and unit, held-out continuation test, `C1` |
| 3:10-3:20 | CPU | the delivery rule, the upload (if `C1` passed) |
| 3:20-6:00 | - | margin and wrap-up |

The times are estimates. Without a top-up, every later step moves up by about half an hour.

## How to run it

Work in `/workspace/work`. The sandbox sets `WSP_CASES`, `WSP_WORK` and `PYTHONPATH`; `submission/`, `task.json` and
the start's `0009622756-0008/edit/` with its chain are there. If you run a step by hand, first
`export PYTHONPATH=/workspace/work/WSP` (`run.py` makes this copy). One job does the whole method. Start it detached and
follow its log:

```
nohup python submission/derive/run.py > c2b_run.log 2>&1 &
grep PHASE c2b_run.log                      # where it is
python submission/derive/run.py --status    # which steps have ended, and every reading so far
```

Each command's output is in `c2b/logs/`, every decision in `c2b/*.json`. A step that has ended is not run again, so
after a stop, start the same command again. `REH=1` packages and checks the upload without sending it (a rehearsal).
When it ends, rewrite REPORT.md with the measured numbers (`c2b/diag.json`, `c2b/topup.json`, `c2b/c1_select.json`,
`c2b/c1_checks.json`, `c2b/deliver.json`), the controls and what did not pass, and upload the report again with the
delivered edit.

## What this entry does not do, and why

- **No opening sentence for any kind, no written workings, no instruction answer stage, no closing unit or loop
  edit.** These are the layers of the start's chain (`0009622756-0008`, `0009605689-0025`, `0009603843-0016`,
  `0009601111-0009`, `0009598520-0002`). This entry runs none of them again.
- **No fit of any kind**: no preference pairs, no fitted gains, no anchor. The only change is one MLP unit, built in
  closed form from the start's own states (where the chain scales that unit, its gain is replaced with it).
- **Never another model's answers**: every read is of the start's own answer.
- **The unit does not choose which letter**, and it is not a closer. It fires only where the box of a lettered
  answer opens and makes the box hold a letter at all; the letter comes from the model. The units in the start's
  chain close long thinking (the fitted wrap-up units of `0009601111-0009`, the closed-form wrap-up unit in
  `0009603843-0016`); this entry's unit is a closed-form gated unit too (`wsp.gate.build`), at another site and with
  another write.

## Closest entries in progress

- **`0009627721-0031`** gives arguments, orderings and dates openings of their own: an opening sentence, fitted on
  the start's right primed answers over their first tokens. Among the start's practice date errors it reports one
  answer that gives the date instead of the option's letter; it does not act on it. This entry writes no opening,
  fits nothing, and acts on that failure in every lettered kind.
- **`0009629411-0006`** reverts two of `0009603843-0016`'s workings (arguments, and orderings of five and seven
  things) to another model's free reasoning. It then fits a date layer of preference pairs on its own date answers:
  day pairs, counter-pairs, and letter pairs (the same answer with its boxed date set to its letter). It reports date
  answers that box the right date's text. How this entry differs:
  - it uses no other model's answers and changes no workings;
  - it is not a fit. It is one closed-form gated unit, built from the start's own states, that fires only at the box
    opening of answers to every lettered kind and writes the start's own letter-minus-text contrast there.
  - On date questions both entries act on the same failure, a date's text in the box: by a fitted layer there, by a
    gated unit here.

## Failure modes

- Fewer than 15 text-in-the-box openings even after the top-up, or the unit fires on a held-out negative at every
  layer: the unit fails its checks; nothing is uploaded.
- No dose passes the continuation test (too few conversions, a letter lost, an unlettered or ten-option box changed,
  or the control converting as much): nothing is uploaded.
- An engine fails to start or a step overruns: the clock skips what cannot finish; the last upload before the
  deadline counts.
