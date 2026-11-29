# Requests of new kinds on the finishing layer: the published instruction-kinds stage, fitted on the finished 0009601430-0008

This entry names the finished entry `0009601430-0008` ("finish-the-thought-layer-on-173") as its parent in
`entry.json` and **starts from its model**: `0009598520-0002` with that entry's layer on top, a model that finishes
its long answers and carries no layer for requests. Nothing of the start is derived or delivered
again. One layer of per-unit and per-head gains is fitted in the run, on the start's own answers to practice
requests, and delivered as one edit on the start. No arrays or data are shipped.

## Credits, and what is ours
- **The start** is `0009601430-0008` on `0009598520-0002`; every layer of it is its authors' work.
- **The whole instruction stage** is the published method of the finished entry `0009602170-0009`
  ("requests-of-new-kinds-then-close-in-time", its track A): requests of instruction kinds the practice sets lack, the
  start's own answers to them, the visible answer written again after one and the same finished thinking, a
  preference fit of per-unit and per-head gains (layers 4 to 21) where some answers keep the request and others
  break it, held by a keep term on the start's own right answers to all eight practice sources, 13 kinds fitted and
  4 kept out of every fit. **Every file of `derive/ix/` and `derive/paired.py` is that entry's published file,
  unchanged** (`derive/ix/hold_rows.py` is its `derive/hold_rows.py`). That entry credits, and we credit with it,
  the toolkit's route (`playbook.md`, "Separate the answer from the thinking"), the second stage of
  `0009591920-0008` and `0009598608-0007`, whose `derive/on/` files `derive/ix/` copies, and the checkers of public
  training instruction types of open-instruct in `derive/ix/ifg/` (Apache-2.0).
- The finished entry `0009605689-0025` fitted the same stage on another finished start, `0009603843-0016` (the
  champion with written workings of ten puzzle kinds, another instruction layer at half strength and a wrap-up
  unit), with a driver of its own, and checked beforehand that the stage's published layer, applied as it is, costs
  that start nothing on practice problems. We use none of its files; section 2 makes the same kind of check for our
  start, with that entry's published layer.
- **Ours:**
  1. **the start**: the stage has been fitted on starts that still lost long answers to the token limit or that
     already carried another instruction layer and a puzzle layer; here it is fitted on a start that finishes its
     answers and carries neither, and section 2 measures what its layer does there;
  2. **`derive/run_x.py` and `derive/run.py`**: the stage's own commands, in its order, as one job that can be started
     again, on all four GPUs (every generator on four, the four seeds fitted at once), with the start's reading of
     the kept-out kinds taken inside the stage;
  3. **the screen before the upload** (`run.py`): the layer's model answers the requests of the kept-out kinds
     before anything is uploaded, and an edit whose model follows them far less often than the start is not
     uploaded. In one of our full-size fits of another layer the fit left its course and its edit wrote noise, while
     the upload's dry run and the organizer's check passed; a reading of the model is the one check that sees this;
  4. the threshold of 80 branch points with both outcomes below which nothing is fitted (the published stage stops
     under 150; a published run of it stood at 161), and the delivery rule of section 3.

**Entries in progress on this line that use related parts, and how this one differs.**
- `0009603370-0002` (withdrawn by its author; `0009603843-0016` replaced it) runs another published instruction
  stage (`0009588957-0032`'s: the toolkit's instruction types, other checkers) beside a puzzle layer and a wrap-up
  unit. Our own `0009602871-0008` and `0009603257-0025` (not funded) run that other stage too, beside puzzle
  workings of our own. None of that is here: no puzzle layer, no wrap-up unit, and the stage is the instruction-kinds
  stage of `0009602170-0009`.
- `0009604863-0013` repairs two case instructions by rule and learns the repaired answers, prefers right
  continuations of maths answers, distils the start's own right answers and adds wrap-up units, on the champion. It
  has no requests of further kinds and no preference between answers written after the same thinking.

## 1. What the start does with requests (practice requests; the start `0009601430-0008`; our measurements)
Requests of the stage's further kinds, built by `derive/ix/ifx.py` from practice material, four answers each at the
profile's full token limit:

| requests | followed | kept in some answers and broken in others | followed in none |
|---|---|---|---|
| 660 of the 13 fit kinds | 79.2% | 32.0% of the requests | 6.8% |
| 300 of the 4 kept-out kinds | 49.7% | 31.0% | 35.0% |

The toolkit's own two instruction sets the start follows 93.3% and 95.8% of the time (400 and 300 practice requests,
two answers each): there is little left to gain there. Answered again six times after one and the same finished
thinking, 211 of 2,639 thinkings give both an answer that keeps the request and one that breaks it.

The reason is the published stage's: a model follows the kinds of instruction it has met and breaks the others, and
the break is made in the visible answer. After one and the same finished thinking the start writes an answer that
keeps the request and, sampled again, one that breaks it; preferring the one that keeps it moves the answer stage
and leaves the reasoning where it is, and gains of units and heads only scale what the model already computes.

## 2. What the stage's layer does on this start (practice problems; every reading paired with the start on the same problems and seeds)
Before fitting anything we put the stage's published layer (the 832 gain ops of `0009605689-0025`, fitted on
another start) on top of our start's model as it is and read it against the start:

| practice list | problems | readings a side | the published layer on the start, against the start |
|---|---|---|---|
| word problems | 300 | 4 | +1.00 +- 0.76 |
| maths | 300 | 2 | +0.00 +- 1.06 |
| ten-option multiple choice | 300 | 3 | -0.33 +- 1.25 |
| puzzles (nineteen kinds) | 684 | 2 | +1.17 +- 0.72 |
| requests, the toolkit's two sets | 400 and 300 | 2 | -1.25 +- 1.05 and -2.00 +- 1.17 |

Fitted elsewhere, the layer costs this start nothing beyond the error on problems of any type; on the toolkit's own
request sets it reads one to two points lower (it was fitted with another start's answers to them held, not this
start's).

In the run the layer is fitted again on this start's own answers, with the start's own right answers to all eight
practice sources held.

**A full-size run of this method on the start** (our rehearsal on four RTX 4090, the upload as a dry run): 406
preference pairs from 2,638 branch points; four fits, each holding 416 of the start's own right answers (36 to 63 a
source, all eight sources); the layer: 829 gain ops, payload 0.59 MB, unit gains between 0.83 and 1.25. Requests of
the four kept-out kinds, 300 requests and four answers each, the layer's model against the start:

| kept-out kind | requests | followed by the start -> with the layer | paired gain |
|---|---|---|---|
| the last word of each sentence | 96 | 52.3% -> 74.2% | +21.9 +- 3.2 |
| every word pair wrapped in brackets | 75 | 15.3% -> 23.7% | +8.3 +- 2.7 |
| no exclamation marks | 105 | 75.2% -> 80.7% | +5.5 +- 1.8 |
| two words with different counts | 99 | 45.2% -> 44.9% | -0.3 +- 0.8 |
| all four | 300 | 49.7% -> 58.7% | **+9.0 +- 1.3** |

The same layer, read on practice problems that no fit of it has seen (paired with the start on the same problems
and seeds):

| practice list | problems | readings a side | the fitted layer against the start |
|---|---|---|---|
| word problems | 300 | 4 | +0.33 +- 0.73 |
| maths | 300 | 2 to 3 | +0.67 +- 0.92 |
| ten-option multiple choice | 300 | 3 | +0.67 +- 1.34 |
| puzzles (nineteen kinds) | 684 | 2 | +1.10 +- 0.76 |
| requests, the toolkit's two sets | 400 and 300 | 2 | +2.00 +- 0.82 and +0.83 +- 0.93 |

Fitted on this start with its own right answers held, the layer costs no task type anything we can measure, and
the loss the published layer showed on the toolkit's request sets is gone.

The run's own reading on the case's dev problems (48 a source, two answers each; points, +- one SE): word problems
+2.1 +- 2.1, maths +0.0 +- 1.5, ten-option multiple choice -1.0 +- 3.2, four-option multiple choice -3.1 +- 4.3,
long-story questions -3.1 +- 4.8, the two request sets +1.0 +- 2.8 and +5.2 +- 4.8, puzzles -2.1 +- 1.5; pooled
-0.1 +- 1.2. No source is lower by more than two SE; a table of this size cannot tell a point or two either way,
which is why the larger lists above were read.

## 3. Method (4 x RTX 4090; `derive/RUNBOOK.md` has the commands and what to do when a step stops)
One script, `derive/run.py`, does every step and can be started again (a finished step leaves a marker):

1. **The stage** (`derive/run_x.py`, started by `run.py`; it takes all four GPUs itself):
   case `ix` on the start (`wsp.case init ix --profile <base> --parent <start>/edit/edit.json --practice gsm8k_train
   math_train mmlupro mmlucf musr ifsynth tuluif bbhsynth --dev 384 --holdout 256`; `wsp.case split ix keep --n 512`);
   the checkers' dependencies checked (a checker that raises would count every request as not followed);
   the start's own answers: 660 requests of the 13 fit kinds and 300 requests of the 4 kept-out kinds, four answers
   each (`ix/ifx_gen.py`), and its keep problems twice at 16,384 tokens (`wsp.case run ix base@max_tokens=16384 keep
   --n 2`); the hold rows, 64 right answers a source (`ix/hold_rows.py`);
   every finished thinking answered again six times (`ix/ifx_branch.py --j 6`); with fewer than 80 thinkings that
   give both an answer that keeps the request and one that breaks it, nothing is fitted;
   four preference fits, seeds 1 to 4, one a GPU (`ix/pref_gains2x.py --layers 4-21 --heads --beta 0.1 --nll-w 0.2
   --max-pairs 2 --bad-cut --epochs 2 --keep <hold rows> --keep-w 10`).
2. **The layer**: the fits averaged in log space at full strength (`ix/fit_gains.py export --k 1.0`): edit `IX` on
   the start. At least two seeds must be there.
3. **The screen**: `IX`'s model answers the 300 requests of the kept-out kinds four times; if it follows them more
   than 10 points less often than the start, nothing is uploaded and the report says so. (The published stage reads
   the same requests after its upload; here they are read before it.)
4. **The upload**: the dry run, `axonry-check`, the upload of `IX`.
5. **For the report**: the start and `IX` on the case's 384 dev problems, two answers each, compared source by
   source (`derive/paired.py`).

**The delivery rule (fixed here).** `IX` is uploaded when at least two fits ended and the screen passed. The dev
readings come after the upload and do not change it; the report gives every source with its error, losses included.

**Time.** In our full-size run on four RTX 4090 the start's own answers took 26 minutes (requests of the fit
kinds 11, of the kept-out kinds 8, the keep problems 6), the branches 5, the four fits 32, the export 1, the screen
15 (the layer's model built on the CPU, then its answers to the kept-out kinds) and the dry run with the check 2:
the upload point came 1 h 20 min after the start, and the dev readings took 14 minutes more. The start's model was already built there; building
it takes about 10 minutes more. `run.py` reads the minutes left from `LEFT_MIN`, the stage stops where it is when
too few are left for its next step, and the dev readings are skipped under 55 minutes.

## 4. What to expect
- Requests of the kept-out kinds followed more often than by the start, by several points; the practice sets' own
  requests about as before (the start is near its ceiling there).
- Maths, word problems, multiple choice and puzzles within their error: the layer is fitted with the start's own
  right answers to all eight sources held, and applied as published it moved none of them beyond its error here.
- A null or a loss is a result: the report gives every reading with its error.

## 5. Rules kept
- Practice data and the start's own generations only; no benchmark item, answer or result is used anywhere.
- Everything delivered is derived in the run; no weights, arrays or precomputed values are shipped.
- Code taken from finished entries is named above; `derive/run.py` and `derive/run_x.py` are ours.
