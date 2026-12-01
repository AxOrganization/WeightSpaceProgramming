# Two of the parent's workings give way off the practice form: revert them to the champion's own reasoning, then teach the result to count dates from today

This entry starts from its parent `0009605689-0025` (named in `entry.json`): a published entry of this line that
answers ten puzzle kinds with short written workings (taught by its own parent, `0009603843-0016`). It delivers one
edit made of two layers of rewritten MLP units, fitted in the run on practice data only:

- **A, the revert (128 units).** Two of the parent's workings, formal fallacies and orderings of five and seven
  objects, are right on the toolkit's practice form and give way as soon as a puzzle leaves it; orderings of seven
  objects give way most. Layer A puts these two kinds back on the champion's own free reasoning: the first 1,024
  tokens of the champion's right answers to practice puzzles of the two kinds, seven-object orderings weighted up,
  are fitted into the parent, while a hold keeps the parent's own answers on every other kind.
- **B, the date layer (128 other units), fitted on top of A.** The parent's date answers fail in ways a program
  can recognise: it counts the day from a stated "tomorrow" or "yesterday" instead of from today, it works today
  out wrongly from a story (hours to a new day, a delayed event, the day before yesterday), and it sometimes boxes
  the right date's text instead of its option letter. A preference fit on A's own answers, each right answer
  against a wrong one of the same puzzle, teaches it to count from today and to box the letter.

Everything the run fits and checks is practice data: the toolkit's practice sets, puzzles written by the toolkit's own
program (`wsp.puzzles`), and puzzles of the same sentence forms written and solved by the programs in `derive/`
(each checked against the toolkit's benchmark fingerprints and dropped on a match). The champion's model is in the
bundle: its answers to practice puzzles are the revert's material.

The whole method was rehearsed on boxes set up as a run's sandbox (the toolkit at the rules' pin, the parent and the
champion built from their published chains): section 2 gives what it measured, section 4 its times.

## 1. What the parent gets wrong, and why

All figures below are our own measurements on practice puzzles, two to four answers each, with the evaluation
profile's sampling; "±" is the standard error paired by puzzle.

### 1.1 Two workings that hold on the practice form only

The parent's working for formal fallacies supposes the conclusion false and pushes single values through the rules.
That is a complete procedure for the toolkit's practice arguments (one or two rules about one person) and an
incomplete one for anything else. Its working for orderings places the free items chain by chain without checking
every clue, which is enough when each clue is needed and wrong when a paragraph says more than it needs. Wider
puzzles of the same sentence forms (`derive/ffwide.py`, `derive/ldwide.py`) show it:

| Practice puzzles | parent | champion (free reasoning) |
|---|---|---|
| formal fallacies, the toolkit's form | 96.7 | 95.8 |
| ... three rules / "no one who" / "or" in the then-part | 91.7 / 97.5 / 91.7 | 99.2 / 99.2 / 98.3 |
| ... a premise about "somebody" | **75.0** | **100.0** |
| orderings, the toolkit's form, five / seven objects | 97 / 93 | 99 / 95 |
| ... with clues the others imply, five / seven | **77 / 72** | **100 / 96** |
| orderings of seven objects, four forms, 200 more puzzles | **86.2** | **94.2** |

The seven-object orderings are where the working gives way most (with clues the others imply: 76 against the
champion's 95), so the revert's material has 360 more of them. On the toolkit's own practice set these are also the
parent's two weakest short-working kinds (formal fallacies 30/32, orderings of five 30/32 and seven 28/32; its other
eight worked kinds 31 to 32 of 32).

### 1.2 Dates: the day counted from the wrong date

The parent reasons dates freely (a median of 8,600 tokens for a right answer). Of its 88 wrong answers to 420 date
puzzles of seven forms (`derive/dwide.py`), 20 box the right date's text instead of its option letter (the grader
takes only the letter), about 30 are one or two days off, and about 25 slip a month or a year. On the toolkit's form,
the first sentence decides: "Today is ..." is 1% wrong, "Tomorrow is ..." 23%, "Yesterday was ..." 39%; on 200
fresh puzzles of the last two, 126 of the parent's 140 wrong answers are one or two days off. In those answers the
right reading is often written down and then dropped, and the long part of a wrong answer comes after the slip: 44%
of them say their own result is not among the options (19% of the right ones) and argue for the nearest one.

Today is also often to be worked out from a sentence about another date or time. On 210 practice puzzles of seven
such story forms (`dwide.STORY_FAMILIES`) the parent is at 87.4: 68 when a new day is some hours away ("1975 is
coming in 60 hours"), 75 for "the day before yesterday was ...", 85 for an event delayed or moved up to today. Its
wrong answers there are one or two days off or a year off: the hours turned into days around midnight, the move read
the wrong way, the new year crossed wrongly; some of its longest answers take "1975 is coming" for a riddle.

What does not work on this model (do not repeat): a short written date working fitted as the answer (it is copied
in form and executed wrongly: 94.8 to 76.9 and 62.0); SFT on the model's own right date answers, whole or only the
opening (no change on the tomorrow/yesterday puzzles: -2.2, -3.0, +0.0); a preference on day pairs alone (+7 on
tomorrow/yesterday but -2 where the stated date is today: it learns "move off the stated date").

### 1.3 Why B comes after A, on A's own answers

The revert moves the date answers too (by -2.6 to +2.1 points on the seven date forms in our fits of it, the
tomorrow/yesterday puzzles included), so the pairs that correct them are drawn from the model they correct: A's own
answers, after A is fitted.

### 1.4 The hold has to be strong

A first rehearsal held the other kinds with 480 items (about 100 maths problems kept) and lost 2.6 points of practice
maths after A and 4.5 points on one instruction set after A + B. With the hold below (840 items, 360 of them maths,
and a KL anchor on 600 of its answers in both fits) the costs fell within their errors (section 2).

## 2. The two fits, and what the rehearsal measured

- **A.** `wsp.fit` sft, `--window 1024` (only the first 1,024 tokens of each answer credited: the opening, where the
  reasoning takes its course), `--params units --units 128`, `--kl 10 --anchor-n 600` on the hold, `--max-len 16000`,
  one epoch, two answers a puzzle, four seeds averaged. Rows: the champion's right answers to 480 arguments (four
  forms; the "somebody" form is never fitted, it stays a test), 480 orderings of five and seven objects (four forms)
  and 360 more of seven objects (the same four forms), about 2,500 rows.
- **B.** `wsp.fit` pairs, `--window 2048 --beta 0.1 --nll 1.0`, `--params units --units 128`, `--kl 10 --anchor-n 600`,
  `--max-len 16000`, one epoch, two pairs a puzzle, four seeds, started from A. From A's four answers to each of
  1,020 date puzzles (600 of the toolkit's form and dwide's forms, 420 of the seven story forms; `derive/rows.py
  pairs`): day pairs (a "Tomorrow is" / "Yesterday was" puzzle: right against one or two days off), counter-pairs (a puzzle whose stated date is today or is worked out: right against any wrong option, so
  that the preference is "count from today" and not "move off the stated date"), letter pairs (the same answer with
  the boxed date set to its letter, credited on the box alone). The rehearsal had 96 day pairs, 158 counter-pairs
  and 31 letter pairs on 220 puzzles.
- **The hold** (both fits): the parent's own right answers to 840 practice items, two answers each: 10 of each
  toolkit puzzle kind but the three A changes, mmlupro 60, mmlucf 20, musr 20, ifsynth 80, tuluif 80, gsm8k 60 and
  maths 360 (a maths answer only up to 12,000 tokens, so that it fits the fit's `--max-len`): about 1,280 rows.
  (The rehearsal drew this hold in two parts, 480 items and then 360 more of the same sources; every set it read
  is `puzzles.py`'s.)
- B leaves alone every unit A rewrote (the fit skips the start chain's units), so the two layers merge into one edit
  on the parent (`derive/merge.py`). The rehearsal's merged edit built to the same model digest as the two layers
  stacked, its payload was 5,616,530 bytes (limit 8,388,608), and the admission check (`axonry-check`) passed it.

The rehearsal's readouts (the parent's answers as the base, the same items and seeds for every model; "—" not read):

| Practice check (items x answers) | parent | A | A + B |
|---|---|---|---|
| formal fallacies, five forms (150 x 2) | 91.7 | 98.7 (+7.0 ± 2.1) | — |
| ... a premise about "somebody" (never fitted) / the toolkit's form | 71.7 / 100.0 | 100.0 / 93.3 | — |
| orderings, eight forms (200 x 2) | 88.5 | 95.2 (+6.8 ± 2.0) | — |
| orderings of seven objects, four forms (200 x 2; the champion 94.2) | 86.2 | 96.2 (+10.0 ± 2.2) | 93.8 (+7.5 ± 2.3) |
| dates, seven forms and tomorrow/yesterday (310 x 2) | 89.4 | — | 94.5 (+5.2 ± 1.5) |
| ... tomorrow/yesterday (100 x 2) | 78.0 | — | 90.5 (+12.5 ± 3.6) |
| dates, the seven story forms (210 x 2) | 87.4 | 86.9 (-0.5 ± 1.8) | 88.3 (+1.0 ± 1.7) |
| ... "the day before yesterday was", "tomorrow will be" and the like (30 x 2) | 75.0 | 78.3 | 85.0 (+10.0 ± 5.0) |
| the toolkit's puzzle set, 19 kinds (304 x 2) | 97.2 | 96.1 (-1.2 ± 0.9) | 97.5 (+0.3 ± 1.0) |
| mmlupro, ifsynth, tuluif, gsm8k (400 x 2) | 87.6 | — | 87.4 (-0.2 ± 0.9) |
| practice maths (200 x 4) | 90.1 | — | 90.1 (+0.0 ± 0.8) |

The one cost on a fitted kind is the toolkit's own form of formal fallacies, where the parent's working is complete:
the revert gives back its 100 for the champion's level on that form (93 to 96), for +28 on the form it does not cover
and +2 to +7 on the other wider ones. On the story date forms B adds little to A (88.3 against 86.9: their errors
are misreadings more than slips), while it lifts the tomorrow/yesterday puzzles by 12 points. The gate (step 9) is on
the last two rows.

## 3. Setup (about 20 minutes)

In the sandbox (`/workspace/work` is yours; copy `submission/derive/` there; the toolkit is on `PYTHONPATH`):

```bash
W=/workspace/work; cd $W
export AXONRY_BASE_DIR=<base_path from task.json> DISTILL_PROFILE=qwen35-2b-think
P=0009605689-0025; C=<the champion's id from task.json "starts">     # both are complete in the bundle: copy them here
CASES=$(python -c 'from wsp.common import CASES; print(CASES)')
python derive/build.py --edit $P/edit/edit.json --base $AXONRY_BASE_DIR --out models/start --accept-rounding
python derive/build.py --edit $C/edit/edit.json --base $AXONRY_BASE_DIR --out models/champion --accept-rounding
python derive/puzzles.py sets          # all item sets, about a minute
mkdir -p ans rows
```

`derive/build.py` is the toolkit's own build (`wsp.edits.build`) with each archive opened once; `derive/distill.py`
wraps `wsp.fit` (prepare a case from rows, fit one seed per GPU, average, build) and registers the run's own items
with the toolkit for the fit. `derive/genx.py` samples with the toolkit's own generator (`wsp.gen`), one worker per
free GPU, each writing its share as soon as its engine has it and leaving without the engine's teardown (in the
rehearsal that teardown twice failed to end after every answer was in, which would hold a run forever); it writes
`OUT.done.json` last. Run every GPU step in the background and keep PROGRESS.md current (60-minute jobs).

## 4. Steps (times for four RTX 4090, from the rehearsals; about 5 hours of GPU time in all)

Keep to this order and to the time rule at the end: A is uploaded as soon as it is checked, so a run that runs short
still delivers.

1. **The champion's answers** to `sets/revert_fit.jsonl`, two each (about 60 min):
   `python derive/genx.py --items sets/revert_fit.jsonl --model models/champion --out ans/champ_fit.jsonl.gz --n 2`
2. **The parent's answers** to `sets/hold.jsonl`, two each (18 min):
   `python derive/genx.py --items sets/hold.jsonl --model models/start --out ans/start_hold.jsonl.gz --n 2`,
   and to the checks it is read against, one answer each but `check_maths` two (about 25 min together):
   `check_ld7`, `check_puzzles`, `check_dates`, `check_dates2`, `check_other`, `check_maths`, each to
   `ans/start_<set>.jsonl.gz`. Never fit on a check.
3. **Rows** (seconds): `python derive/rows.py revert ans/champ_fit.jsonl.gz rows/revert.jsonl.gz` (about 2,500 rows)
   and `python derive/rows.py hold ans/start_hold.jsonl.gz rows/hold.jsonl.gz` (about 1,280).
4. **Fit A** (about 30 min with its build):
   `python derive/distill.py prepare --case rv --parent $P/edit/edit.json --plain fit=rows/revert.jsonl.gz --items sets/revert_fit.jsonl --keep rows/hold.jsonl.gz --keep-sources bbhsynth mmlupro mmlucf musr ifsynth tuluif gsm8k math`
   then `python derive/distill.py fit --case rv --name u --gpus 0,1,2,3 --runs base__fit -- --objective sft --window 1024 --params units --units 128 --kl 10 --anchor-n 600 --max-len 16000 --epochs 1 --per-problem 2`
   and `python derive/distill.py build --case rv --name u --out models/rv`.
5. **Check A** on `check_ld7`, two answers each (about 10 min), against the parent
   (`python derive/readout.py sets/check_ld7.jsonl ans/start_check_ld7.jsonl.gz ans/rv_check_ld7.jsonl.gz`). Expect
   the seven-object orderings up by 8 points or more. If so, upload A as the first result (step 10 with A's spec
   alone: `wsp.upload rv u`).
6. **A's answers** to `sets/dates_pairs.jsonl`, four each (about 60 min), then the pairs:
   `python derive/genx.py --items sets/dates_pairs.jsonl --model models/rv --out ans/rv_dates_pairs.jsonl.gz --n 4`
   and `python derive/rows.py pairs ans/rv_dates_pairs.jsonl.gz sets/dates_pairs.jsonl rows/pairs.jsonl.gz`
   (expect about 90 day pairs, 150 counter-pairs and 25 or more letter pairs; fewer than 60 day pairs means A's date
   answers are unlike the rehearsal's: say so in the report).
7. **Fit B** on top of A (about 22 min):
   `python derive/distill.py prepare --case dt --parent $CASES/rv/edits/u.json --plain pq=rows/pairs.jsonl.gz --items sets/dates_pairs.jsonl --keep rows/hold.jsonl.gz --keep-sources bbhsynth mmlupro mmlucf musr ifsynth tuluif gsm8k math`
   then `python derive/distill.py fit --case dt --name r --gpus 0,1,2,3 --runs base__pq -- --objective pairs --window 2048 --beta 0.1 --nll 1.0 --params units --units 128 --kl 10 --anchor-n 600 --max-len 16000 --epochs 1 --per-problem 2`
   and `python derive/distill.py build --case dt --name r --out models/dt`.
8. **Check B** on `check_dates`, `check_dates2`, `check_puzzles` and `check_ld7`, two answers each, against the
   parent: expect the tomorrow/yesterday puzzles up by 10 points or more, the story forms not below the parent, the
   puzzle set level, the seven-object orderings up by 5 points or more.
9. **The gate**, on `check_maths` (four answers each) and `check_other` (two each) against the parent (steps 8 and 9
   take about 45 min together). Keep B only if practice maths is within 1.5 points of the parent and `check_other` is
   within its error, overall and on each of its four sets; otherwise A alone is the result (it is uploaded already).
10. **Merge and upload** (about 5 min):
    `python -m wsp.case init final --profile qwen35-2b-think --parent $P/edit/edit.json --dev 0 --holdout 0`,
    `python derive/merge.py $CASES/rv/edits/u.json $CASES/dt/edits/r.json $CASES/final/edits final`, and
    `python derive/build.py --edit $CASES/final/edits/final.json --base $AXONRY_BASE_DIR --out models/final --accept-rounding`
    (its digest is the one `models/dt` has); write the report (the checks' tables) to `report.md`, then
    `python -m wsp.upload final final --task task.json --report report.md --dry-run`,
    `axonry-check <the package's edit/ directory it prints> --task task.json --parent $P/edit`, and
    `python -m wsp.upload final final --task task.json --report report.md`.

**Time rule.** If fit B has not started 4 hours 15 minutes into the run, stop there: A, uploaded at step 5, is the
result. Steps 8 and 9 may read B with one answer each (`check_maths` two) when less than an hour is left; never
upload B unread.

## 5. What to expect

On practice, A + B: the four wider argument forms about 99% and the "somebody" form about 100, orderings of seven
objects about 94 (the parent 86), dates up about 5 points (tomorrow/yesterday about 12), the story date forms level
with the parent, the toolkit's puzzle set level, the other practice sets and maths level within a point. The payload
is about 5.6 MB, inside the limit.

## 6. Where it comes from

The written workings are the work of others: the writer of PR #156, which `0009603843-0016` (PR #194) ran on this
line, and the parent `0009605689-0025` (PR #198), which added kinds; the champion's answers are its own. Ours: finding
where two of the workings give way (the wider-form programs `ffwide.py`, `ldwide.py`), reverting just those kinds to the
champion's reasoning with opening-credited SFT and a strong hold, the date diagnosis (`dwide.py`, the reading of the
first sentence, the boxed letter), the day, counter and letter pairs on the reverted model's own answers, and stacking
the two layers on disjoint units.
