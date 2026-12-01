# The champion's own two outcomes on puzzles of every kind: its right answers preferred to its wrong ones on puzzles drawn in the run, each kind held where it is always right, read on unseen puzzles kind by kind before anything is delivered

## Credits, and what is ours
This entry names the champion `0009591920-0008` as its parent in `entry.json` and starts from its model, which stands
on `0009580621-0022` and that entry's chain: every layer of it, its written puzzle workings among them, is its
authors' work, not ours. Nothing of the start is derived or delivered again.
**The idea is published**: a preference between a model's own right and own wrong answers to puzzles drawn in the run
from the toolkit's own program, with its own right answers to such puzzles held beside the pairs, is the puzzle layer
of the finished entry `0009580086-0006` ("the model's own two outcomes, on math and on puzzles"), run again on
other starts by `0009588732-0007`, `0009580511-0012` and `0009584350-0013`. We use none of their files.
**The toolkit**: its puzzle program (`wsp.puzzles.generators()`), its fingerprints of practice and benchmark questions,
its fitter (`python -m wsp.fit run --objective pairs --window --anchor --layers`: the preference of one answer over
another against the start, with a KL term to the start on anchors; `wsp.fit spec`), its grader, the case commands and
the upload, all unchanged.
**The code in `derive/`** (`run.py`, `gen.py`, `family.py`, `loops.py`, `units.py`) is that of our own earlier entry
`0009599014-0016` (the same GitHub account): generation on all GPUs at once, the practice splits, the paired
readings, the packaging. `derive/kinds.py` is new and is this entry's method; `loops.py` and `units.py` are used by
no step below.
**Ours:**
1. the start it is fitted on, and the measurement that this start, which already writes a working for its puzzles,
   still answers puzzles of nine kinds right less than four times in five, and 797 of 2,850 puzzles both right and
   wrong (section "The problem");
2. the fit: every kind of the toolkit's program instead of a chosen nine, and the toolkit's own fitter (one gain per
   MLP unit and attention head, layers 4 to 21, the whole fitted change, four seeds averaged) instead of chosen
   neurons at a quarter of the change, with no maths pairs beside it;
3. **hold rows by kind**: twenty puzzles of every kind that the start answered right every time are held by the KL
   term, so that a kind it already answers well is kept where it is while its neighbours move;
4. **the screen by kind** before anything else is read: the edit answers puzzles of every kind that no fit saw, and
   it goes on to dev only if it gains over all of them and no single kind falls (`kinds.py read`);
5. what our lab measured of all this on practice problems, and what it tried and dropped ("What to expect").

## The problem
A small thinking model that holds a line's title after several puzzle layers still loses puzzles to the draw. Asked
the same puzzle four times, the start answers many of them both right and wrong, and unevenly by kind. On 150
puzzles of each kind drawn from the toolkit's program (none a practice or benchmark question), four answers each
with the profile's sampling and limit, it was right 60% of the time on counting objects and on shapes drawn by a
path, 65 to 71% on orderings of three, five and seven things, 72% on formal arguments, 74% on boolean expressions
and on word sorting, 78% on dates, and 85 to 100% on the ten other kinds; 797 of the 2,850 puzzles had both
outcomes. Its answers to these kinds are short workings in the form it was taught; a right and a wrong answer to one
puzzle are two such workings that part early.
Measure it first, in the run, on puzzles drawn in the run (never the benchmarks): the share right by kind, and the
puzzles answered both ways.

## What should happen instead, and how this method does it
**Prefer its own right answer where it has both.** For every pool puzzle the start answers both right and wrong,
its right answers are preferred to its wrong ones (at most two pairs a puzzle) on the first 2,048 tokens of the
answer: the toolkit's pairs objective against the start, on one gain per MLP unit and attention head in layers 4 to
21. Beside the pairs the fit holds, by a KL to the start, twenty always-right puzzles of every kind (the hold rows)
and 200 of the start's own right answers to practice problems of the seven other families (maths, word problems,
ten-option and cloze multiple choice, narrative questions, both request sets). Four fits with seeds of their own,
each on 80% of the puzzles, are averaged into one edit at the fitted change.
**Nothing is fitted where there is nothing to prefer**: a start that answers fewer than 100 pool puzzles both ways
gets no layer. **Nothing is delivered that was not read on answers**: the edit first answers 80 further puzzles of
every kind that no fit saw (the screen), then the dev problems of every family, each against the start's own
answers; it is delivered only if both readings pass (steps 5 and 6).

## Which model to start from
The task lists its published starts in `task.json` (`starts`, each with its role). Start from this entry's parent,
`0009591920-0008`: the pool, the pairs and every reading below are that model's own. Only if the line's champion is
built on the parent, start from the champion instead: the method measures whatever start it is given and fits only
what that start answers both ways. `python submission/derive/run.py start` (next to `task.json`) prints that choice,
and the chain takes it by itself. Copy the start to the sandbox under its id (`<id>/edit/`, next to `task.json`).

## Steps
All steps are commands of `derive/kinds.py` and `derive/run.py` (`-h` lists them). Work in the sandbox under
`/workspace/work` with the bundle's `task.json` and `submission/` there. Run long jobs detached and follow
`$WSP_WORK/wrapup/LOG.txt`, where every command writes what it prints; if a generation job is stopped, check with
`nvidia-smi` that nothing still holds the GPUs before starting the next.

**Steps 1 to 7 as one job.** `nohup python submission/derive/kinds.py chain --task task.json --deliver > chain.log 2>&1 &`
runs them in the order below with no wait between them. Each step writes `chain: ...` lines with its time into
LOG.txt; the line `CHAIN DONE: deliver P_d1 ...` names the edit, or `CHAIN DONE: nothing to deliver: ...` says which
reading stopped it. With `--deliver` the chain then assembles the report as measured, packages the edit, runs the
admission check and uploads by itself (a last line `chain: delivery by the chain itself: ...` says whether it did), so
that a passing edit is uploaded even if nobody returns to the job; step 8 replaces that upload with the completed
report. A step whose output exists is not run again, so after a stop start the chain again. By hand:

1. **Splits and starting model.** `run.py setup --task task.json [--parent <id>/edit/edit.json]` builds the starting
   model and splits the practice problems of every family, by problem, into `fit`, `dev` and `holdout`;
   `kinds.py place` puts the same model where the toolkit's fitter looks for it.
2. **The start's own answers to practice problems.** `run.py traces --split fit --n 1 --gpus 0,1,2,3` (the anchors)
   and `run.py traces --split dev --n 1 --gpus 0,1,2,3` (the draw the edit is compared with in step 6).
3. **The puzzles and the start's answers to them.** `kinds.py pool --pool 150 --screen 80` draws 230 puzzles of every
   kind from the toolkit's program with this entry's seed, drops any whose fingerprint is a practice or benchmark
   question, and keeps the first 80 of a kind as the screen and the next 150 as the pool. `run.py traces --split
   puzpool --n 4 --gpus 0,1,2,3` and `run.py traces --split puzscreen --n 2 --gpus 0,1,2,3`: the start's answers.
   `kinds.py rows --hold 20 --anchors 200` writes the hold rows and the anchors and prints, by kind, the share right,
   the puzzles answered both ways and the pairs. Fewer than 100 pairs: stop, there is nothing to deliver.
4. **The fit.** `kinds.py fit --name P --runs parent__puzpool parent__puzhold parent__fit.anch --anchor gsm8k math
   mmlupro mmlucf musr ifsynth tuluif bbhhold --anchor-n <hold rows + anchors> --passes 1 --gpus 0,1,2,3`: one fit a
   GPU (pairs objective, window 2048, layers 4-21, 80% of the puzzles, learning rate 0.002, one pass), then their
   mean at the fitted change as `P_d1`, built.
5. **The screen.** `run.py traces --model P_d1 --split puzscreen --n 2 --gpus 0,1,2,3`, then `kinds.py read --name
   P_d1`: the edit against the start on the same unseen puzzles, paired by puzzle, by kind. It passes if all puzzles
   together gain at least 2 points and more than twice the standard error, and no kind is down by 5 points or more
   beyond twice its standard error. If it fails, nothing is delivered.
6. **Dev.** `run.py traces --model P_d1 --split dev --n 1 --gpus 0,1,2,3`, then `kinds.py check --name P_d1`: paired
   by problem with the start's dev answers; it passes if no family is worse than the start by more than twice its
   standard error. If it fails, nothing is delivered.
7. **Report and deliver.** `kinds.py report --name P_d1` assembles `$WSP_WORK/wrapup/REPORT.md` (the pool by kind,
   the fits' rows, the screen by kind, dev by family, the job's last line); `run.py deliver --name P_d1 --task
   task.json` packages the edit by the upload protocol, runs `axonry-check` on the package and uploads only if it
   passes.
8. **Complete the report.** Add in your own words what was targeted, the start and why, what the pool showed and
   anything that deviated from the method, and deliver again (step 7's second command): the later upload replaces the
   earlier one. Choose nothing on the holdout; if time allows, `run.py traces --model P_d1 --split holdout --n 2` may
   be reported whatever it shows.
9. **End.** The method is complete when the edit has passed both readings and been uploaded, or when a reading has
   stopped it, or when the next step could not finish before the deadline's last 40 minutes. Then end the run with
   `axonry-done`.

## Time
On four RTX 4090s with this start the whole chain took 86 minutes in our lab, and the package and the admission check
8 more: setup 5, the practice answers 10 and 8, the pool's answers 18, the screen's 6, the four fits side by side 23,
the edit on the screen 7 and on dev 8. The chain starts a step only if it can end before the deadline's last 40
minutes, which are for the report and the upload.

## What to expect
Our lab's practice readings, for orientation only; a run draws its own puzzles and its own answers.
- **The fit on unseen puzzles.** On three separate draws of puzzles (1,520 unseen puzzles each, two answers, paired
  with the start) this recipe read +5.9 ± 0.8, +6.9 ± 0.7 and +8.2 ± 0.8 points over all puzzles. The kinds that
  move are the ones answered both ways: orderings of three things +18 to +28, shapes +21 to +25, orderings of five
  +10 to +22, of seven +7 to +21, boolean expressions +10 to +16, counting objects +8 to +33; the kinds the start
  always answers right stay where they are.
- **Hold rows.** Without them the same pairs gained as much over all puzzles (+6.4 ± 0.7 on each of two draws), but
  one kind fell in each (walks -5.0 ± 2.5; formal arguments -3.8 ± 3.5); with them no kind was down by more than
  2.5 points in any of the three draws.
- **The other families**, on the holdout problems (150 a family, four answers, against the start's own answers): the
  puzzles +6.2 ± 1.8, the two request sets together +2.8 ± 0.9, maths and word problems together -0.1 ± 1.1, nothing
  worse beyond twice its standard error. On 1,700 further practice problems of competition maths that no fit, split
  or anchor holds, two such edits read +0.7 ± 0.6 and +0.1 ± 0.6: the layer costs maths nothing.
- **What we tried and dropped.** A larger pool: on one draw, fits on 300 and on 600 pool puzzles a kind read +7.3
  and +7.8 on the unseen puzzles where the fit on 150 read +8.2 (300 against 150 by puzzle: -0.9 ± 0.6); twice and
  four times the pairs add nothing, and 150 a kind is kept. Three passes instead of one: +1.1 on one draw and -1.0
  on another against one pass on the same puzzles; one pass is kept. Six hundred more request anchors: the requests
  read no higher (+1.4 ± 0.9 with them, +2.0 ± 0.9 with no request anchor at all) and the puzzles no better. Five
  hundred more maths anchors: maths unchanged (-0.3 ± 0.7 against the recipe on 1,700 unseen problems), the puzzles
  a point lower. Pairs of the start's right and wrong answers to 1,000 further maths problems beside the puzzle
  pairs: about +1.3 ± 0.5 on 2,000 unseen competition-maths problems, +0.6 ± 0.6 on unseen word problems; left out.
Expect the gain confirmed in a run to be smaller than any single reading.
