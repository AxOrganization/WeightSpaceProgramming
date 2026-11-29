# On a finished entry that holds requests well: maths decided inside the thinking, the right course preferred, every other kind of task held

## Credits
This entry builds on the finished entry `0009605689-0025` (`entry.json`: parent), which stands on `0009603843-0016`,
the champion `0009601111-0009` and `0009598520-0002`: the run starts from that model, and every layer of it is its
authors' work, not ours.
**Continuations of one start from points inside the thinking**, the ones that end right preferred to the ones that end
wrong on the tokens right after the start, are the published method of the finished entries `0009568722-0012`,
`0009568726-0005` and `0009568831-0002` ("early-decision credit"), as the toolkit's playbook describes it ("Early
decisions inside the thinking"; `wsp.fit --objective pairs --window`). We fit it with the toolkit's fitter.
**The code in `derive/`** (`run.py`, `gen.py`, `family.py`, `loops.py`, `units.py`) is that of our own earlier entry
`0009599014-0016` ("finish-the-thought", the same GitHub account), which the champion `0009601111-0009` carries in its
`derive/wrapup/` and credits to that entry: generation on all GPUs at once, the model-family details, the practice
splits, the paired checks of step 6 and the chain. To `run.py` this entry adds the continuations inside the thinking
(`tbranches`), the maths pool, the choice of start and the switches that leave out the rest; it fits no units
(`units.py` is not used by any step below) and does not self-distil.
What this entry adds to that code is ours: the start it is added to, the diagnosis that decides where the start gets the layer
(maths problems it solves in some samples and not in others, cut where the course is decided), the pool kept apart
from every other split for it, the anchors that hold every other kind of task (multiple choice, puzzles, requests) at
the start's own right answers while it is fitted, and the order of steps and checks below. This entry neither self-distils nor closes the thinking: the start's own chain already learnt from its
own right answers and has its own ways of ending a thinking, and doing either again is not this entry's idea.
Everything is derived in the run from the start's own answers to the toolkit's practice problems.

## The problem
A small thinking model that already holds a line's title still solves many problems in one sample and fails them in
the next. In maths the two traces part somewhere inside the thinking: cut a trace at a quarter or half of its thinking
and let the model go on from there several times, and some continuations end right and others wrong. The decision is
made in the tokens right after the cut, long before the answer: the model commits to a line of reasoning early and
keeps to it.
Measure it first, on the toolkit's practice problems (never the benchmarks): accuracy and the share right in one of
two, by family; then, for every cut point, how often its continuations end right.

## What should happen instead, and how this method does it
**Take the right course where it is decided.** For every maths problem (competition maths and word problems) the
start gets wrong at least once, its answers are cut at the last line end before a quarter and before half of their
thinking, and continued four times each with the rest of the budget. Where the continuations of one cut point end
right and wrong alike, the right ones are preferred to the wrong ones on the 2,048 tokens right after the cut (a DPO
term against the start plus the next-token loss of the right one; gains of MLP units and attention heads in layers 4
to 21), with every other kind of task (multiple choice, puzzles, requests) held by a KL to the start's own right
answers. The problems come from fit and from a pool of further maths problems. The layer is fitted only where its data exist (at
least 30 cut points whose continuations end both ways), checked on real answers to dev problems against the start
before anything is uploaded, and delivered when it passes (step 6), or as a last resort when it fails only a check on
how answers end (step 7).

## Which model to start from
The task lists its published starts in `task.json` (`starts`, each with its role). Start from this entry's parent,
`0009605689-0025`: its layers already hold instruction requests and the puzzles it was taught, and this entry adds a
layer for reasoning that is decided inside the thinking, with those held. Only if the line's champion is built on the
parent, start from the champion instead: it has everything the parent has. `python submission/derive/run.py start`
(next to `task.json`) prints that choice, and the chain takes it by itself. Copy the start to the sandbox under its id
(`<id>/edit/`, next to `task.json`).

## Steps
All steps are commands of `derive/run.py` (`-h` lists them; the code of `0009599014-0016`, see Credits). It uses the
toolkit for prompts, seeds, sampling, grading, fitting, building and uploading, with generation on all GPUs at once
(`derive/gen.py`) and the model-family details (`derive/family.py`). Work in the sandbox under `/workspace/work` with the bundle's `task.json`
and `submission/` there. Run long jobs detached and follow `$WSP_WORK/wrapup/LOG.txt`, where every command writes what
it prints; if a generation job is stopped, check with `nvidia-smi` that nothing still holds the GPUs before starting
the next.

**Steps 1 to 7 as one job.** `nohup python submission/derive/run.py chain --task task.json --mathbranch > chain.log 2>&1 &`
runs them in the order below with no wait between them: it sets up from the start `run.py start` picks, takes the
plan from the time of step 2 and the time left (the Time section), and checks the layer as described. Each step writes
`chain: ...` lines with its time into LOG.txt; the last line, `CHAIN DONE: deliver <name> ...`, names the edit for
steps 8 to 10. A step whose output exists is not run again, so after a stop (or a step you ran by hand) start the
chain again. The steps below say what each part does and how to run it by hand.

1. **Splits and starting model.** `run.py setup --task task.json --mathpool 300 [--parent <id>/edit/edit.json]`
   builds the starting model and splits the practice problems of every family, by problem, into `fit` (100 a family,
   300 for math), `dev` (96 a family, 192 for math and for the two instruction families) and `holdout` (150 a
   family); `mathpool`, 300 further problems of each maths family.
2. **The model's own answers.** `run.py traces --split fit --gpus 0,1,2,3`: two answers per problem with the profile's
   sampling and full budget. Note how long this step takes: the plan scales from it.
3. **Diagnose**, and the layer's data, before the plan:
   - `run.py diagnose`: accuracy, cut shares, problems right in one sample of two, accuracy by depth of thinking.
   - `run.py traces --split mathpool --n 1 --gpus 0,1,2,3`, then `run.py tbranches --split fit` and `run.py tbranches
     --split mathpool` (cuts at a quarter and half of the thinking, four continuations each, on maths problems the
     start got wrong at least once): the share of cut points whose continuations end both ways, per family. The chain
     runs these only if the short plan still fits after them.
4. **The starting model on dev.** `run.py traces --split dev --gpus 0,1,2,3` (two answers a problem; one in the short
   plans): the draw the edit is compared with.
5. **The preference inside the thinking.** The chain writes `parent__fit.others` (the start's fit answers outside
   maths); then `run.py selfdistill --name TBP --objective pairs --runs parent__fit.tbranches
   parent__mathpool.tbranches parent__fit.others --anchor <every family but maths> --window 2048 --layers 4-21
   --doses 1 --gpus 0,1,2,3`: at most two pairs a cut point, one fit a GPU with its own seed, averaged.
6. **The layer on real answers.** `run.py evaluate --name TBP_d1 --split dev --rule any --gpus 0,1,2,3`: paired gain
   with its standard error, per family and overall, and `PASS` if the overall gain is positive, no family is worse
   than the start by more than twice its standard error and the instruction families together are not either; on a
   thinking start, no more answers may end inside the thinking than one in 250 or the start's own count, whichever is
   larger, and at most one in eight may close it twice.
7. **If it does not pass,** the chain's last line says whether the layer may still be uploaded as a last resort: it
   gains overall and no family is worse than the start by more than twice its standard error (it failed only a check
   on how answers end). Then deliver it, and say in the report which check it failed.
8. **Confirm once**, only if time allows: `run.py evaluate --name TBP_d1 --split holdout --rule any`. Choose nothing
   on the holdout; report it whatever it shows.
9. **Deliver.** `run.py report --name TBP_d1` assembles `$WSP_WORK/wrapup/REPORT.md` with every table measured; add in
   your own words what was targeted, the start and why, the diagnosis, what did not work, and the holdout if run.
   `run.py deliver --name TBP_d1 --task task.json` packages the edit by the upload protocol, runs `axonry-check` on the
   package and uploads only if it passes.
10. **End.** The method is complete when the edit has passed on dev and been uploaded, or when the next comparison
    could not finish before the deadline's last 40 minutes. Then end the run with `axonry-done`.

## Time
Every step is measured against step 2. On four RTX 4090s with this 2-billion-parameter start, step 2 took about 22
minutes; after it, diagnose under a minute, the maths pool's answers about 8, the continuations on fit about 15 and on
the maths pool about 12, the dev answers about 19, the layer's fits about 15 (one a GPU, side by side) and its build a
few minutes, its evaluation on dev about 22, the admission self-check about 6, the holdout about 20. The chain takes
the plan from the time of step 2 and the time left, less the last 40 minutes: the continuations run only if the short
plan still fits after them (they take about twice step 2). Keep the last 40 minutes for the report and the final
upload.

## What to expect
On this start the fit answers were right 89.8% of the time in competition maths, 92.0% in word problems, 98.5% in
the puzzles, 69.5% in ten-option multiple choice, 74.0% in the cloze multiple choice, 66.0% in the narrative questions
and 96.5% / 93.5% on the two request sets; nothing was cut at the limit. Of the maths cut points, 44% of 160 on fit
continued both ways in competition maths and 21% of 44 in word problems, with another 138 from the maths pool: about
90 pairs a fit. Measured once on the holdout (150 problems a family, four answers each) against the start, the layer
read +3.7 ± 1.5 in ten-option multiple choice and +2.0 ± 2.0 in the narrative questions, -0.2 in competition maths,
word problems and the puzzles each, -1.8 ± 1.8 in the cloze multiple choice, -0.3 ± 0.7 on the requests together;
+0.3 ± 0.5 overall. The same preference with the multiple-choice families continued as well read flat overall (+0.0 ±
0.4, ten-option multiple choice -0.8): so only maths is continued, and multiple choice is held. Expect the gain
confirmed in a run to be smaller than any single reading.
