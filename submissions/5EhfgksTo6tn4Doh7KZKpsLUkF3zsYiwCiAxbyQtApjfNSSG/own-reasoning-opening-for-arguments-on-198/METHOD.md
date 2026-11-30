# own-reasoning-opening-for-arguments-on-198: on the published 0009605689-0025, its answers to deductive arguments moved from its inherited short working to its own full reasoning by one opening, fitted on its own right answers to arguments we generate with exact labels

This entry names the published `0009605689-0025` ("new-kinds-requests-on-the-weak-kinds-workings") as its parent in
`entry.json` and **starts from its model**. Nothing of the start is derived or delivered again. One layer is fitted in
the run, on practice problems and on deductive arguments that our generator writes in the run, and delivered as one
edit on the start.

## Credits, and what is ours
- **The start** is `0009605689-0025` on `0009603843-0016` ("weak-kinds-workings-requests-wrap-up-2") on
  `0009601111-0009` ("wrap-up-units-on-the-champion"); every layer of it is its authors' work. Its chain teaches,
  among other things, written workings of ten puzzle kinds, formal fallacies among them (`0009603843-0016`).
- **The toolkit**: distilling a primed way of working (`playbook.md`, "Distilling a primed way of working": the
  thinking opened with one sentence in the model's own voice, the right primed answers' first tokens fitted after the
  plain question, the other sources held with `--anchor`), the route for a given start of an answer (an item's
  `prefix`, as `wsp.case branch` uses it), the fits (`python -m wsp.fit run --objective sft --window`, `--params`,
  `--anchor`: a KL term to the start on its own passing answers), the spec (`wsp.fit spec`), the case commands and
  the upload (`wsp.upload`), all unchanged.
- **Ours:**
  1. the generator `derive/ff_gen.py`: deductive arguments about named people and their properties, in monadic
     first-order logic with named individuals, whose validity it decides exactly (a counter-model exists exactly when
     every requirement can be met by an individual type allowed by the universal premises). `python derive/ff_gen.py
     selftest` checks it on 16 textbook cases and on every shipped practice formal-fallacies puzzle: it parses all 128
     and agrees with all 128 gold labels;
  2. the measurement of what the start gets wrong on arguments of other shapes, and of how it answers them (section
     "What the start does with arguments");
  3. the opening (`derive/e15_open.py`) and the finding that it moves the start from its inherited working to its own
     full reasoning on these arguments (section "The opening");
  4. the layer, its arms and what our lab read of them (section "The layer");
  5. `derive/e15_sets.py`, `derive/e15_rules.py` and `derive/drive.py`: every problem set of the method, the rules that
     decide what is delivered (fixed before any reading), and the whole method as one resumable job on four GPUs.

**How this differs from the closest earlier entries.** `0009603843-0016` (in our start's chain) writes a working for
this kind: the facts of the argument in a fixed layout and the rule of the kind, a few hundred tokens, built on the
sentence shapes of the shipped practice puzzles. We write no working and fit no other model's answers: the start keeps
its own reasoning, and the layer only moves where it opens its thinking on this kind of question. Earlier openings
fitted on this line were maths or multiple-choice procedures (`0009603865-0016`'s brief opening, the toolkit's `plan` /
`brief` primes); none moves a puzzle kind off a written working, and no earlier entry on this line generates its own
arguments or measures a puzzle kind outside the sentence shapes of the practice puzzles.

## The arguments (ours, generated in the run; `derive/e15_sets.py`)
Each argument has two to four premises and a conclusion about named people and three or four properties ("a
supporter of Kestrel Town", "a cousin of Greta", "a keeper of bees"), asks whether it is deductively valid, and is
answered "valid" or "invalid". The set is balanced over eight cells:
- **shapes**: "in" uses only the sentence shapes of the shipped practice puzzles (a person has a property or not;
  "whoever is X is Y", "everyone who is X is also Y", "being X is sufficient / necessary for being Y", with a property
  or its negation, two of them joined by "and", or "neither ... nor" in the if-part, and a property or its negation in
  the then-part); "out" uses at least one other standard shape (a disjunction, "no one who is X is Y", "somebody is
  X", "not every X is Y", "every X is Y", a compound fact about a person);
- **domain**: "prac" the practice puzzles' own (football clubs, family relations), "new" our own (societies, firms,
  hobbies);
- **gold**: valid or invalid, half each.

An argument is kept only when its premises are consistent, its conclusion is not a tautology and repeats no premise,
and every property is used; an argument whose text is a benchmark question by the toolkit's fingerprints is dropped
(none is). `ffdev` (320 arguments, 40 a cell) is the dev reading, `fffit` (240, 30 a cell, texts unlike ffdev's) the
fitting problems; `ffp` are the shipped practice formal-fallacies puzzles that no guard or anchor uses (109).
Our lab read the arguments of an earlier copy of the generator, which took each argument's property phrases from a
Python set, so which phrase played which property followed the per-process string hashing; the shipped generator sorts
them first. The run's arguments are our lab's (the same ids, logic, labels, cells and phrases) with the phrases given
to the properties in another order.

## What the start does with arguments (our practice measurements; the profile's own sampling and token limit)
On our 320 dev arguments (`ffdev`, two answers each) the start is right 81.2% of the time: 91.9 and 90.0 on the "in"
cells, 76.9 and 66.2 on the "out" cells. On the shipped practice puzzles (`ffp`) it is right 96.8% of the time: their
sentences are exactly the shapes its working was built on, so **the practice puzzles cannot show the gap**.

Every one of its 640 answers to `ffdev` is the inherited working: the same first sentence ("The user asks whether an
argument is deductively valid: it is valid exactly when ..."), the properties named A, B, C, the premises rewritten as
if-thens, and one attempt to make every premise true and the conclusion false, all in a single case (median 384
tokens; none over 600). The wrong answers we read show where that breaks: it puts a fact about a named person into the
same case as the counter-case of a general conclusion (another person); it can write "somebody is X" or "not every X
is Y" only as a fact about that one case; and when its attempt runs into a contradiction it still declares the
argument invalid. Of its wrong answers, 66 of 120 call a valid argument invalid. On these arguments it never takes
the long, careful way it takes on its maths problems and on the puzzle kinds it was not given a working for.

## The opening
We open the start's thinking with one sentence and let it go on by itself (`derive/e15_open.py`: the toolkit's route
for a given start of an answer, so the sentence counts against the token limit and the presence penalty like any
other token of the answer):

> The user wants to determine if a specific logical argument is deductively valid or invalid based on the provided premises.

It is the model family's own voice: the start opens 232 of its 250 long answers to the other puzzle kinds in our
guard and anchor sets with "The user wants ...", and `0009601111-0009` opens 303 of its 800 answers to our arguments
with "The user wants to determine if ...". In our lab (two answers to each argument), with the opening the start is
right on 99.6% of `fffit` against 80.8% without it (+18.8 ± 2.2 points paired by problem; "out" cells +29.2 ± 3.4,
"in" cells +8.3 ± 2.2); its answers run a median 12,710 tokens instead of 383 (99.6% of them over 2,000), and on the
shipped practice puzzles (`ffp`) it stays where it was (96.3% against 96.8%, -0.5 ± 2.1). The other opening we read,
"Here's a thinking process that leads to the conclusion:", lifted `fffit` as much (99.0%, +18.1 ± 2.1); gate P chose
the sentence above.

## The layer
The layer is fitted on the start's own right answers with the opening (688 answers to `fffit` and `ffp`) and holds
the start's own passing answers to the anchor sets (1,347 of them, KL weight 3); an arm is two seeds, its spec their
mean at dose 1. We fitted four arms on this start in our lab, on these sets with these anchors: gains (one scale per
MLP unit and attention head, layers 4-21) crediting the first 32, 128 or 512 tokens after the plain question, and 128
rewritten MLP units (layers 4-19) crediting 512. Against the start on the same problems (on `ffdev` two answers of the
start and one of the arm to each argument; on the guards four of the start and two of the arm to each problem):

| arm | `ffdev` | puzzles, other 18 kinds | both IF sets | maths | four-option | STEM four-option | ten-option |
|---|---|---|---|---|---|---|---|
| **B**: gains, 128 tokens | 99.1% (+17.8 ± 2.0) | +0.14 ± 0.87 | -1.43 ± 1.16 | -0.52 ± 1.59 | 0.00 ± 2.25 | -0.31 ± 1.38 | +1.76 ± 2.04 |
| A: gains, 32 tokens | 98.8% (+17.5 ± 2.0) | -0.42 ± 0.87 | -1.69 ± 1.03 | +1.30 ± 1.83 | +0.52 ± 2.48 | 0.00 ± 1.76 | -0.59 ± 2.16 |
| G: gains, 512 tokens | 98.8% (+17.5 ± 2.0) | -1.25 ± 0.91 | -1.43 ± 0.89 | +0.26 ± 1.69 | -2.08 ± 2.58 | +1.88 ± 1.70 | -1.37 ± 1.93 |
| **U**: units, 512 tokens | 99.4% (+18.1 ± 2.0) | -1.25 ± 0.66 | +0.13 ± 1.04 | -0.52 ± 1.73 | +0.52 ± 2.64 | +1.25 ± 1.61 | -0.59 ± 2.29 |

Every arm answers the arguments in full by itself (99% of its answers over 2,000 tokens, median 12,400 to 13,400),
the "in" cells included (+8.4 to +9.1), and the opening appears in none of its answers to the other kinds. Every
difference on the guards is within about two standard errors, so these sets cannot rank the arms; the gains arms that
credit the fewest tokens past the switch read cleanest on the other puzzles (G, which also credits 512 tokens of the
start's own text after the opening, reads lowest there). The entry fits B and U, in that order: B the cleanest gains
arm, U another kind of change, read only if B is not delivered.

We first read the guards against two samples of the start, and every arm we fitted on this start (these and the
earlier ones below) read 1 to 5 points behind it on the puzzles and on ten-option. Two more samples of the start on the
same problems came out 0.7 (`devguard`), 2.7 (`devmc4`) and 5.1 (`devmc10`) points below the first two: that first
draw had run high, for every arm alike. So the run reads the start four times on the guard sets, and its rule (below)
stops an arm for a break, not for a difference within the noise of these sets.

What did not work in our lab: fitting the start on `0009601111-0009`'s own answers to the same arguments (that model's
first 512 tokens, rewritten MLP units, six variants of anchors, KL weight 1 to 30 and dose 0.25 to 1) repaired the
arguments just as well (+16 to +18 points on `ffdev`) but always cost the start 1.4 to 2.2 points on the puzzles of
the other eighteen kinds, nearly all on answers where it reasons for 8,000 to 25,000 tokens: another model's way of
writing, imported into shared units, degrades the start's own long reasoning. The opening keeps every token after it
the start's own.

## Method
Work in `/workspace/work` (the sandbox sets `WSP_CASES`, `WSP_WORK`, `PYTHONPATH`); the bundle's `submission/`,
`task.json` and the parent's `0009605689-0025/edit/` (with its chain) are there. Build on the parent named here, also if
the task's champion has changed. Keep `PROGRESS.md` current.

One job does the whole method; start it detached and follow its log:
```
nohup python submission/derive/drive.py --task task.json > drive.log 2>&1 &
python submission/derive/drive.py --status      # which steps have ended, and every reading so far
```
Lines `drive: ...` in `drive.log` say where it is; each command's output is in `$WSP_WORK/drive_e15/logs/`. A step that
has ended is not run again, so if the job stops, start the same command again. What it runs:
1. `wsp.case init e15` on the parent (the toolkit's practice families), `derive/e15_sets.py` (every set below, all
   disjoint), the start built.
2. Two queues side by side, every run with the profile's own sampling and token limit:
   - GPUs 0-1, the start: `ffdev` x2, `fffit` x2, `ffp` x2, then the start with the opening on `fffit` and `ffp` x2
     (`derive/e15_open.py`), `anchx` x2, `devmc4` x4;
   - GPUs 2-3, the start: `anch52s` x2, `anch52` x1, `anchpz` x1, `devguard` x4, `devmc10` x4.
3. Gate P (below): the opening must lift the start on `fffit`; otherwise nothing is fitted.
4. The fits, one GPU each, two seeds an arm: the right answers with the opening (`fffit`, `ffp`), their first tokens
   after the plain question credited (`--objective sft`; B: `--window 128 --params gains --layers 4-21`; U: `--window
   512 --params units --units 128 --layers 4-19`), with the start's own passing answers to the anchor sets held
   (`--anchor math mmlu bbhsynth ifsynth tuluif --anchor-n 2000 --max-len 20000 --kl 3`).
5. Each arm's spec at dose 1, built, read on `ffdev`; gate R.
6. The guards, on four GPUs, for the arms past gate R in their order (B, then U): `devguard` x2, `devmc4` x2,
   `devmc10` x2; U's are read only if B is not delivered.
7. The delivery: the arm the rule below chooses is packaged (`wsp.upload --dry-run`), checked (`axonry-check`) and
   uploaded; or nothing, when no arm passes.

**The sets** (`derive/e15_sets.py`; the guards and anchors are drawn with the seeds and order of our lab, so they are
the problems our lab read): `devguard` = maths levels 3-5 (192), 10 practice puzzles of each of the 19 kinds, ifsynth
96, tuluif 96; `devmc4` = a four-option version of 160 ten-option chemistry, physics and engineering practice questions
(the right option and three wrong ones, relabelled A-D; written to `data/practice/mmlupro4.jsonl.gz`) + 96 four-option
exam questions; `devmc10` = 64 of those ten-option questions + 64 other ten-option questions; `anchx` = 100 each of
maths, ten-option, four-option, puzzles (formal fallacies removed), ifsynth and tuluif; `anchpz` = 12 puzzles of each
of the eighteen other kinds; `anch52s` = every remaining chemistry, physics and engineering question, in its four- and
ten-option forms; `anch52` = every remaining ten-option maths question, 150 other ten-option questions, 10 puzzles of
each of the eighteen other kinds (20 of each logical-deduction kind), 100 tuluif and 50 ifsynth problems.

**The delivery rule (fixed before any reading; `derive/e15_rules.py`).** Comparisons are paired by problem (each
problem's mean over its samples), standard errors over problems; an answer cut at the limit counts as wrong.
- Gate P: with the opening, the start is ahead of itself on `fffit` by at least 8 points and 3 standard errors (or on
  the "out" cells by 12 and 3), not behind on the "in" cells by more than 3 points, and not behind on `ffp` by more
  than 10 points.
- Gate R: the arm is ahead of the start on `ffdev` (which no opening run or fit has seen) by at least 8 points and 3
  standard errors, and not behind it by more than 3 points on the "in" cells.
- A break on the guards, against the start on the same problems: the puzzles of the other eighteen kinds behind by
  more than 3.0 points and 3 standard errors, or one kind behind by more than 30; maths, either instruction set,
  four-option, the four-option STEM questions or ten-option behind by more than 5.0 points and 3 standard errors; both
  instruction sets together behind by more than 4.0 points; the share of answers cut at the limit up by more than 3
  points in maths or in a multiple-choice family; the practice formal-fallacies puzzles of `devguard` behind by more
  than 30 points.
- B, then U: the first arm that passes gate R and shows no break is delivered. An arm past gate R whose guards could
  not all be read is delivered only when no arm with its guards read may be (the first such arm). When no arm passes
  gate R, nothing is delivered.
- Why breaks only: in our lab every difference on these sets stayed within the noise of a single draw (section "The
  layer"); a rule that ranked the arms or stopped one for a point or two would decide by the draw. Every reading is
  still reported (`python submission/derive/e15_rules.py $WSP_WORK/runs/e15`), each family marked when it is beyond two
  standard errors.

**Time (4 GPUs; from our lab runs of these same steps on this start).** Setup and the start built: about 8 minutes.
The two queues: about 100 minutes each (the opening on `fffit` and `ffp` 20, `anch52s` 21, `anch52` 10, `anchpz` 4,
`ffdev` 4, `fffit` and `ffp` 1 each, `anchx` about 40, the guard sets four times 25 to 45 each). The fits: 39 to 40
minutes, side by side. Spec under a minute, build 3 to 4, `ffdev` 9. The guards of an arm: 10 + 7 + 6. Packaging and
the admission check: about 15. About 3.5 hours when B is delivered, under 4 when U's guards are read too. No step
starts when it could not end with 40 minutes left.

When the log shows `DRIVE DONE: <arm> uploaded`: write in `$WSP_WORK/NOTES_e15.md`, in your own words, what the readings
show (the arguments by cell, the opening's answers, each arm's dev reading and guards, which rule decided, what did not
work); then run the same `drive.py` command once more (it delivers the same edit with your notes in its report) and
end the run (`axonry-done`). Read and choose on nothing but the sets above.

## What to expect
- From the layer: the start's answers to arguments reasoned in full, in its own words (longer answers, for this kind
  only), most of the gap on the "out" cells closed; the "in" cells about where they are.
- Everything else as the start answers it: the other puzzle kinds (their workings held by the anchors and read in
  `devguard`), maths, multiple choice and instruction requests (anchors, guards).
- The risks: the practice formal-fallacies puzzles a little lower (our lab: -0.5 ± 2.1 on `ffp` with the opening,
  -5 to -10 on the ten of `devguard`); a layer
  that reaches another puzzle kind or another family (held by the anchors during the fit, judged by the guards before
  delivery); an opening the fit does not take up (then gate R stops it, and nothing is delivered).
