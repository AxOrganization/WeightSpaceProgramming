# own-reasoning-openings-on-198-date-gate-on-direction: on the published 0009605689-0025, three openings in its own voice, fitted on its own right answers to puzzles we generate with exact answers, move its answers to deductive arguments and to five- and seven-object orderings from inherited short workings to its own full reasoning, and its answers to date questions to counting from today; the run's gate on the date opening reads its direction, since one reading of the gain our lab measured misses the earlier bar about one time in three

This entry names the published `0009605689-0025` ("new-kinds-requests-on-the-weak-kinds-workings") as its parent in
`entry.json` and **starts from its model**. Nothing of the start is derived or delivered again. One layer is fitted in
the run, on practice problems and on deductive arguments, ordering puzzles and date questions that our generators
write in the run, and delivered as one edit on the start.

## Credits, and what is ours
- **The start** is `0009605689-0025` on `0009603843-0016` ("weak-kinds-workings-requests-wrap-up-2") on
  `0009601111-0009` ("wrap-up-units-on-the-champion"); every layer of it is its authors' work. Its chain teaches,
  among other things, written workings of ten puzzle kinds, formal fallacies and the five- and seven-object orderings
  among them (`0009603843-0016`).
- **The toolkit**: distilling a primed way of working (`playbook.md`, "Distilling a primed way of working": the
  thinking opened with one sentence in the model's own voice, the right primed answers' first tokens fitted after the
  plain question, the other sources held with `--anchor`), the route for a given start of an answer (an item's
  `prefix`, as `wsp.case branch` uses it), the fits (`python -m wsp.fit run --objective sft --window`, `--params`,
  `--anchor`: a KL term to the start on its own passing answers), the spec (`wsp.fit spec`), the case commands and
  the upload (`wsp.upload`), all unchanged.
- **Our earlier entries.** `0009622756-0008` ("own-reasoning-opening-for-arguments-on-198"): the argument generator, the
  opening for the arguments, its arms and its delivery rule. `0009627721-0031`
  ("own-reasoning-openings-for-arguments-orderings-and-dates-on-198"), which carried those unchanged and added the
  orderings and the dates:
  1. the ordering generator `derive/ld_gen.py`: five or seven objects in a fixed order and clues that pin the order
     down; the answer is decided exactly by enumerating every order (at most 5,040) and a puzzle is kept only when
     exactly one order survives. `python derive/ld_gen.py selftest` re-decides every shipped practice ordering (three,
     five and seven objects) from its own sentences: 384 of 384, all agreeing with the gold answers;
  2. the date generator `derive/du_gen.py`: one stated fact pins down today's date and the question asks for a date at
     a given shift from today, computed with Python's calendar. `python derive/du_gen.py selftest` re-decides every
     shipped practice date puzzle from its sentences: 128 of 128, all agreeing with the gold answers;
  3. the measurement of what the start gets wrong on orderings with other clue shapes and on dates, and of how it
     answers them (section "What the start does");
  4. the openings for the orderings and for the dates, and the finding that they move the start to its own full
     reasoning on the orderings and to counting from today on the dates (section "The openings");
  5. the layer with the three openings, its arms and what our lab read of them (section "The layer");
  6. `derive/e18_sets.py`, `derive/e18_rules.py` and `derive/drive.py`: every problem set of the method, the rules that
     decide what is delivered (fixed before any reading), and the whole method as one resumable job on four GPUs.

  This entry carries all of it unchanged (its files renamed for this entry) but for one rule, gate PD, and how the job
  starts.
- **Ours, new here:** the reading of how often gate PD as `0009627721-0031` wrote it would stop the date opening in a
  run, and gate PD changed to ask whether the opening sets the start back instead of how far it lifts it (section
  "Gate PD"); and the job started once, in a session of its own, so that starting it again while it runs starts
  nothing, and a job started again after a stop waits for the steps the stopped one left running; and the job runs on
  a writable copy of the toolkit by itself when the sandbox's toolkit cannot be written (section "Method").

**How this differs from the closest earlier entries.** `0009603843-0016` (in our start's chain) writes a working for
each of these kinds: the facts in a fixed layout and the rule of the kind, a few hundred tokens, built on the sentence
and clue shapes of the shipped practice puzzles. We write no working and fit no other model's answers: the start keeps
its own reasoning, the way it already answers the three-object orderings it was given no working for, and the layer
only moves where it opens its thinking on these kinds of question. On the dates, which the start already answers in
full, the opening only names the step its reasoning skips (today's date first). From our earlier entry
`0009627721-0031` this entry differs in gate PD only. `0009629411-0006` changes the same three kinds on this start by
another procedure: it fits the first 1,024 tokens of `0009601111-0009`'s right answers to the arguments and the
orderings into rewritten MLP units of the start, then a preference between right and wrong date answers of the
result. This entry fits no other model's answers and no preference: the start's own right answers after one opening
sentence, as gains crediting their first 128 tokens.

## The arguments (ours, generated in the run; `derive/e18_sets.py`)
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
fitting problems; `ffp` are the shipped practice formal-fallacies puzzles that no guard or anchor uses (109). Our lab
read the arguments of an earlier copy of the generator, which took each argument's property phrases from a Python set,
so which phrase played which property followed the per-process string hashing; the shipped generator sorts them first.
The run's arguments are our lab's (the same ids, logic, labels, cells and phrases) with the phrases given to the
properties in another order.

## The orderings (ours, generated in the run; `derive/e18_sets.py`)
Each puzzle names five or seven objects in a fixed order ("On a shelf, there are seven books: ...") and clues about
their places; the options name every object at one position, and exactly one is true (the format of the shipped
practice puzzles). The set is balanced over eight cells:
- **shapes**: "in" uses only the clue shapes of the practice puzzles (an object's rank named from its nearer end: "the
  second from the left", "third-to-last", "the cheapest"; "X is before / after Y" in the scene's own words); "out" uses
  at least one other standard shape (a rank named from the farther end, "the fifth from the left" in a row of seven; a
  rank denied, "is not the leftmost"; "X is before both Y and Z"; "X comes somewhere between Y and Z"; and in scenes of
  places in a row also "immediately before / after", "next to each other" and "exactly k ... between");
- **scene**: "prac" the practice puzzles' five (golfers, books on a shelf, birds on a branch, vehicles, fruits), "new"
  five of our own;
- **objects**: five or seven.

Clue sets are minimal (no clue implied by the others, as in the practice puzzles) or carry one or two implied clues, in
random order. `lddev` (320 puzzles, 40 a cell, seed 302) is the dev reading, `ldfit` (240, 30 a cell, seed 301, texts
unlike lddev's) the fitting problems; `ldp` are the shipped practice five- and seven-object puzzles in no other set
(160). The generator's output does not depend on string hashing: the run's orderings are our lab's, text for text.

## The dates (ours, generated in the run; `derive/e18_sets.py`)
Each question states one fact that pins down today's date, asks for the date at a given shift from today (the practice
puzzles' nine: tomorrow, yesterday, one week ago from today, one week from today, 10 days ago, 24 hours later, one year
ago from today, a month ago, today) and lists six dates in MM/DD/YYYY, exactly one of them right; every question whose
stated date is not today lists the date the shift gives when it is counted from the stated date. The set is balanced
over four cells:
- **shapes**: "in" uses only the leads of the practice puzzles (today in MM/DD/YYYY or in words, yesterday was,
  tomorrow is, today in the day-first format with its note, a meeting postponed by one day to today); "out" uses other
  standard ways to pin today (the day before yesterday, the day after tomorrow, N days ago it was, in N days it will
  be, one week ago / from today, an appointment moved N days later to today, the first or last day of a month);
- **stated date**: today itself, or another day.

`dudev` (200 questions, 50 a cell, seed 402) is the dev reading, `dufit` (200, 50 a cell, seed 401, texts unlike
dudev's) the fitting problems; `dup` are the shipped practice date puzzles in no other set (91). The run's dates are
our lab's, text for text.

## What the start does (our practice measurements; the profile's own sampling and token limit)
**Arguments.** On our 320 dev arguments (`ffdev`, two answers each) the start is right 81.2% of the time: 91.9 and 90.0
on the "in" cells, 76.9 and 66.2 on the "out" cells. On the shipped practice puzzles (`ffp`) it is right 96.8% of the
time: their sentences are exactly the shapes its working was built on, so **the practice puzzles cannot show the gap**.
Every one of its 640 answers to `ffdev` is the inherited working: the same first sentence ("The user asks whether an
argument is deductively valid: it is valid exactly when ..."), the properties named A, B, C, the premises rewritten as
if-thens, and one attempt to make every premise true and the conclusion false, all in a single case (median 384
tokens; none over 600). The wrong answers we read show where that breaks: it puts a fact about a named person into the
same case as the counter-case of a general conclusion (another person); it can write "somebody is X" or "not every X
is Y" only as a fact about that one case; and when its attempt runs into a contradiction it still declares the
argument invalid. Of its wrong answers, 66 of 120 call a valid argument invalid.

**Orderings.** On our fitting orderings (`ldfit`, two answers each) the start is right 62.1% of the time: 95.0 and 84.2
on the "in" cells (five and seven objects), **31.7 and 37.5 on the "out" cells**; on our 320 dev orderings (`lddev`)
63.0%. On the shipped practice puzzles (`ldp`) it is right 94.4% (five objects 95.2, seven 93.5): again **the practice
puzzles cannot show the gap**. Its answers to the five- and seven-object kinds are the inherited working (every one of
its 72 answers to the seven-object practice puzzles of our guard and anchor sets opens "The user wants to know which
option is true for the fixed order of the 7 ..."; median 543 tokens on `ldfit`), while it answers the three-object kind,
which was given no working, in full: right on all of its 72 answers to those practice puzzles, median 5,455 tokens.

**Dates.** The start answers date questions in full (median 10,493 tokens on the practice date puzzles of our guard and
anchor sets) and is right on 90.3% of those answers. Five of its seven wrong answers count the asked shift from the
stated date instead of from today ("Yesterday was 02/14/1946. What is the date a month ago?": it answers 01/14/1946,
the month before yesterday, and writes that "'Yesterday' is the date" the question counts from); one reads the
day-first date as month-first, and one gives the date instead of the option's letter. On our fitting dates (`dufit`,
two answers each) the start is right 91.2% of the time: 98.0 when the stated date is today, **78.0 on the practice
leads whose stated date is another day** (yesterday was, tomorrow is, a postponed meeting) and 91.0 on the other leads
whose stated date is another day; on our dev dates (`dudev`) 90.0%; on the shipped practice puzzles (`dup`) 92.3%.

## The openings
We open the start's thinking with one sentence and let it go on by itself (`derive/e18_open.py`: the toolkit's route
for a given start of an answer, so the sentence counts against the token limit and the presence penalty like any
other token of the answer). For the arguments, as in our earlier entry:

> The user wants to determine if a specific logical argument is deductively valid or invalid based on the provided premises.

`0009601111-0009` opens 303 of its 800 answers to our arguments with "The user wants to determine if ...". In our lab
(two answers to each argument), with this opening the start is right on 99.6% of `fffit` against 80.8% without it
(+18.8 ± 2.2 points paired by problem; "out" cells +29.2 ± 3.4, "in" cells +8.3 ± 2.2); its answers run a median 12,710
tokens instead of 383, and on `ffp` it stays where it was (96.3% against 96.8%, -0.5 ± 2.1).

For the orderings:

> The user wants me to determine the order of the objects from the given statements and then find which option is true.

It is the start's own voice: its full answers to the three-object orderings open "The user wants me to identify which
statement is logically consistent with the provided text." or "The user wants me to solve a logic puzzle ...". In our
lab, with this opening the start is right on 90.4% of `ldfit` against 62.1% (+28.3 ± 2.7; "out" cells +47.9 ± 4.2,
"in" cells +8.8 ± 2.3); its answers run a median 15,724 tokens (none cut at the limit), and on `ldp` it is right on 97.5%
against 94.4% (+3.1 ± 1.9; five objects 98.8, seven 96.1). The start's own three-object sentence lifted `ldfit` as much
(90.0%, +27.9 ± 2.8); gate PL chose the sentence above.

For the dates:

> The user wants me to find a date. First I need to determine today's date from the given statement, and then count from today.

It is the start's own first words on these questions ("The user wants to find the date ..."), naming the step its
reasoning skips. In our lab, with this opening the start is right on 96.0% of `dufit` against 91.2% (+4.8 ± 1.7; the
practice leads whose stated date is another day 78.0 → 94.0, the other such leads 91.0 → 93.0, the questions whose
stated date is today +0.5 ± 1.3) and on 98.4% of `dup` against 92.3% (+6.0 ± 2.7): +5.2 ± 1.4 on the two together (291
questions), with answers no longer than before (median 7,201 tokens against 8,657). The other date opening we read
("The user wants to find a date relative to today, so first I will work out today's date from the given
information.") lifted them less (+4.2 ± 1.7 on `dufit`, +3.8 ± 2.4 on `dup`).

## The layer
The layer is fitted on the start's own right answers with the openings (in our lab 688 to `fffit` and `ffp`, 746 to
`ldfit` and `ldp`, 563 to `dufit` and `dup`) and holds the start's own passing answers to the
anchor sets, without the five- and seven-object and the date puzzles (about 1,250 of them; KL weight 3): gains (one
scale per MLP unit and attention head, layers 4-21) crediting the first 128 tokens after the plain question. An arm is
two seeds, its spec their mean at dose 1. Our lab read these arms on this start, on these sets (on `ffdev`, `lddev` and
`dudev` two answers of the start and one of the arm to each problem, three of E on `dudev`; on the guards four of the
start and two of the arm; "other kinds" are the puzzle kinds the arms of that lab do not repair):

| arm | `ffdev` | `lddev` | `dudev` | puzzles, the other kinds | both IF sets | maths | four-option | STEM four-option | ten-option |
|---|---|---|---|---|---|---|---|---|---|
| **E**: arguments, orderings and dates | 98.4% (+17.2 ± 2.0) | 90.0% (+27.0 ± 2.5) | 93.7% (+3.7 ± 1.7) | -0.67 ± 0.67 | -0.65 ± 1.00 | +2.08 ± 1.60 | +3.12 ± 2.35 | -1.56 ± 1.55 | +2.93 ± 2.18 |
| **C**: arguments and orderings | 98.8% (+17.5 ± 2.0) | 93.4% (+30.5 ± 2.5) | (not read) | -0.94 ± 0.80 | -1.95 ± 0.99 | +1.04 ± 1.65 | +1.56 ± 2.53 | -0.31 ± 1.42 | -0.59 ± 2.01 |
| **B**: the argument opening | 99.1% (+17.8 ± 2.0) | (not read) | (not read) | 0.00 ± 0.86 | -1.43 ± 1.16 | -0.52 ± 1.59 | 0.00 ± 2.25 | -0.31 ± 1.38 | +1.76 ± 2.04 |
| D: the date opening | 80.6% (-0.6 ± 2.0) | (not read) | 95.5% (+5.5 ± 1.8) | 0.00 ± 0.47 | -1.17 ± 0.89 | -0.52 ± 1.41 | +0.52 ± 2.13 | -3.12 ± 1.56 | -0.20 ± 1.85 |
| L: the ordering opening | 83.8% (+2.5 ± 1.8) | 91.9% (+28.9 ± 2.4) | (not read) | -0.94 ± 0.66 | -1.17 ± 0.77 | +1.04 ± 1.63 | +3.12 ± 2.46 | -2.50 ± 1.54 | +4.49 ± 1.81 |

E answers the arguments and the orderings as C does (on `lddev` 100.0 and 95.0 on the "in" cells, 93.8 and 71.2 on the
"out" cells) and counts the dates from today: on `dudev` the practice leads whose stated date is another day 78.0 →
90.0, the other such leads 87.0 → 92.7, the questions whose stated date is today 97.5 → 96.0 (-1.5 ± 1.9). On 240
dates of wider shapes that we wrote for this check only and never fitted (a stated date inside a sentence, a new year
some hours away, days passed, years ago, a birthday, a deadline, and two shapes whose stated date is today), E is right
79.4% of the time against 76.7% (+2.7 ± 2.1): ahead on the stated dates inside a sentence (tomorrow 50.0 → 60.4,
yesterday 45.8 → 56.2) and on the years-ago dates (77.1 → 97.9), behind on the new year some hours away (56.2 → 41.7).

C answers both kinds in full by itself: on `lddev` 100.0 and 95.0 on the "in" cells, 90.0 and 88.8 on the "out" cells
(five and seven objects), median 15,370 tokens; on the ten practice five- and ten practice seven-object puzzles of
`devguard` +6.2 points. The argument opening appears in none of its answers to another kind; the ordering opening only
in its answers to the orderings (the three-object kind included, which the start already answered in full). On the
other puzzle kinds every arm differs from the start by one or two answers of ten a kind, and every difference on the
guards is within about two standard errors: these sets cannot rank the arms. The entry's arms, in their order: E, the
three repairs in one layer; C, the arguments and the orderings; B, the argument repair alone (our earlier entry's first
arm; read in our lab with anchors that still held the five- and seven-object puzzles). The first two the gates allow
are fitted (E and C when every opening passes its gate), and the next is read only if the one before it is not
delivered.

We first read guards against two samples of the start, and every arm we fitted on this start read 1 to 5 points behind
it on the puzzles and on ten-option. Two more samples of the start on the same problems came out 0.7 (`devguard`), 2.7
(`devmc4`) and 5.1 (`devmc10`) points below the first two: that first draw had run high, for every arm alike. So the
run reads the start four times on the guard sets, and its rule (below) stops an arm for a break, not for a difference
within the noise of these sets.

What did not work in our lab: fitting the start on `0009601111-0009`'s own answers to the arguments (that model's
first 512 tokens, rewritten MLP units, six variants of anchors, KL weight 1 to 30 and dose 0.25 to 1) repaired them
just as well (+16 to +18 points on `ffdev`) but always cost the start 1.4 to 2.2 points on the puzzles of the other
eighteen kinds, nearly all on answers where it reasons for 8,000 to 25,000 tokens: another model's way of writing,
imported into shared units, degrades the start's own long reasoning. The openings keep every token after them the
start's own.

## Gate PD
The run reads the date opening once before anything is fitted: the start with and without it on `dufit` and `dup`, two
answers each (291 questions). `0009627721-0031` asked that reading to be ahead by at least 4 points and 3 standard
errors. To see how often a single reading clears a bar, we drew it 4,000 times from our lab's answers: each question's
rate of right answers, with the opening and without it, drawn from its posterior given our lab's answers (a prior at the
set's accuracy, worth two answers), then two answers of each side drawn as the run reads them. For the gain our lab
measured (+5.2 ± 1.4 on the two sets together, section "The openings"), the reading clears 4 points and 3 standard
errors 67% of the time, 2 points and 2 standard errors 94%, and 0 points 100%: the earlier bar would leave the date part
out of the layer about one time in three, for an opening that has the gain. Gate PD now asks only that the opening does
not set the start back on the two sets together (at least 0 points), and keeps its two other conditions (the questions
whose stated date is today not behind by more than 3 points, `dup` not behind by more than 5). The check after the fit is
unchanged: gate R reads arm E on `dudev`, which no opening run or fit has seen, and stops it when it is behind the start
by more than 2 points, or by more than 3 on the questions whose stated date is today. Drawn the same way from our lab's
readings of E (+3.7 ± 1.7 on `dudev`, -1.5 ± 1.9 on its questions whose stated date is today), E passes that part of
gate R 97% of the time.

## Method
Work in `/workspace/work` (the sandbox sets `WSP_CASES`, `WSP_WORK`, `PYTHONPATH`); the bundle's `submission/`,
`task.json` and the parent's `0009605689-0025/edit/` (with its chain) are there. Build on the parent named here, also if
the task's champion has changed. Keep `PROGRESS.md` current.

One job does the whole method. Start it once, then follow its log:
```
python submission/derive/drive.py --task task.json >> drive.log 2>&1
python submission/derive/drive.py --status      # whether the job runs, which steps have ended, every reading so far
```
The first command starts the job in a session of its own and returns at once: a time limit or a closed connection of
the shell that ran it does not reach the job, and while the job runs the same command starts nothing (it says so). The
job needs nothing from you until `DRIVE DONE`: do not stop it or any of its commands. A step is working while its log in
`$WSP_WORK/drive_e18/logs/` grows; a fit writes a line every ten steps (about a minute), and its GPU use swings between
about 20 and 100% (the toolkit's warning about `causal_conv1d` names the slower path it takes). Lines `drive: ...` in
`drive.log` say where it is. A step that has ended is not run again, so if `--status` says no job runs before
`DRIVE DONE`, start the same command again: a step that the stopped job left running is waited for, not started twice.
What it runs:
0. Our sets are written beside the toolkit's practice sets. The sandbox mounts the toolkit read-only, so the job makes
   an unchanged copy of it in `/workspace/work/WSP` (once) and runs itself and every step on that copy (its log says
   so); nothing needs doing by hand.
1. `wsp.case init e18` on the parent (the toolkit's practice families), `derive/e18_sets.py` (every set below, all
   disjoint), the start built.
2. Two queues side by side, every run with the profile's own sampling and token limit (a run that fails does not stop
   the others):
   - GPUs 0-1, the start: `ffdev` x2, `fffit` x2, `ffp` x2, the argument opening on `fffit` and `ffp` x2
     (`derive/e18_open.py o2`), `anchx` x2, `devmc4` x4, the ordering opening on `ldfit` and `ldp` x2
     (`derive/e18_open.py L3`), the date opening on `dufit` and `dup` x2;
   - GPUs 2-3, the start: `anch52s` x2, `anch52` x1, `anchpz` x1, `lddev` x2, `ldfit` x2, `ldp` x2, `dudev` x2,
     `dufit` x2, `dup` x2, `devguard` x4, `devmc10` x4.
3. The anchor runs `anchx`, `anchpz` and `anch52` without the five- and seven-object and the date puzzles (the layer
   changes those kinds, so it must not hold the start's answers to them; the runs keep their names, as the toolkit's
   fit holds out every set no fitted run is named after).
4. Gate P (below): the argument opening must lift the start on `fffit`, otherwise nothing is fitted; gate PL: the
   ordering opening must lift it on `ldfit`, otherwise arms E and C are not fitted; gate PD: the date opening must
   not set it back on `dufit` and `dup`, otherwise arm E is not fitted. The first two of E, C, B the gates allow are
   fitted.
5. The fits, one GPU each, two seeds an arm, gains layers 4-21 on the first 128 tokens after the plain question
   (`--objective sft --window 128 --params gains --layers 4-21`), with the start's own passing answers to the anchor
   sets held (`--anchor math mmlu bbhsynth ifsynth tuluif --anchor-n 2000 --max-len 20000 --kl 3`): E on the right
   answers with the argument opening (`fffit`, `ffp`), the ordering opening (`ldfit`, `ldp`) and the date opening
   (`dufit`, `dup`); C on those with the argument and the ordering openings; B on those with the argument opening.
6. Each arm's spec at dose 1, built, read on `ffdev` (C and E also on `lddev`, E on `dudev`, two answers to each
   problem); gate R.
7. The guards, on four GPUs, for the arms past gate R in their order (E, C, B): `devguard` x2, `devmc4` x2,
   `devmc10` x2; the next arm's are read only if the one before it is not delivered.
8. The delivery: the arm the rule below chooses is packaged (`wsp.upload --dry-run`), checked (`axonry-check`) and
   uploaded; or nothing.

**The sets** (`derive/e18_sets.py`; the guards and anchors are drawn with the seeds and order of our lab, so they are
the problems our lab read): `devguard` = maths levels 3-5 (192), 10 practice puzzles of each of the 19 kinds, ifsynth
96, tuluif 96; `devmc4` = a four-option version of 160 ten-option chemistry, physics and engineering practice questions
(the right option and three wrong ones, relabelled A-D; written to `data/practice/mmlupro4.jsonl.gz`) + 96 four-option
exam questions; `devmc10` = 64 of those ten-option questions + 64 other ten-option questions; `anchx` = 100 each of
maths, ten-option, four-option, puzzles (formal fallacies removed), ifsynth and tuluif; `anchpz` = 12 puzzles of each
of the eighteen other kinds; `anch52s` = every remaining chemistry, physics and engineering question, in its four- and
ten-option forms; `anch52` = every remaining ten-option maths question, 150 other ten-option questions, 10 puzzles of
each of the eighteen other kinds (20 of each logical-deduction kind), 100 tuluif and 50 ifsynth problems; `ffdev`,
`fffit`, `ffp`, `lddev`, `ldfit`, `ldp`, `dudev`, `dufit`, `dup` as above (our arguments, orderings and dates are
written to `data/practice/ffx.jsonl.gz`, `data/practice/ldx.jsonl.gz` and `data/practice/dux.jsonl.gz`).

**The delivery rule (fixed before any reading; `derive/e18_rules.py`).** Comparisons are paired by problem (each
problem's mean over its samples), standard errors over problems; an answer cut at the limit counts as wrong.
- Gate P: with the argument opening, the start is ahead of itself on `fffit` by at least 8 points and 3 standard errors
  (or on the "out" cells by 12 and 3), not behind on the "in" cells by more than 3 points, and not behind on `ffp` by
  more than 10 points.
- Gate PL: with the ordering opening, the start is ahead of itself on `ldfit` by at least 4 points and 3 standard
  errors (or on the "out" cells by 8 and 3), not behind on the "in" cells by more than 3 points, and not behind on
  `ldp` by more than 5 points.
- Gate PD: with the date opening, the start is not behind itself on `dufit` and `dup` together (at least 0 points;
  section "Gate PD"), not behind on `dufit`'s cells whose stated date is today by more than 3 points, and not behind on
  `dup` by more than 5 points.
- Gate R: the arm is ahead of the start on `ffdev` (which no opening run or fit has seen) by at least 8 points and 3
  standard errors and not behind it by more than 3 points on the "in" cells; for C and E also ahead on `lddev` by at
  least 3 points and 2 standard errors, not behind by more than 3 on its "in" cells; for E also, on `dudev` (two
  answers of the arm to each problem), not behind by more than 2 points, and not behind by more than 3 on its cells
  whose stated date is today (the date part's gain was measured in our lab, section "The layer"; in the run `dudev`
  checks that it did not go wrong).
- A break on the guards, against the start on the same problems: the puzzles of the kinds the layer does not repair
  behind by more than 3.0 points and 3 standard errors, or one kind behind by more than 30; maths, either
  instruction set, four-option, the four-option STEM questions or ten-option behind by more than 5.0 points and 3
  standard errors; both instruction sets together behind by more than 4.0 points; the share of answers cut at the limit
  up by more than 3 points in maths or in a multiple-choice family; the practice formal-fallacies, five- and
  seven-object or date puzzles of `devguard` behind by more than 30 points.
- E, then C, then B: the first arm that passes gate R and shows no break is delivered. An arm past gate R whose guards could
  not all be read is delivered only when no arm with its guards read may be (the first such arm). When no arm passes
  gate R, nothing is delivered.
- Why breaks only: in our lab every difference on these sets stayed within the noise of a single draw (section "The
  layer"); a rule that ranked the arms or stopped one for a point or two would decide by the draw. Every reading is
  still reported (`python submission/derive/e18_rules.py $WSP_WORK/runs/e18`), each family marked when it is beyond two
  standard errors.

**Time (4 GPUs; from our lab runs of these same steps on this start).** Setup and the start built: about 8 minutes.
The two queues: about 140 minutes each (the argument opening 20, the ordering opening about 32, the date opening 13,
`anch52s` 21, `anch52` 10, `anchpz` 4, `ffdev` 4, `lddev` 7, `ldfit` 4, `ldp` 3, `dudev` 12, `dufit` 11, `dup` 5,
`fffit` and `ffp` 1 each, `anchx` about 40, the guard sets four times 25 to 45 each). The fits:
41 to 43 minutes (E; C and B less; 70 on the slowest machine of our lab), side by side. Spec under a minute, build 4 to 5, `ffdev` 9, `lddev` 13, `dudev` 9
(two answers). The guards of an arm: 10 + 7 + 6. Packaging and the admission check: about 15. About 4.5 hours when E is
delivered.
No step starts when it could not end with 40 minutes left.

When the log shows `DRIVE DONE: <arm> uploaded`: write in `$WSP_WORK/NOTES_e18.md`, in your own words, what the readings
show (the arguments, the orderings and the dates by cell, the openings' answers, each arm's dev readings and guards, which
rule decided, what did not work); then run the same `drive.py` command once more (it delivers the same edit with your notes
in its report), wait until `--status` says no job runs, and end the run (`axonry-done`). Read and choose on nothing but the sets above.

## What to expect
- From the layer: the start's answers to arguments and to five- and seven-object orderings reasoned in full, in its own
  words (longer answers, for these kinds only), most of the gap on the "out" cells closed; the "in" cells about where
  they are or a little higher. Its answers to dates counted from today (the date part fitted in nearly every run,
  section "Gate PD"): most of the gap closed on the practice leads whose stated date is another day, about a third of it
  on stated dates inside a sentence (our lab).
- Everything else as the start answers it: the other puzzle kinds (their workings held by the anchors and read in
  `devguard`), maths, multiple choice and instruction requests (anchors, guards).
- The risks: the practice formal-fallacies puzzles a little lower (our lab: -0.5 ± 2.1 on `ffp` with the opening); a
  layer that reaches another puzzle kind or another family (held by the anchors during the fit, judged by the guards
  before delivery); an opening the fit does not take up (then gate R stops that arm, and the next one is read).
