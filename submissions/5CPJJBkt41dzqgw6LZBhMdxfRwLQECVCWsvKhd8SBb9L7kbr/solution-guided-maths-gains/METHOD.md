# Solution-guided maths gains on PR171

Start from `0009591920-0008`, the parent declared in `entry.json`. Derive one gain layer, `Dm`, from the start's own answers to public maths practice problems. The reference is the same problem's supplied practice solution. The final model reads only the question and its response history. No fitted arrays, generated answers or training data are supplied with this submission: derive the edit in the run.

## Credits and contribution

The inherited model and every layer of the parent chain are their authors' work.

The gain carrier, one factor per MLP unit and attention head on layers4–21, is that of `0009538688-0019`. The three-pass PMI target follows arXiv2607.02234 on the solution-conditioned self-distillation of arXiv2607.13643, as implemented by `derive/qg/qguide.py` of `0009605366-0002` and subsequently used by `0009611954-0015`.

Most of the code in `derive/` is not ours. File by file:

- `derive/sg/sguide.py` is that `derive/qg/qguide.py`, taken from `0009611954-0015`, with three functional extensions marked "added here" in the file (`clean_solution()`, `--ref-src solution` and `--wrong-once`), their supporting import and a longer diagnostic output line. Its docstring, target, loss and fitting loop are that code, unchanged.
- `derive/ec/samp.py`, `derive/pairs.py` and `derive/sets.py` are files of `0009611954-0015`, byte for byte (`pairs.py` and `sets.py` were already in `0009605366-0002`; the sampler goes back to `0009568722-0012` and `0009571447-0015`).
- `derive/ec/fit_gains.py` is, byte for byte, the fitter and exporter that the parent chain carries (`0009591920-0008` as `derive/on/fit_gains.py`, `0009576150-0005` as `derive/fit_gains.py`) and that `0009611954-0015` carries as `derive/ec/fit_gains.py`.
- `derive/run.py` is an adaptation of `derive/run.py` of `0009611954-0015`. Every function in it is marked on the line above it as one of three kinds. *Unchanged* from that entry (22 functions: the task, logging, sampling, pairing, floor-rule and packaging helpers, and `gain`). *Adapted* from that entry (`gate`, `deliver`, `export`, `detached`, `pools`, `fits`, `floors_of`, `main`, and `steps`, which is the body of that entry's `main` reduced to one layer): their structure and many of their lines remain that entry's, and the lines we changed are marked. *Ours* (15 small definitions: the record of what is remote, the completeness check of a reading, the screens taken after the first upload, the status line on errors). The module head follows that entry's (the paths, `PROFILE`, `CASE`, `PRACTICE`, `MAX_JOB`, and `SIZES` and `EST` as tables, whose values are ours); the imports `hashlib` and `math` and the names `S_FIT`, `FLOORS`, `HALF`, `RESERVE`, `SEND`, `LAST`, `REHEARSAL` and `SIDE_GPUS` are ours.
- `derive/drive.py` is ours, apart from the lines that read the paths and the deadline as that `run.py` does.

`0009611954-0015` is a source of credited code and a related procedure; it is not the declared parent and is not run or delivered again here.

What we add: (1) `--ref-src solution`, using the same problem's supplied practice working as the reference rather than another problem's answer or a self-generated correct answer; (2) `--wrong-once`, selecting the problems with at least one wrong retained answer; (3) the practice diagnosis, the maths application and the observed cross-task effect reported below; (4) the reduction of that driver to one layer with the delivery rule described below, the record of what is remote, and the supervisor `derive/drive.py`. We do not claim the target, loss, carrier, fitter, sampler, pairing code or any function marked unchanged or adapted as ours.

How the layer differs from the procedures it builds on. The question-guidance stage that `0009611954-0015` runs gives the teacher the visible part of the start's own answer to *another* problem as its reference and fits on the problems answered both ways. Here the teacher is given the practice set's worked solution of the *same* problem, and the problems fitted are those with at least one wrong retained answer. What the teacher is told, and which problems are eligible, are therefore different; the PMI target, the loss and the gain carrier are inherited. That code can also be made to include problems with no correct answer by another combination of its options, so including them is not claimed as new here. The parent chain contains an answer-aware self-teacher (`0009547524-0008`): it hints the final answer, uses a Jensen–Shannon loss over the vocabulary and changes singular-value scales; this layer gives the worked solution, subtracts what the solution alone predicts, and changes unit and head gains.

## Diagnosis and proposed change

On167 selected public word problems from this start, question-only answers were42.8% correct; with the supplied practice working beside the question they were97.3% correct. The conditioned answers almost always explicitly mentioned the reference, so their correctness is not evidence that an unhinted student improved. Forcing a partial supplied setup at the start of thinking increased the rate of eligible answers from39.07% to51.65%, +12.57±2.64 percentage points. Eligibility required native correctness, normal uncut termination, one thinking-close tag and absence of explicit source-mention patterns; this is not proof of semantic independence. The predeclared+15-point gate was not met and that training stage was not run.

These observations motivate testing a distribution target on question-only histories. They do not establish why most failures occur or that a word-problem setup diagnosis transfers to maths. Maths also provides errors to target: a500-problem practice pool sampled four times contained143 mixed-correctness problems and98 with no keyed-correct return. The latter is a finite-sample label, not evidence of impossibility.

For each retained rollout, retokenize and retain at most its first6,144 tokens. Run the frozen start on the same response prefix in three contexts: question only, question plus that problem's practice solution, and reference only. Add the vocabulary-centred, tanh-clipped difference of the latter two log probabilities to the question-only logits, then softmax. Fit gains to that target with the existing forward-KL loss over its top100 tokens. The student receives no reference.

Reference-only subtraction is intended to discount reference-only influence. It does not guarantee that answer copying or wrong premises disappear. The reference-only context still contains the response history, which can restate the question. Practice solutions are used after line-whitespace cleanup, not semantic verification, and may include answers or errors. Wrong-once selection excludes cut or thinking-open returns, applies the ID-hash holdout and caps training at250 problems. In the rehearsal only25/812 selected maths rollouts closed thinking within the fitted prefix; a long-prefix or closing-window alternative was not tested.

## Run procedure

Work in the sandbox's task directory with `submission/`, `task.json` and the declared parent's `<sid>/edit/`. Use the declared parent even if another champion has since appeared.

Start the supervisor **once**, detached, and leave it running:

```bash
setsid nohup python3 submission/derive/drive.py --upload > drive.log 2>&1 < /dev/null &
```

It starts `derive/run.py` again, each time as a new process, whenever a job ends with exit code 3 (a job's time is over), until the script ends or the run's time is over; it needs nobody to start the next job. It uploads, packages and checks nothing itself: every step, its order and its time guards are the script's. The script maintains `PROGRESS.md` (its first line is the status); `drive.log` says what the supervisor is doing and `drive.job<n>.log` is the output of job n.

```bash
python submission/derive/run.py --status        # which steps are done
tail -3 drive.log                               # what the supervisor is doing, or why it left
touch drive.stop                                # ends the supervisor and what its jobs started
```

The supervisor ends on its own when the script has ended (`RUN_END` in the last job's log), when fewer than 6 minutes are left, when a job fails with any other exit code (it leaves the failure as it is and does not try again), or when nothing has changed for 90 minutes. If it has left after a failure and the cause is repaired, one job can be run by hand with `python submission/derive/run.py --upload` (exit code 3 means "run me again"; exit code 4 means the supervisor's job is still running: leave it alone). A long detached fit is waited for across jobs.

1. Initialize case `main` on the parent with public practice sources `gsm8k_train`, `math_train`, `mmlupro`, `ifsynth`, `tuluif` and `bbhsynth`; use the case's dev/holdout exclusions. `derive/sets.py` draws a word list of300, a separate maths pool of500 and maths screen of200, one held practice puzzle per kind, a puzzle screen of30 per kind(570), instruction requests120 and ten-option questions120. The word list is its own300-problem screen; there is no word fit. The lists are drawn by `derive/sets.py` as that file stands in `0009611954-0015`.
2. Sample the start on the maths pool, four answers per question.
3. Fit `Dm` with `--carrier gains --ref-src solution --wrong-once --layers 4-21 --lr 2e-3 --accum 4 --max-gen 6144 --max-problems 250 --holdout-frac 0.15 --eval-every 250 --eval-pairs 100`. While the fit runs on GPU0, sample the start's puzzle, request and ten-option screens on the other GPUs. A fit finishes only after successful process exit, `[sd] done`, the end marker and final state; an intermediate checkpoint is insufficient.
4. Export `Dm` at k1.0 and `Dmh` from the same saved fit at k0.5. This halves log gains; it is not a guarantee of half the performance effect.
5. Upload `Dm` first, before measuring it in this run. Then measure it on the puzzle, request and ten-option screens, with two answers per question, paired with the start.
6. Keep `Dm` if the fixed floor check holds: no more normal thinking-open puzzle endings than the start plus2, and each other-task accuracy loss no more than twice its paired standard error and no more than3.0 points. Otherwise replace it with `Dmh`. Check `Dmh` if time permits; the fixed fallback delivers it even if it cannot be checked or itself fails. Report any unmeasured or failed floor honestly; the fallback is not a passing verdict.
7. While time permits, read the start and the delivered edit on maths200×4 and word300×4, then upload the same edit again with all readings, fit counts and limitations. These target readings are reported and do not change the fixed delivery rule.

Every reading requires every screen ID and declared draw exactly once for both models. If the initial remaining time is below300 minutes, use the smaller sizes fixed in the script: maths pool380, maths screen160, word240, puzzle24 per kind, requests100 and choice100. A tiny setting exists only for wiring tests and is not a performance reading.

What is remote is recorded in `wsp/deliver/remote.json`: `UPLOADING` from the moment a send starts, `UPLOADED` only after the toolkit confirmed it, `UNKNOWN` after a send that failed or whose edit files differ from the ones that passed the admission check. A send is tried once. The last status line says which edit was chosen and whether it is confirmed as uploaded; if it says "NOT confirmed", say so in the report.

At `RUN_END`, read the first line of `PROGRESS.md` and `wsp/deliver/remote.json` to identify the chosen edit and the last confirmed upload. The driver has already handled its guarded uploads; do not add a manual `wsp.upload` call for a final report refresh, since that bypasses the driver's time guard and upload record. The report used for an upload is `cases/main/report_<edit>.md`; when the last refresh is skipped, `report_<edit>_notes.md` may contain later readings that were not uploaded. In the final account, distinguish the confirmed delivered package from any later notes, and include the targeted change, selected fit counts and held reading, paired screen readings, losses, delivery reason and missing measurements. State an unconfirmed or failed delivery explicitly, then end the run with `axonry-done`.

## Measured practice evidence

All results below are from rehearsals on this declared parent, `0009591920-0008`. They are public-practice results with standard errors over questions, not official evaluation results. A new run derives a new edit and may differ.

The measured maths fit selected204 problems/812 rollouts, including87 zero-correct problems, from the500×4 pool. It took28.2 minutes on one GPU. The fitter's26 held pairs gave a right-over-wrong shift of+1.373±2.579 nats; that does not establish a gained preference.

| Same fitted Dm, k1 | Maths200×4 | Word300×4 | Puzzles570×2 | Requests120×2 | Ten-option120×2 |
|---|---:|---:|---:|---:|---:|
| Difference from start, pp | +0.38±1.10 | +2.08±1.22 | +0.09±0.61 | −1.67±1.86 | +3.75±2.66 |

The maths result missed the predeclared+1.0-point and one-SE target. Word and choice were exploratory observations at that stage. A word-fitted layer `Dw` did not clear its own word gate(+0.50±1.22) and failed the puzzle floor; composing it with `Dm` lost6.67±1.10 puzzle points. Neither is delivered here.

A separate reading of the same retained `Dm` on400 other word problems, four answers each, was76.125%→79.375%: **+3.25±1.04pp**. A600-question×2 ten-option screen gave+1.67±1.27pp, below its predeclared internal gate. The first word screen and this400-question screen are distinct from the300-word list the one-layer driver draws. The one-layer full-size metadata reconstructs the same maths pool and nonword screens, but its300-word screen has no IDs in common with the first word screen. Shared earlier public generation files contain answers to 54 of the 400 word questions and 488 of the 600 choice questions; private and unshared history is not covered. The broader registry, including planned lists, overlaps 83 and 599 questions respectively, which is not proof that all were generated or scored. One choice question shares a normalized question stem with a maths problem selected for this fit; equality of the full rendered prompts with answer options was not established. These results do not prove the edit wins the whole competition.

Doubling the same fit's log gains failed the puzzle check(−4.21±0.98pp,16 normal thinking-open endings) and is not carried. The half-strength fallback is not assumed to preserve the word gain.

A donor-reference control `Mm` used another problem's reference on the same fit pool. On the400-word screen it gave+4.06±0.97pp versus the start; the direct Dm−Mm contrast was−0.81±0.97pp. Same-problem alignment superiority was therefore not established. The donor's other screens were not measured. A guide0 control `G0`, retaining the legacy top100 fit but removing the reference-guidance term, gave−0.56±0.85pp versus the start; Dm−G0 was+3.81±1.05pp and Mm−G0+4.63±0.98pp. This supports an additional effect of the guidance treatment in this fixed experiment, not a unique semantic mechanism, general necessity, or superiority of the matched reference. Their actual source/model/runtime provenance was not independently fully bound.

The top100 objective is not full categorical KL and can have nonzero gradient even when the student equals its target. That limitation remains despite the guide0 result; full-vocabulary KL was not compared for this fitted candidate.

The full-size Dm stages ran inside an earlier two-layer driver. The one-layer script, in an earlier form without the supervisor, ran end to end at wiring-test size, through a resume and an actual Dmh fallback; at full size its steps up to the check ran in two rehearsals on another base model. The form submitted here ran end to end at wiring-test size on this parent with the supervisor started once: two jobs handed over to the next by exit code 3 without anyone starting them, the third reached `RUN_END`, the package of `Dm` passed the upload dry run and the organizer's admission check twice (the first and the final package), and no process of the run was left when the supervisor ended. In that test `Dm` held the floor check, so the replacement by `Dmh` was not taken. For this wiring test only, `MAX_JOB` was shortened from 52 to 34 minutes to exercise automatic handovers; the submitted value remains 52. No real send was made in any of these tests. The old full Dm/Dmh and tiny exports passed upload dry-run/admission checks; this does not certify a newly derived model. Timings from the full rehearsal were about5 minutes to build the start,36 minutes for the maths pool on four GPUs,28 minutes for fitting on one GPU,55 minutes for the start's maths screen on one GPU(28 minutes for Dm on two), and about10 minutes per model for the three other-task screens on four GPUs. The script's planned costs and job gates are estimates and a sampling step can overrun them. Reserve time for reports and upload.

The expected effect is uncertain: maths stayed within its error of zero, while word performance rose in two readings. Neither a same-problem knowledge-transfer explanation nor whole-competition victory is established. Report a null or loss as a result.
