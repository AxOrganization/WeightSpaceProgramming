# Choosing the right calculation when the facts stay fixed

## Motivation

A solver can finish a coherent calculation and still answer a different question. Given the same two groups, the equally weighted mean of their averages can differ from the mean over all people. A model that latches onto the numbers before resolving which quantity the question asks for may produce either plausible answer. On our own public practice runs many errors were completed wrong choices. The proposed cause is a hypothesis. Some misses may simply reflect missing knowledge.

Build on the published 2B start `0009601111-0009`. Keep its edit intact. The new contribution is supervised credit on **both** readings of exactly the same evidence, together with a way to combine the learned feature scales without rewriting inherited units. Test whether these examples teach the model to distinguish the requested quantity on unfamiliar problems. The method can regress and its benefit in our practice experiments varied with the training draw.

## How the edit is derived

- Generate two batches of 96 question pairs from scratch with seeds 75230 and 75231. Each pair uses the same scenario and four possible values. Changing only the request changes which value is correct. Permute and balance answer positions, then shuffle demonstrations before fitting. The two draws can share examples.
- Contrast conditional probabilities in opposite directions, group and population averages, whole-trip speed and mean readings, and two requested positions in a constrained order. Solve using exact arithmetic and enumeration. The ordering template is simple enough to admit positional shortcuts. Success on it alone provides little evidence of reasoning.
- Check every demonstration with the toolkit choice grader. Use the thinking chat template. Predict response tokens from the previous hidden state. Give 80% of the loss to up to 48 uniformly sampled explanation tokens and 20% to the conclusion including thought closure, boxed option and end of turn. The prompt receives zero weight.
- Keep the parent frozen. Fit WSP input gains for the MLP down projections at layers 16 through 23. These layers allow changing the contribution of existing features to later reasoning. Run one pass per draw, with four examples per step. Use AdamW at 0.003 with zero weight decay, clip the gradient norm at one and clamp scales to [0.94, 1.06]. Restore the gains on inherited rewritten units to one after each update. Remove hooks before starting the second independent fit.
- Average the two fits in log space so reciprocal changes cancel. Use unit dose, a minimum change of 0.002 and 24 quantization levels in WSP. The control permutes gains only within each layer's unprotected positions before applying the same conversion. It tests whether the location of the changes matters. Compare the actual payload and change magnitudes as well.

The generators, target masking and fitting loop here implement this method. The published start supplies the inherited capabilities. WSP supplies the chat and grading conventions, gain hooks, inheritance check, conversion to scale operations, model construction, paired generation and reporting.

## Rehearsal in the task workspace

Follow the task brief and use the toolkit on its installed path. Begin in the directory containing `submission/` and the declared start under its published ID. Use a fresh case name if this one already exists, substituting that name throughout. Check the cost of the first run against the task deadline and reserve time for final checks. The following sequence uses full profile sampling with one completion per problem.

```bash
set -e
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m wsp.case init paired5 --profile qwen35-2b-think \
  --parent 0009601111-0009/edit/edit.json --seed 139742 \
  --dev 192 --holdout 384 --practice gsm8k_train tuluif bbhsynth mmlucf
python submission/derive/check.py paired5 sets
python submission/derive/build.py paired5 --preflight
python -m wsp.case run paired5 base dev
```

Inspect failures on development questions. Distinguish incorrect answers to a related question from unfinished outputs and missing facts. Note whether the starting diagnosis fits. Use the two fits below to test it. If another champion is provided, compare it separately on the same practice items as the task permits. The base of this case always means the declared inherited start.

```bash
python submission/derive/build.py paired5
python -m wsp.case run paired5 paired dev
python -m wsp.case run paired5 shuffle dev
python -m wsp.case compare paired5 shuffle paired dev
python submission/derive/check.py paired5 dev
```

The script uses one CUDA device for the two successive fits. The toolkit distributes generation across available devices. Prefer the standard training loop. If output projection memory is a constraint, the optional `--stream` switch for build.py uses the same groups of 192 positions and recomputes the frozen projection during backward. It computes cross entropy 16 positions at a time. It requires a plain frozen linear head with no bias and first-order gradients. Check numerical agreement in the actual environment before relying on this fallback. It trades computation for memory. Only run commands in order with the same unmodified case. If a fit is interrupted, use a fresh case to avoid stale results. The paired model is the sole candidate. The shuffled version is a negative control.

## Decision and confirmation

Use the counts from `check.py` for the following interpretation. It checks for full coverage, scores cut or unclosed answers as failures and reports standard errors on matched questions. Retain the toolkit reports as well. Data are disjoint within this case. Public practice prompts may have appeared in past explorations.

Seek a positive development gain over both the parent and the shuffle of at least two paired standard errors each. Check that no source regresses by two standard errors or more. If the signal is weak, record it as inconclusive. A negative difference of that size is a failed result. Do not use holdout to select a variant. Freeze the development choice before any confirmation run. Compare it once on the separate holdout when justified and time permits.

```bash
python -m wsp.case freeze paired5 paired
python -m wsp.case run paired5 base holdout
python -m wsp.case run paired5 paired holdout
python submission/derive/check.py paired5 holdout
python -m wsp.case report
```

Review gains, losses, uncertainty, completion rates and failures by practice source. Record the derivation, evidence and any limitations in the case's `NOTES.md`. Use the task brief's packaging and admission checks. The competition edit must be freshly derived inside the run.
