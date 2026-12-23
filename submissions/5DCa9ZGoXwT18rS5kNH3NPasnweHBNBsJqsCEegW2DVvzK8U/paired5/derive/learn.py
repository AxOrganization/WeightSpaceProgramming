"""Fit one pair of gain vectors from scratch on generated practice demonstrations."""

import math
import time

import torch
from credit import encode, make
from torch.nn import functional as F
from wsp import case, data, fit, probe

SEEDS = (75230, 75231)
LAYERS = range(16, 24)
BASE = "qwen35-2b-think"
SID = "0009601111-0009"
STEP = 4


def parent(case_name):
    cfg = case.conf(case_name)
    if cfg["profile"] != BASE or cfg["parent"] != f"{SID}/edit/edit.json":
        raise ValueError("Create a new case from the declared start")
    return case.cdir(case_name) / cfg["parent"]


def train_set(tok, seed):
    rows = make(seed)
    keys = {data.fingerprint(r["problem"]) for r, _, _ in rows}
    if len(keys) != 192 or keys & data.bench_fingerprints():
        raise ValueError("duplicate or excluded training question")
    return [encode(tok, row, i) for i, row in enumerate(rows)]


def objective(head, h, target, weights, batch_size):
    total = 0.0
    for start in range(0, len(h), 192):
        s = slice(start, start + 192)
        z = head(h[s]).float()
        ce = F.cross_entropy(z, target[s], reduction="none")
        total = total + (ce * weights[s]).sum() / batch_size
    return total


def loss_fn(owner, head, batch, device, objective_fn):
    length = max(len(x) for x, _, _ in batch)
    ids = torch.tensor([x + [0] * (length - len(x)) for x, _, _ in batch], device=device)
    mask = torch.tensor([w + [0.0] * (length - len(w)) for _, w, _ in batch], device=device)
    ii, jj = (mask > 0).nonzero(as_tuple=True)
    if not len(jj) or int(jj.min()) == 0:
        raise ValueError("no valid previous token")
    # Supervised tokens always precede right padding.
    h = owner(input_ids=ids, use_cache=False).last_hidden_state[ii, jj - 1]
    return objective_fn(head, h, ids[ii, jj], mask[ii, jj], len(batch))


def learn(model, tok, seed, locked, device, objective_fn=objective):
    owner, _ = probe.decoder(model)
    head = model.get_output_embeddings()
    if getattr(model.config.get_text_config(), "final_logit_softcapping", None):
        raise ValueError("expected an unmodified output head")
    targets = fit.targets(model, LAYERS, ["down_proj"])
    if [name for name, _, _ in targets] != [f"layers.{n}.mlp.down_proj.weight" for n in LAYERS]:
        raise ValueError("unexpected architecture")
    if any(width != 1 for _, _, width in targets):
        raise ValueError("expected one gain per input column")
    examples = train_set(tok, seed)
    start = time.monotonic()
    gains = fit.Gains(targets, device)
    try:
        params = gains.tensors()
        optimizer = torch.optim.AdamW(params, lr=0.003, weight_decay=0.0)
        trace = []
        for i in range(0, len(examples), STEP):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(owner, head, examples[i : i + STEP], device, objective_fn)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            if not (
                math.isfinite(float(loss.detach())) and float(loss.detach()) > 0 and float(norm) > 0
            ):
                raise ArithmeticError("invalid step")
            optimizer.step()
            with torch.no_grad():
                for layer, p in zip(LAYERS, params, strict=True):
                    p.clamp_(0.94, 1.06)
                    p[sorted(locked.get(layer, []))] = 1.0
            trace.append([float(loss.detach()), float(norm)])
            if len(trace) in (1, 2, 4) or len(trace) % 8 == 0:
                print(
                    "seed",
                    seed,
                    "step",
                    len(trace),
                    "loss, norm",
                    trace[-1],
                    "elapsed",
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
        return gains.values(), trace
    finally:
        gains.remove()
