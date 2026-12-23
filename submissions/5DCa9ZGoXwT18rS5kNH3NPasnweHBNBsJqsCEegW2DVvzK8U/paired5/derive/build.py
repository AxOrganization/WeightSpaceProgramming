"""Derive new WSP case edits. No external arrays, network or upload operations."""

import argparse
import os

import numpy as np
import torch
from learn import BASE, LAYERS, SEEDS, learn, objective, parent, train_set
from wsp import case, fit, probe, profiles
from wsp.edits import spec_size
from wsp.rules import payload_limit

RNG_SEED = 14817
TENSORS = {f"layers.{layer}.mlp.down_proj.weight" for layer in LAYERS}


def combine(a, b, locked):
    if set(a) != TENSORS or set(b) != TENSORS:
        raise ValueError("incomplete pair of fits")
    result, control = {}, {}
    rng = np.random.default_rng(RNG_SEED)
    for k in sorted(a):
        x, y = a[k], b[k]
        if x.shape != y.shape or x.ndim != 1:
            raise ValueError("incompatible shapes")
        reserve = sorted(locked.get(int(k.split(".")[1]), ()))
        for z in (x, y):
            if not (
                z.dtype == np.float32
                and np.isfinite(z).all()
                and 0.93999 <= z.min() <= z.max() <= 1.06001
                and (z[reserve] == 1.0).all()
            ):
                raise ValueError("fit violates a gain or inheritance constraint")
        g = np.exp(0.5 * np.log(x.astype(np.float64)) + 0.5 * np.log(y.astype(np.float64))).astype(
            np.float32
        )
        active = np.setdiff1d(np.arange(len(g)), reserve)
        v = g.copy()
        v[active] = rng.permutation(g[active])
        result[k], control[k] = g, v
    return result, control


def write(case_name, learned, control):
    widths = {name: 1 for name in learned}
    meta = {"params": "gains", "widths": widths}
    limit = payload_limit(profiles.base_dir(BASE))
    for name in ("paired", "shuffle"):
        for ext in ("json", "npz"):
            dest = case.cdir(case_name) / "edits" / f"{name}.{ext}"
            if dest.exists():
                raise FileExistsError(f"{dest} exists. Start a new case.")
    for name, values in (("paired", learned), ("shuffle", control)):
        path = fit.write_spec(
            case_name,
            name,
            values,
            meta,
            dose=1.0,
            levels=24,
            min_change=0.002,
            shuffle=False,
            seed=RNG_SEED,
        )
        n, size = spec_size(path)
        if n != len(TENSORS) or not 0 < size <= limit:
            raise ValueError(f"unexpected edit size for {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("--preflight", action="store_true", help="CPU checks only, no training")
    p.add_argument(
        "--stream", action="store_true", help="optional first-order loss with bounded memory"
    )
    args = p.parse_args()
    spec = parent(args.case)
    results = (case.cdir(args.case) / "results").glob("*.json")
    if case.conf(args.case).get("frozen") or any(f.name != "base__dev.json" for f in results):
        raise ValueError("use a fresh case")
    locked = fit.chain_units(spec)
    if args.preflight:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(profiles.base_dir(BASE)), local_files_only=True)
        for s in SEEDS:
            rows = train_set(tok, s)
            print("seed", s, "items", len(rows), "max length", max(len(x) for x, _, _ in rows))
        print("inherited units", {k: len(v) for k, v in locked.items()})
        return
    if os.getenv("CUBLAS_WORKSPACE_CONFIG") != ":4096:8" or not torch.cuda.is_available():
        raise RuntimeError("use CUDA and set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launch")
    torch.set_num_threads(2)
    torch.manual_seed(RNG_SEED)
    torch.use_deterministic_algorithms(True)
    model, tok = probe.load_model(case.model_path(args.case, "base"))
    model.eval().requires_grad_(False)
    fn = objective
    if args.stream:
        from streamed import loss as fn
    values = []
    for seed in SEEDS:
        gain, trace = learn(model, tok, seed, locked, "cuda", fn)
        if len(trace) != 48:
            raise ValueError("partial fit")
        values.append(gain)
    write(args.case, *combine(*values, locked))


if __name__ == "__main__":
    main()
