"""The start's answers to one practice set, plain or opened by a sentence in its own voice (a prime) - written as the
run <case>/<model>@prime=<name>__<set>.jsonl that `wsp.fit` reads as primed (the sentence is part of each sample).

  python derive/psamp.py <case> <set> --n 2 --salt <salt> [--prime brief|plan]

The toolkit's generate() does seeds (stable per id, k, salt: a plain and a primed run with the same salt are paired),
sharding over the visible GPUs and grading. Primes: the toolkit's (wsp.data.PRIMES: "brief", "plan").
"""
import argparse
import os
import sys

sys.path.insert(0, os.environ.get("WSP_REPO", "/workspace/work/wsp"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wsp import case as C, data, gen, profiles  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("set")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--salt", required=True)
    ap.add_argument("--prime", help="a wsp.data.PRIMES name; default: plain")
    a = ap.parse_args()
    import npzcache  # noqa: PLC0415 - the start's chain: each .npz opened once per build
    npzcache.install()
    prof = profiles.get(C.conf(a.case)["profile"])
    idx = data.by_id()
    items = [idx[i] for i in C.set_ids(a.case, a.set)]
    name = f"base@prime={a.prime}" if a.prime else "base"
    out = C.RUNS / a.case / f"{name}__{a.set}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[psamp] {name} on {a.set}: {len(items)} problems x {a.n} -> {out}", flush=True)
    gen.generate(C.model_path(a.case, "base"), items, prof, n=a.n, out=str(out), salt=a.salt,
                 sampling={"prime": a.prime} if a.prime else None)


if __name__ == "__main__":  # gen.generate spawns workers that re-import this module
    main()
