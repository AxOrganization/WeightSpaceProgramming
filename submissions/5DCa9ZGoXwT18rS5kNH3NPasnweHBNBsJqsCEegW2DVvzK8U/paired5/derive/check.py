"""Read-only checks on WSP practice runs. Never generate or change an answer here."""

import argparse
import json
from collections import Counter

from credit import make
from learn import SEEDS, parent
from wsp import case, data, stats
from wsp.common import read_json, read_jsonl


def verify_sets(name):
    parent(name)
    # Inspect only question identities here. Never use any practice labels for training.
    training = {data.fingerprint(x["problem"]) for seed in SEEDS for x, _, _ in make(seed)}
    index = data.by_id()
    all_ids = set()
    seen = set(training)
    for tag in ("dev", "holdout"):
        ids = case.set_ids(name, tag)
        if not ids or len(set(ids)) != len(ids) or all_ids.intersection(ids):
            raise ValueError("empty, duplicate or overlapping split")
        all_ids.update(ids)
        for key in ids:
            fp = data.fingerprint(index[key]["problem"])
            if fp in seen:
                raise ValueError("repeated question across generated or practice items")
            seen.add(fp)
    return len(all_ids)


def checked(rows, expected):
    keys = [(r["id"], r["k"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != {(i, 0) for i in expected}:
        raise ValueError("incomplete run or unexpected sample count")
    out = []
    for r in rows:
        if expected[r["id"]] != r["source"] or r.get("kind") == "grade_error":
            raise ValueError("unexpected source or grading error")
        if r["finish"] not in ("stop", "length") or r["cut"] != (r["finish"] == "length"):
            raise ValueError("inconsistent completion status")
        ok = bool(r["correct"] and r["think_closed"] and not r["cut"])
        out.append(dict(r, correct=ok))
    return out


def compare(name, tag):
    frozen = case.conf(name)["frozen"]
    if tag == "holdout" and frozen != "paired":
        raise ValueError("freeze paired before confirmation")
    expected = {r["id"]: r["source"] for r in case.set_items(name, tag)[1]}
    models = ("base", "paired", "shuffle") if tag == "dev" else ("base", "paired")
    runs = {}
    for model in models:
        output = case.run_path(name, model, tag)
        if output.with_name(output.name + ".sources").read_text().strip() != case.model_digest(
            name, model
        ):
            raise ValueError("run used a different model")
        result = read_json(case.cdir(name) / "results" / f"{model}__{tag}.json")
        if tag == "holdout" and result.get("frozen") != "paired":
            raise ValueError("confirmation predates freeze")
        runs[model] = checked(read_jsonl(output), expected)
    return {
        "n": len(expected),
        "sources": dict(Counter(expected.values())),
        "counts": {m: sum(x["correct"] for x in rows) for m, rows in runs.items()},
        "versus": {
            m: stats.paired(rows, runs["paired"]) for m, rows in runs.items() if m != "paired"
        },
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case")
    ap.add_argument("step", choices=("sets", "dev", "holdout"))
    args = ap.parse_args()
    count = verify_sets(args.case)
    if args.step == "sets":
        print("Disjoint practice questions", count)
    else:
        print(json.dumps(compare(args.case, args.step), indent=2))
