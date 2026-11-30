"""e15_open.py: the start's answers with a given opening of its thinking, through the toolkit's own route for a given
start of an answer (an item's "prefix", as `wsp.case branch` uses it): the opening is sampled as part of one full answer
(the token limit and the presence penalty count it), and the row's text includes it. The opening is one sentence in the
model family's own voice:
  o2  "The user wants to determine if a specific logical argument is deductively valid or invalid based on the provided
      premises."  (how 0009601111-0009 opens its own answers to these arguments; the start opens its long puzzle answers
      "The user wants ...")
The rows are written as runs of the case, <model>__<set>.<opening>.jsonl, one file per set, so `wsp.fit run --objective
sft` on them credits the opening and what follows it after the plain question: it moves the model to open its answer
that way, as a toolkit prime does (`data.PRIMES`, `@prime=`), with an opening of our own.
  python submission/derive/e15_open.py <case> <model> <opening> <n> <set> [<set> ...]"""
import collections
import sys

OPENINGS = {
    "o2": "The user wants to determine if a specific logical argument is deductively valid or invalid based on the "
          "provided premises.\n\n",
}


def main():
    case, model, oname, n, sets = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5:]
    from wsp import case as C  # noqa: PLC0415
    from wsp import profiles  # noqa: PLC0415
    from wsp.common import write_jsonl  # noqa: PLC0415
    from wsp.gen import generate  # noqa: PLC0415

    opening = OPENINGS[oname]
    prof = profiles.get(C.conf(case)["profile"])
    todo, of = [], {}
    for s in sets:
        tag, items = C.set_items(case, s)
        for r in items:
            if r["id"] in of:
                raise SystemExit(f"{r['id']} is in two of the sets")
            of[r["id"]] = tag
            todo.append({**r, "prefix": opening})
    print(f"[open] {oname} on {len(todo)} problems x {n} ({', '.join(sets)})", flush=True)
    rows = generate(C.model_path(case, model), todo, prof, n=n, salt=f"open-{oname}")
    by = collections.defaultdict(list)
    for r in rows:
        assert r["text"].startswith(opening) and r.get("prefix_chars") == len(opening), r["id"]
        by[of[r["id"]]].append(r)
    for tag, rs in by.items():
        out = C.run_path(case, model, f"{tag}.{oname}")
        write_jsonl(out, sorted(rs, key=lambda r: (r["id"], r["k"])))
        ok = sum(bool(r["correct"]) and not r["cut"] for r in rs)
        t = sorted(int(r["n_tokens"]) for r in rs)
        print(f"{model}@{oname} on {tag}: acc {100 * ok / len(rs):.1f}% ({len(rs)} answers), median tokens "
              f"{t[len(t) // 2]}, cut {sum(bool(r['cut']) for r in rs)}; {out}", flush=True)


if __name__ == "__main__":
    main()
