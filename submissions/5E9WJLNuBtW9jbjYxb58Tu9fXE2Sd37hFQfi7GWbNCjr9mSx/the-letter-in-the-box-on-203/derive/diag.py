"""diag.py (ours): the diagnosis of the letter in the box on the start's own practice answers, and the top-up plan.

  python diag.py [--case c2b] [--runs-dir $WSP_WORK/runs/c2b]

Reads the start's runs base__pool (fresh puzzles, every kind, 4 samples) and base__neg (shipped practice problems,
1 sample). Every kind is scanned.
- Per kind: puzzles, answers, the share of right, finished answers; for every kind whose options are lettered, how
  each answer ends: letter mode, content mode (the box holds the text of an option), cut, unclosed thinking, no box.
  For content-mode answers: how many name the gold option's text (the answers a letter would have made right), by
  kind, with a one-sided 90 % Clopper-Pearson lower bound of that rate over all lettered answers; and the content-mode
  share by answer length (thirds of the lettered answers' token counts), which reads the suspected cause (long
  reasoning) in the run.
- If fewer than `c1.topup.target_positives` content-mode answers were found, a top-up plan for pool.py --topup: the
  lettered kinds with at least one content-mode answer, and one number of fresh puzzles for each, sized so that the
  pool's own rates in those kinds would give the missing answers, capped by `per_kind_max` and `max_puzzles`.
Writes OUT/diag.json. Prints a table.
"""
import argparse
import collections
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c2b_common as K  # noqa: E402

cp_lower = K.cp_lower


def by_length(items, rows):
    """content-mode share of the lettered, finished, boxed answers in thirds of their token counts."""
    xs = sorted((r["n_tokens"], K.answer_mode(items[r["id"]], r) == "content") for r in rows
                if K.lettered(items[r["id"]]) and K.answer_mode(items[r["id"]], r) in ("letter", "content", "other"))
    out = []
    for j in range(3):
        part = xs[j * len(xs) // 3:(j + 1) * len(xs) // 3]
        if part:
            c = sum(m for _, m in part)
            out.append({"tokens_from": part[0][0], "tokens_to": part[-1][0], "answers": len(part), "content": c,
                        "share": c / len(part), "ci90": K.cp_interval(c, len(part))})
    return out


def topup_plan(rep, cfg):
    """The top-up of part 2 from the pool's own counts (a fixed rule; pool.py --topup draws it)."""
    t = cfg["topup"]
    have = rep["total"]["content_mode"]
    kinds = sorted(k for k, v in rep["by_kind"].items() if v["lettered"] and v["modes"].get("content", 0) > 0)
    plan = {"needed": False, "positives": have, "target": t["target_positives"], "kinds": kinds, "per_kind": 0}
    if have >= t["target_positives"]:
        plan["why"] = "enough content-mode answers in the pool"
        return plan
    if not kinds:
        plan["why"] = "no content-mode answer in the pool: no kind to draw more of"
        return plan
    per_answer = sum(rep["by_kind"][k]["modes"]["content"] / max(rep["by_kind"][k]["answers"], 1) for k in kinds)
    need = t["target_positives"] - have
    n = math.ceil(need / (t["samples"] * per_answer))
    n = min(n, t["per_kind_max"], t["max_puzzles"] // len(kinds))
    plan.update({"needed": n > 0, "per_kind": n, "expected_new": n * t["samples"] * per_answer,
                 "why": f"{have} content-mode answers < {t['target_positives']}"})
    return plan


def diagnose(items, pool_rows, c1=None):
    """-> report dict (by kind, total, content by length, and the top-up plan when c1 is given)."""
    by_id = collections.defaultdict(list)
    for r in pool_rows:
        by_id[r["id"]].append(r)
    kinds = sorted({K.kind_of(items[i]) for i in by_id})
    rep = {}
    for kind in kinds:
        ids = sorted(i for i in by_id if K.kind_of(items[i]) == kind)
        rows = [r for i in ids for r in by_id[i]]
        modes = collections.Counter()
        exact = 0
        lett = K.lettered(items[ids[0]]) if ids else False
        if lett:
            for r in rows:
                m = K.answer_mode(items[r["id"]], r)
                modes[m] += 1
                if m == "content" and items[r["id"]]["answer"][1] in K.content_letters(items[r["id"]], r["pred"]):
                    exact += 1
        rep[kind] = {"puzzles": len(ids), "answers": len(rows), "acc": sum(map(K.passes, rows)) / max(len(rows), 1),
                     "lettered": lett, "modes": dict(modes), "content_gold": exact}
    lettered_answers = sum(v["answers"] for v in rep.values() if v["lettered"])
    content = sum(v["modes"].get("content", 0) for v in rep.values())
    gold = sum(v["content_gold"] for v in rep.values())
    tot = {"kinds": len(kinds), "lettered_answers": lettered_answers, "content_mode": content, "content_gold": gold,
           "content_share": content / max(lettered_answers, 1), "gold_share_of_content": gold / max(content, 1),
           "gold_rate": gold / max(lettered_answers, 1), "gold_rate_lb90": K.cp_lower(gold, lettered_answers),
           "content_share_ci90": K.cp_interval(content, lettered_answers)}
    out = {"by_kind": rep, "total": tot, "content_by_length": by_length(items, pool_rows)}
    if c1 is not None:
        out["c1_topup"] = topup_plan(out, c1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=K.CASE)
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--out", default=str(K.OUT))
    a = ap.parse_args()
    from wsp import data  # noqa: PLC0415
    runs = Path(a.runs_dir or Path(os.environ.get("WSP_WORK", ".")) / "runs" / a.case)
    items = data.by_id()
    pool_rows = K.read_jsonl(runs / "base__pool.jsonl")
    gates = K.load_gates()
    rep = diagnose(items, pool_rows, gates["c1"])
    neg = runs / "base__neg.jsonl"
    if neg.exists():
        nr = K.read_jsonl(neg)
        rep["negatives"] = {s: {"answers": sum(r["source"] == s for r in nr),
                                "passing": sum(K.passes(r) for r in nr if r["source"] == s)}
                            for s in sorted({r["source"] for r in nr})}
    K.write_json(Path(a.out) / "diag.json", rep)
    print(f"{'kind':42s} {'acc':>6s}  lettered: letter content gold cut open nobox")
    for k, v in rep["by_kind"].items():
        m = v["modes"]
        print(f"{k:42s} {100 * v['acc']:6.1f}  "
              + (f"{m.get('letter', 0):6d} {m.get('content', 0):7d} {v['content_gold']:4d} {m.get('cut', 0):3d} "
                 f"{m.get('open', 0):4d} {m.get('nobox', 0):5d}" if v["lettered"] else "(not lettered)"))
    print("content in the box by answer length:", json.dumps(rep["content_by_length"]))
    print("top-up:", json.dumps(rep["c1_topup"]))
    print(json.dumps(rep["total"]))


if __name__ == "__main__":
    main()
