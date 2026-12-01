"""rows: the fit rows of this method from models' answers (derive/genx.py output), CPU only.

    python derive/rows.py revert CHAMPION_ANSWERS.jsonl.gz OUT.jsonl.gz       the revert's rows
    python derive/rows.py hold START_ANSWERS.jsonl.gz OUT.jsonl.gz            the hold
    python derive/rows.py pairs REVERT_ANSWERS.jsonl.gz ITEMS.jsonl OUT.jsonl.gz [SOURCE]   the date pairs
                                                     (SOURCE: the rows' source, default dwide; sci for the science
                                                     layer, whose items have no dates: their pairs are all counter pairs)

revert: the champion's right answers (graded right, thinking closed, not cut), at most two a puzzle.
hold:   the start's right answers to the hold items; a maths answer only when at most 12,000 tokens (a longer one,
        with its prompt, would exceed the fit's --max-len of 16,000 and drop out of the hold unseen).
pairs:  from the revert model's four answers to each date pair puzzle, each pair a right answer against a wrong one of
        the same puzzle, at most two a puzzle:
          day      a "Tomorrow is" / "Yesterday was" puzzle: right against an answer one or two days off (the day
                   counted from the stated date instead of today);
          counter  a puzzle whose stated date is today or is worked out: right against any wrong option (the
                   over-shifted answers among them): together with the day pairs the preference reads "count from
                   today", not "move off the stated date";
          letter   any date puzzle: an answer that boxes the right date's text instead of its option letter (the grader
                   takes only the letter), against the same answer with that box set to the letter. Both rows carry
                   the shared prefix (prefix_chars) and their own group (from_k), so the pair's credit is the box.
Prints the counts. Practice puzzles and the models' own answers only.
"""
import datetime as dt
import gzip
import json
import random
import re
import sys
from collections import Counter


def load(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def save(rows, path):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def ok(r):
    return bool(r.get("correct")) and not r.get("cut") and bool(r.get("think_closed"))


def options(problem):
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"\(([A-F])\) ([^\n]+)", problem)}


def as_date(s):
    m = re.fullmatch(r"(\d\d)/(\d\d)/(\d{4})", s or "")
    try:
        return dt.date(int(m.group(3)), int(m.group(1)), int(m.group(2))) if m else None
    except ValueError:
        return None


def letter_of(pred):
    m = re.match(r"\s*(?:\\text\{)?\s*\(?([A-F])\b", pred or "")
    return m.group(1) if m else None


def days_off(r, item):
    o = options(item["problem"])
    g, p = as_date(o.get(item["answer"].strip("()"))), as_date(o.get(letter_of(r.get("pred")) or ""))
    return bool(g and p) and 1 <= abs((p - g).days) <= 2


def repair(r, item):
    """The answer with its last boxed date set to the right option's letter, or None (see the module's letter pairs)."""
    if ok(r) or r.get("cut") or not r.get("think_closed") or "</think>" not in r.get("text", ""):
        return None
    want = options(item["problem"]).get(item["answer"].strip("()"))
    head, vis = r["text"].rsplit("</think>", 1)
    boxes = list(re.finditer(r"\\boxed\{([^{}]*)\}", vis))
    if not boxes or not want or want not in boxes[-1].group(1) or letter_of(boxes[-1].group(1)):
        return None
    b = boxes[-1]
    cut = len(head) + len("</think>") + b.start()
    text = head + "</think>" + vis[:b.start()] + "\\boxed{" + item["answer"] + "}" + vis[b.end():]
    return text, cut


def anchor(problem):
    first = problem.split(".")[0]
    return first.startswith("Tomorrow") or first.startswith("Yesterday")


def main():
    cmd = sys.argv[1]
    if cmd == "revert":
        rows, by = load(sys.argv[2]), {}
        for r in rows:
            if ok(r) and len(by.setdefault(r["id"], [])) < 2:
                by[r["id"]].append(r)
        out = [r for rs in by.values() for r in rs]
        save(out, sys.argv[3])
        print(json.dumps({"revert_rows": len(out), "puzzles": len(by), "of_answers": len(rows),
                          "by_source": dict(Counter(r.get("source") for r in out))}))
    elif cmd == "hold":
        rows = load(sys.argv[2])
        out = [r for r in rows if ok(r) and not (r.get("source") == "math" and r["n_tokens"] > 12000)]
        save(out, sys.argv[3])
        print(json.dumps({"hold_rows": len(out), "of_answers": len(rows), "by_source": dict(Counter(r.get("source") for r in out))}))
    elif cmd == "pairs":
        rows = load(sys.argv[2])
        items = {r["id"]: r for r in load(sys.argv[3])}
        src = sys.argv[5] if len(sys.argv) > 5 else "dwide"
        rng, by, out, n = random.Random(7), {}, [], Counter()
        for r in rows:
            by.setdefault(r["id"], []).append(r)
        for i in sorted(by):
            it = items[i]
            win = [r for r in by[i] if ok(r)]
            closed = [r for r in by[i] if not r.get("correct") and not r.get("cut") and r.get("think_closed")]
            lose = [r for r in closed if days_off(r, it)] if anchor(it["problem"]) else [r for r in closed if letter_of(r.get("pred"))]
            if win and lose:
                rng.shuffle(win); rng.shuffle(lose)
                k = min(2, len(win), len(lose))
                out += [w | {"source": src} for w in win[:k]] + [l | {"source": src, "correct": False} for l in lose[:k]]
                n["day pairs" if anchor(it["problem"]) else "counter pairs"] += k
            for r in closed:
                fixed = repair(r, it)
                if fixed:
                    text, cut = fixed
                    tag = f"box:{r['k']}"
                    out.append(r | {"text": text, "pred": it["answer"], "correct": True, "source": src, "from_k": tag, "prefix_chars": cut})
                    out.append(r | {"source": src, "correct": False, "from_k": tag, "prefix_chars": cut})
                    n["letter pairs"] += 1
        save(out, sys.argv[4])
        print(json.dumps({"rows": len(out), **n, "puzzles": len({r["id"] for r in out})}))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
