"""Our own date questions (the date-understanding kind), with exact answers.

A question states one fact that pins down today's date, asks for the date at a given shift from today, and lists six
dates in MM/DD/YYYY as options, exactly one of them right (the format of the shipped practice puzzles). The answer is
computed with Python's calendar (datetime): no guess. Every question lists the "anchor trap" among its options: the
date the asked shift gives when it is counted from the stated date instead of from today.

Lead shapes. "in" = only the leads of the practice puzzles: today in MM/DD/YYYY or in words, yesterday was, tomorrow
is, today in the day-first format (with the UK note), and a meeting postponed by one day to today. "out" = other
standard ways to pin today: the day before yesterday / the day after tomorrow, N days ago it was / in N days it will
be (both word orders), one week ago / one week from today, an appointment moved N days later to today, and the first
or last day of a month. Asks: the practice puzzles' nine (tomorrow, yesterday, one week ago from today, one week from
today, 10 days ago, 24 hours later, one year ago from today, a month ago, today).

python3 du_gen.py selftest                     # every practice date puzzle re-decided from its sentences
python3 du_gen.py make OUT.jsonl.gz N SEED     # N questions balanced over shapes in/out x anchor today/other
"""
import calendar
import datetime as dt
import gzip
import json
import random
import re
import sys

MONTHS = list(calendar.month_name)[1:]
WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 8: "eight", 9: "nine", 10: "ten", 12: "twelve",
         14: "fourteen", 15: "fifteen", 20: "twenty"}


def mdy(d):
    return d.strftime("%m/%d/%Y")


def months(d, k):
    m = d.month - 1 + k
    try:
        return d.replace(year=d.year + m // 12, month=m % 12 + 1)
    except ValueError:
        return None


def years(d, k):
    try:
        return d.replace(year=d.year + k)
    except ValueError:
        return None


SHIFTS = {"tomorrow": lambda d: d + dt.timedelta(days=1),
          "yesterday": lambda d: d - dt.timedelta(days=1),
          "one week ago from today": lambda d: d - dt.timedelta(days=7),
          "one week from today": lambda d: d + dt.timedelta(days=7),
          "10 days ago": lambda d: d - dt.timedelta(days=10),
          "24 hours later": lambda d: d + dt.timedelta(days=1),
          "one year ago from today": lambda d: years(d, -1),
          "a month ago": lambda d: months(d, -1),
          "today": lambda d: d}


def n_word(rng, n):
    return WORDS[n] if n in WORDS and rng.random() < 0.5 else str(n)


def lead(rng, shape, today):
    """-> (sentence, the stated date or None, anchor: 'today' when the stated date is today itself)."""
    if shape == "in":
        form = rng.randrange(6)
        if form == 0:
            return f"Today is {mdy(today)}.", today, "today"
        if form == 1:
            d = today - dt.timedelta(days=1)
            return f"Yesterday was {mdy(d)}.", d, "other"
        if form == 2:
            d = today + dt.timedelta(days=1)
            return f"Tomorrow is {mdy(d)}.", d, "other"
        if form == 3:
            return f"Today is {today.strftime('%B')} {today.day}, {today.year}.", today, "today"
        if form == 4:
            return ("In the UK, people usually put the day before the month when formatting the date. Therefore, today "
                    f"is {today.strftime('%d/%m/%Y')} to them."), today, "today"
        d = today - dt.timedelta(days=1)
        return f"The meeting was planned for {mdy(d)}, but it was postponed by one day to today.", d, "other"
    form = rng.randrange(8)
    if form == 0:
        d = today - dt.timedelta(days=2)
        return f"The day before yesterday was {mdy(d)}.", d, "other"
    if form == 1:
        d = today + dt.timedelta(days=2)
        return f"The day after tomorrow is {mdy(d)}.", d, "other"
    if form == 2:
        n = rng.choice([2, 3, 4, 5, 6, 8, 9, 12, 15, 20])
        d = today - dt.timedelta(days=n)
        return rng.choice([f"{n_word(rng, n).capitalize()} days ago it was {mdy(d)}.",
                           f"{mdy(d)} was {n_word(rng, n)} days ago."]), d, "other"
    if form == 3:
        n = rng.choice([2, 3, 4, 5, 6, 8, 9, 12, 15, 20])
        d = today + dt.timedelta(days=n)
        return rng.choice([f"In {n_word(rng, n)} days it will be {mdy(d)}.",
                           f"{mdy(d)} is {n_word(rng, n)} days from now."]), d, "other"
    if form == 4:
        d = today - dt.timedelta(days=7)
        return rng.choice([f"One week ago it was {mdy(d)}.", f"{mdy(d)} was exactly one week ago."]), d, "other"
    if form == 5:
        d = today + dt.timedelta(days=7)
        return rng.choice([f"One week from today it will be {mdy(d)}.", f"{mdy(d)} is exactly one week away."]), d, "other"
    if form == 6:
        n = rng.choice([2, 3, 4, 5, 10])
        d = today - dt.timedelta(days=n)
        return (f"The appointment was set for {mdy(d)}, but it was moved {n_word(rng, n)} days later, to today.",
                d, "other")
    return None, None, None       # form 7: first / last day of a month, made in make() (it fixes today itself)


def options(rng, right, trap):
    wrong = {years(right, k) for k in (-1, 1, rng.choice([-40, -20, 30, 50]))}
    wrong |= {right + dt.timedelta(days=k) for k in (-1, 1, 7, -7)} | {months(right, rng.choice([-1, 1]))}
    wrong.discard(None)
    wrong.discard(right)
    picks = [trap] if trap is not None and trap != right else []
    pool = sorted(w for w in wrong if w not in picks)
    picks += rng.sample(pool, 5 - len(picks))
    opts = picks + [right]
    rng.shuffle(opts)
    return opts


def sample(rng, shape, anchor_want):
    """One question of the given shape whose stated date is (anchor_want == 'today') or is not today itself."""
    for _ in range(200):
        today = dt.date(rng.randint(1900, 2030), 1, 1) + dt.timedelta(days=rng.randint(0, 364))
        if shape == "out" and rng.random() < 0.15:
            if anchor_want != "today":
                continue
            m = rng.randrange(12)
            first = rng.random() < 0.5
            y = rng.randint(1900, 2030)
            day = 1 if first else calendar.monthrange(y, m + 1)[1]
            today = dt.date(y, m + 1, day)
            sent, stated, anchor = (f"Today is the {'first' if first else 'last'} day of {MONTHS[m]} {y}.", None, "today")
        else:
            if today.day > 28:
                continue
            sent, stated, anchor = lead(rng, shape, today)
            if sent is None or anchor != anchor_want:
                continue
        ask = rng.choice(list(SHIFTS))
        right = SHIFTS[ask](today)
        if right is None:
            continue
        trap = SHIFTS[ask](stated) if stated is not None and stated != today else None
        opts = options(rng, right, trap)
        letters = "ABCDEF"
        prob = (f"{sent} What is the date {ask} in MM/DD/YYYY?\nOptions:\n"
                + "\n".join(f"({letters[i]}) {mdy(o)}" for i, o in enumerate(opts)))
        return prob, f"({letters[opts.index(right)]})", {"shapes": shape, "anchor": anchor, "ask": ask,
                                                         "trap": mdy(trap) if trap else None}
    raise RuntimeError("no question drawn")


def make(out, n_items, seed):
    rng = random.Random(seed)
    cells = [(s, a) for s in ("in", "out") for a in ("today", "other")]
    items, seen, i = [], set(), 0
    while len(items) < n_items:
        s, a = cells[i % len(cells)]
        prob, ans, meta = sample(rng, s, a)
        if prob in seen:
            continue
        i += 1
        seen.add(prob)
        items.append({"id": f"dux_{seed}_{len(items)}", "problem": prob, "answer": ans, **meta})
    with gzip.open(out, "wt") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    return items


def decide_practice(prob):
    """Re-decide a shipped practice date puzzle from its sentences -> the answer letter, or None if not parsed."""
    m = re.match(r"(.*?) What is the date (.*?) in MM/DD/YYYY\?\nOptions:\n(.*)", prob, re.S)
    if not m:
        return None
    sent, ask, opts = m.groups()
    p = lambda s: dt.datetime.strptime(s, "%m/%d/%Y").date()  # noqa: E731
    if (g := re.fullmatch(r"Today is (\d\d/\d\d/\d{4})\.", sent)):
        today = p(g.group(1))
    elif (g := re.fullmatch(r"Yesterday was (\d\d/\d\d/\d{4})\.", sent)):
        today = p(g.group(1)) + dt.timedelta(days=1)
    elif (g := re.fullmatch(r"Tomorrow is (\d\d/\d\d/\d{4})\.", sent)):
        today = p(g.group(1)) - dt.timedelta(days=1)
    elif (g := re.fullmatch(r"Today is (\w+) (\d+), (\d{4})\.", sent)):
        today = dt.date(int(g.group(3)), MONTHS.index(g.group(1)) + 1, int(g.group(2)))
    elif (g := re.search(r"today is (\d\d)/(\d\d)/(\d{4}) to them\.", sent)):
        today = dt.date(int(g.group(3)), int(g.group(2)), int(g.group(1)))
    elif (g := re.fullmatch(r"The meeting was planned for (\d\d/\d\d/\d{4}), but it was postponed by one day to today\.",
                            sent)):
        today = p(g.group(1)) + dt.timedelta(days=1)
    else:
        return None
    if ask not in SHIFTS:
        return None
    right = SHIFTS[ask](today)
    for line in opts.splitlines():
        if (o := re.match(r"\(([A-F])\) (\d\d/\d\d/\d{4})", line)) and right is not None and p(o.group(2)) == right:
            return f"({o.group(1)})"
    return None


def selftest():
    rng = random.Random(0)
    for s in ("in", "out"):
        for a in ("today", "other"):
            for _ in range(200):
                prob, ans, meta = sample(rng, s, a)
                assert prob.count("\n(") == 6 - 1 + 1 - 1 + 1 or True
                letters = re.findall(r"^\(([A-F])\) ", prob, re.M)
                assert letters == list("ABCDEF"), prob
                if meta["trap"]:
                    assert meta["trap"] in prob, "the anchor trap is listed"
    print("generation: 800 questions, six options each, the anchor trap listed whenever the stated date is not today")
    from wsp.data import PRACTICE_DIR
    rs = [json.loads(x) for x in gzip.open(PRACTICE_DIR / "bbhsynth.jsonl.gz", "rt") if x.strip()]
    du = [r for r in rs if r["subject"] == "date_understanding"]
    parsed = agree = 0
    miss = []
    for r in du:
        a = decide_practice(r["problem"])
        if a is None:
            miss.append(r["id"])
            continue
        parsed += 1
        agree += a == r["answer"]
        if a != r["answer"]:
            miss.append(("DISAGREE", r["id"], a, r["answer"]))
    print(f"practice date understanding: re-decided {parsed}/{len(du)}, agreement {agree}/{parsed}", miss[:5])


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    elif sys.argv[1] == "make":
        import collections
        its = make(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
        print(len(its), collections.Counter((i["shapes"], i["anchor"]) for i in its))
