"""dwide: date puzzles wider than the toolkit's practice puzzles, written and solved by a program.

    .venv/bin/python recipe/settle/dwide.py [--per 60] [--seed 11] [--out s198dw] [--families ...] [--prefix dwide]
                                           [--source bbhsynth] [--avoid SET ...]

Why: the toolkit's practice date puzzles (wsp.puzzles.date_understanding) state today's date in one sentence on a
day no later than the 28th and ask for one fixed shift; a model that answers all of them can still slip when the date
has to be worked out first or the shift crosses the end of a month or a year. This set is written from what makes
calendar arithmetic hard, family by family, --per puzzles each:

  toolkit   the toolkit's own program with new seeds (the control)
  edge      today stated plainly on an edge of the calendar (the last days of a month or a year, the first days of
            March, the leap day), and a shift of days or weeks across it
  derive    today is not stated: it follows from another date and a number of days in a short story of our own
            (a parcel, a library book, a warranty, a ticket, a logbook)
  years     today follows from a date and a number of whole years (an opening, a birthday, a lease)
  weekday   today is the n-th given weekday of a month whose first day's weekday is stated
  format    today stated in another way of writing a date (2019-03-05, 5 March 2019, the 5th of March 2019, ...)
  two       a plainly stated today and a shift of two steps (the day after tomorrow, three weeks ago, a week and two
            days from today, ...)

--workings FILE also writes, for every puzzle of our own families, a written working (working(): today pinned down
from the story, the shift walked through the calendar month by month with every month's length, the format, the
options one by one) as an answer row for a likelihood fit: the thinking, its closing mark and a short visible answer,
in the layout of the model's own good answers to date puzzles.

Every puzzle asks for a date in MM/DD/YYYY among six options built as the toolkit builds them (a day, a week, a month
or a year off, day and month swapped), so a puzzle of this set looks like a practice puzzle. The stories, the names
and the wording are this program's own; no benchmark question was read to write them, and every puzzle is checked
against the toolkit's fingerprints of the benchmark questions (wsp.data.bench_fingerprints), as the toolkit checks its
own. Writes recipe/var/fastcheck/sets/OUT.jsonl (the toolkit's item format: task "exact", the answer an option letter;
"family" names the form) and recipe/settle/sets/OUT.meta.json. Shifts by a month or a year are asked only where the
same day exists.
"""
import argparse
import calendar
import datetime
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "external" / "WeightSpaceProgramming"))
from wsp import data, puzzles  # noqa: E402  (the toolkit's option layout, its generator and its fingerprint check)

FAMILIES = ("toolkit", "edge", "derive", "years", "weekday", "format", "two")
# story forms added 2026-12-01 (today is worked out from what a sentence says about another date or time; the
# question as in the other families, "24 hours later" added); not in FAMILIES, so the sets written before stay the same:
#   belief     someone thought today was one date, but it is in fact a number of days later or earlier
#   ago        a date and how long ago it was ("It was ... 9 days ago", "A week ago it was ...")
#   hours      a moment a number of hours away (a new year beginning, a midnight, in 12 to 84 hours)
#   delay      an event planned for one date and moved by some days to today (delayed, postponed, moved up)
#   anniv      a wedding or a founding day and today its n-th anniversary (the date written out)
#   yearday    today named by its place in the year (the first or last day of a year, New Year's Eve, Christmas Eve,
#              Halloween, the n-th day of a year)
#   daybefore  the day before yesterday, the day after tomorrow, yesterday or tomorrow, the date written out
STORY_FAMILIES = ("belief", "ago", "hours", "delay", "anniv", "yearday", "daybefore")
DAY = datetime.timedelta(days=1)
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
ORD = ("first", "second", "third", "fourth")
PEOPLE = ("Tamsin", "Oleg", "Priya", "Mateo", "Ingrid", "Kofi", "Yuki", "Darius", "Leonie", "Arvid")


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


SHIFTS = {"tomorrow": lambda d: d + DAY, "yesterday": lambda d: d - DAY,
          "one week ago from today": lambda d: d - 7 * DAY, "one week from today": lambda d: d + 7 * DAY,
          "10 days ago": lambda d: d - 10 * DAY, "10 days from today": lambda d: d + 10 * DAY,
          "a month ago": lambda d: months(d, -1), "one year ago from today": lambda d: years(d, -1), "today": lambda d: d}
DAY_SHIFTS = ("tomorrow", "yesterday", "one week ago from today", "one week from today", "10 days ago",
              "10 days from today")
STORY_SHIFTS = dict(SHIFTS, **{"24 hours later": lambda d: d + DAY})
TWO = {"the day after tomorrow": lambda d: d + 2 * DAY, "the day before yesterday": lambda d: d - 2 * DAY,
       "three weeks ago": lambda d: d - 21 * DAY, "two weeks from today": lambda d: d + 14 * DAY,
       "a week and two days from today": lambda d: d + 9 * DAY, "a week and a day ago": lambda d: d - 8 * DAY,
       "two months from today": lambda d: months(d, 2), "two years ago from today": lambda d: years(d, -2),
       "a year and a day from today": lambda d: (years(d, 1) or d) + DAY if years(d, 1) else None}


def a_day(rng, lo=1900, hi=2030):
    return datetime.date(rng.randint(lo, hi), 1, 1) + datetime.timedelta(days=rng.randint(0, 364))


def edge_day(rng):
    y = rng.randint(1900, 2030)
    kind = rng.randrange(6)
    if kind == 0:
        return datetime.date(y, 12, rng.choice([29, 30, 31]))
    if kind == 1:
        return datetime.date(y, 1, rng.choice([1, 2, 3]))
    if kind == 2:                                   # the end of February, leap years as often as not
        y = rng.choice([x for x in range(1904, 2029, 4)]) if rng.random() < 0.5 else y
        return datetime.date(y, 2, calendar.monthrange(y, 2)[1] - rng.choice([0, 1]))
    if kind == 3:
        return datetime.date(y, 3, rng.choice([1, 2, 3]))
    m = rng.randint(1, 12)
    if kind == 4:
        return datetime.date(y, m, calendar.monthrange(y, m)[1] - rng.choice([0, 0, 1]))
    return datetime.date(y, m, rng.choice([1, 2]))


def plain(rng, today):
    return rng.choice([f"Today is {mdy(today)}.", f"Today is {today.strftime('%B')} {today.day}, {today.year}."])


def written(rng, d):
    n = d.day
    th = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return rng.choice([d.strftime("%Y-%m-%d"), f"{n} {d.strftime('%B')} {d.year}", f"the {n}{th} of {d.strftime('%B')} {d.year}",
                       f"{d.strftime('%B')} {n}{th}, {d.year}", f"{d.strftime('%A')}, {n} {d.strftime('%b')} {d.year}"])


def story_lead(rng, family):
    """The story families (STORY_FAMILIES) -> (the story, today, how): how is ("days", date, k) with today = date + k,
    or ("plain",) where today is named outright (hours, yearday)."""
    who, who2 = rng.sample(PEOPLE, 2)
    if family == "belief":
        today, k = a_day(rng), rng.choice([1, 1, 1, 2, 2, 3, 7])
        later = rng.random() < 0.6
        thought = today - k * DAY if later else today + k * DAY
        side = "later" if later else "earlier"
        days = f"{k} day{'s' if k != 1 else ''}"
        return rng.choice([
            f"{who} thought today was {mdy(thought)}, but today is in fact {today.strftime('%b')} {today.day}, which is {days} {side}.",
            f"{who} thought today was {mdy(thought)}, but it is in fact {days} {side} than that.",
            f"{who} wrote {long(thought)} on a form, thinking it was today's date, but today is actually {days} {side}."]), \
            today, ("days", thought, k if later else -k)
    if family == "ago":
        today, k = a_day(rng), rng.choice([2, 3, 5, 7, 7, 9, 10, 14, 21, 30])
        d = today - k * DAY
        if k in (7, 14, 21) and rng.random() < 0.5:
            span = {7: "A week", 14: "Two weeks", 21: "Three weeks"}[k]
            return f"{span} ago it was {mdy(d)}.", today, ("days", d, k)
        return rng.choice([f"It was {long(d)} {k} days ago.", f"Exactly {k} days ago the calendar showed {mdy(d)}.",
                           f"{who}'s diary entry from {k} days ago is dated {long(d)}."]), today, ("days", d, k)
    if family == "hours":
        h = rng.choice([12, 36, 60, 84])
        back = -(-h // 24)                            # the day the moment h hours before midnight falls on
        if rng.random() < 0.5:
            y = rng.randint(1900, 2030)
            today = datetime.date(y, 1, 1) - back * DAY
            return rng.choice([f"{y} is coming in {h} hours.", f"The year {y} begins in {h} hours.",
                               f"In {h} hours it will be New Year's Day of {y}."]), today, ("plain",)
        d = a_day(rng)
        today = d - back * DAY
        return rng.choice([f"In {h} hours it will be midnight at the start of {long(d)}.",
                           f"{who}'s flight leaves at midnight at the start of {mdy(d)}, {h} hours from now."]), today, ("plain",)
    if family == "delay":
        d, k = a_day(rng), rng.choice([1, 1, 2, 3, 5, 7])
        days = f"{k} day{'s' if k != 1 else ''}" if k != 7 else "a week"
        if rng.random() < 0.65:
            return rng.choice([f"The concert was planned for {mdy(d)}, but it was delayed by {days} to today.",
                               f"{who}'s appointment, set for {long(d)}, was postponed by {days} and is today."]), \
                d + k * DAY, ("days", d, k)
        return rng.choice([f"The meeting was planned for {mdy(d)}, but it was moved up by {days} to today.",
                           f"The match, set for {long(d)}, was brought forward by {days} and is played today."]), \
            d - k * DAY, ("days", d, -k)
    if family == "anniv":
        while True:
            start, n = a_day(rng, 1900, 2015), rng.choice([1, 2, 3, 5, 10, 15, 20, 25])
            today = years(start, n)
            if today is not None and start.day <= 28:
                break
        return rng.choice([f"{who} and {who2} married on {long(start)}. Today is their {n}-year anniversary.",
                           f"The museum was founded on {long(start)}, and today is its {n}-year anniversary."]), \
            today, ("years", start, n)
    if family == "yearday":
        y = rng.randint(1900, 2030)
        kind = rng.randrange(6)
        if kind == 0:
            return f"Today is the first day of {y}.", datetime.date(y, 1, 1), ("plain",)
        if kind == 1:
            return rng.choice([f"Today is the last day of {y}.", f"Today is New Year's Eve of {y}."]), datetime.date(y, 12, 31), ("plain",)
        if kind == 2:
            return f"Today is Christmas Eve of {y}.", datetime.date(y, 12, 24), ("plain",)
        if kind == 3:
            return f"Today is Halloween of {y}.", datetime.date(y, 10, 31), ("plain",)
        n = rng.randint(2, 75)
        today = datetime.date(y, 1, 1) + (n - 1) * DAY
        return f"Today is the {n}{_th(n)} day of {y}.", today, ("plain",)
    # daybefore
    today = a_day(rng)
    k = rng.choice([-2, 2, -1, 1])
    d = today + k * DAY
    say = {-2: "The day before yesterday was", 2: "The day after tomorrow will be", -1: "Yesterday was",
           1: "Tomorrow will be"}[k]
    return f"{say} {rng.choice([long(d), written(rng, d)])}.", today, ("days", d, -k)


def lead_of(rng, family):
    """-> (the story, today, how today follows from the story: ("plain",) | ("days", date, k) with today = date + k
    | ("years", date, n) | ("weekday", the 1st, weekday, n-th)) of one family."""
    if family in STORY_FAMILIES:
        return story_lead(rng, family)
    if family == "edge":
        today = edge_day(rng)
        return plain(rng, today), today, ("plain",)
    if family == "format":
        today = a_day(rng)
        return f"Today is {written(rng, today)}.", today, ("plain",)
    if family == "two":
        today = a_day(rng)
        return plain(rng, today), today, ("plain",)
    if family == "derive":
        today, k = a_day(rng), rng.choice([2, 3, 4, 5, 6, 8, 9, 11, 12, 13, 15, 20, 25, 30, 40, 45])
        past, future = today - k * DAY, today + k * DAY
        story, how = rng.choice([
            (f"A parcel was posted on {mdy(past)} and arrived today, exactly {k} days later.", ("days", past, k)),
            (f"The library book was due back on {mdy(past)}. Today it is {k} days overdue.", ("days", past, k)),
            (f"The warranty runs out on {mdy(future)}, which is {k} days from today.", ("days", future, -k)),
            (f"A ticket bought today is for a train that leaves in {k} days, on {mdy(future)}.", ("days", future, -k)),
            (f"{k} days ago the ship's logbook was dated {mdy(past)}.", ("days", past, k)),
            (f"The exhibition closes on {mdy(future)}. Counting from today, {k} days remain until then.", ("days", future, -k))])
        return story, today, how
    if family == "years":
        while True:
            start, n = a_day(rng, 1900, 2010), rng.randint(2, 20)
            today = years(start, n)
            if today is not None and start.day <= 28:
                break
        who = rng.choice(PEOPLE)
        return rng.choice([
            f"The bakery opened on {mdy(start)}. Today it has been open for exactly {n} years.",
            f"{who} was born on {mdy(start)} and turns {n} today.",
            f"A lease was signed on {mdy(start)} for {n} years to the day, and it ends today.",
            f"{who} joined the choir on {mdy(start)}. Today is the {n}-year mark of that day."]), today, ("years", start, n)
    # weekday: the n-th given weekday of a month whose first day's weekday is stated
    y, m = rng.randint(1900, 2030), rng.randint(1, 12)
    first = datetime.date(y, m, 1)
    wd, nth = rng.randrange(7), rng.randrange(4)
    today = first + ((wd - first.weekday()) % 7 + 7 * nth) * DAY
    return (f"The 1st of {first.strftime('%B')} {y} was a {WEEKDAYS[first.weekday()]}. Today is the {ORD[nth]} "
            f"{WEEKDAYS[wd]} of that month."), today, ("weekday", first, wd, nth)


def long(d):
    return f"{d.strftime('%B')} {d.day}, {d.year}"


def walk(d, k):
    """In words: k days from d (k < 0: back), month by month, with every month's length that is crossed."""
    target, cur, left, parts = d + k * DAY, d, abs(k), []
    if target.month == d.month and target.year == d.year:
        return f"{d.day} {'+' if k > 0 else '-'} {abs(k)} = {target.day}, still in {d.strftime('%B')} {d.year}"
    while (cur.month, cur.year) != (target.month, target.year):
        dim = calendar.monthrange(cur.year, cur.month)[1]
        leap = (f" ({cur.year} is {'a leap year' if calendar.isleap(cur.year) else 'not a leap year'})" if cur.month == 2 else "")
        if k > 0:
            step = dim - cur.day + 1                 # to the 1st of the next month
            parts.append(f"{cur.strftime('%B')} has {dim} days{leap}, so {step} day{'s lead' if step != 1 else ' leads'} from the "
                         f"{cur.day}{_th(cur.day)} to {(cur + step * DAY).strftime('%B')} 1")
            cur += step * DAY
        else:
            step = cur.day                           # to the last day of the month before
            prev = cur - step * DAY
            pdim = calendar.monthrange(prev.year, prev.month)[1]
            pleap = (f" ({prev.year} is {'a leap year' if calendar.isleap(prev.year) else 'not a leap year'})" if prev.month == 2 else "")
            parts.append(f"{step} day{'s' if step != 1 else ''} back from {cur.strftime('%B')} {cur.day} is "
                         f"{prev.strftime('%B')} {pdim}, the last day of {prev.strftime('%B')}{pleap}")
            cur = prev
        left -= step
    if left:
        parts.append(f"the other {left} day{'s' if left != 1 else ''} {'on' if k > 0 else 'back'} give {target.strftime('%B')} {target.day}")
    return "; ".join(parts) + (f", in {target.year}" if target.year != d.year else "")


def _th(n):
    return "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


SHIFT_DAYS = {"tomorrow": 1, "yesterday": -1, "one week ago from today": -7, "one week from today": 7, "10 days ago": -10,
              "10 days from today": 10, "24 hours later": 1, "the day after tomorrow": 2, "the day before yesterday": -2,
              "three weeks ago": -21, "two weeks from today": 14, "a week and two days from today": 9,
              "a week and a day ago": -8}
SHIFT_SAY = {"one week ago from today": "one week is 7 days", "one week from today": "one week is 7 days",
             "24 hours later": "24 hours is 1 day", "three weeks ago": "three weeks are 21 days",
             "two weeks from today": "two weeks are 14 days", "a week and two days from today": "7 + 2 = 9 days",
             "a week and a day ago": "7 + 1 = 8 days"}


def working(q):
    """The puzzle worked out as the model writes its own good answers to date puzzles (today, the shift, the format,
    the options), every step of the calendar written down -> (the thinking, the visible answer)."""
    today, how, ask, right = q["today"], q["how"], q["ask"], q["right"]
    t = ["The user asks for a date, so I work it out on the calendar step by step.", "", "1.  **Today:**"]
    if how[0] == "plain":
        t.append(f"    *   The text gives today's date: {long(today)}, which is {mdy(today)}.")
    elif how[0] == "days":
        _, d0, k = how
        t.append(f"    *   The text does not give today's date. It gives {mdy(d0)} ({long(d0)}), and today is {abs(k)} days "
                 f"{'after' if k > 0 else 'before'} that date.")
        t.append(f"    *   {walk(d0, k)}.")
        t.append(f"    *   Today is {long(today)}, which is {mdy(today)}.")
    elif how[0] == "years":
        _, d0, n = how
        t.append(f"    *   The text gives {mdy(d0)} ({long(d0)}), and today is exactly {n} years after that date: the same "
                 f"month and day, and {d0.year} + {n} = {today.year}.")
        t.append(f"    *   Today is {long(today)}, which is {mdy(today)}.")
    else:
        _, first, wd, nth = how
        off = (wd - first.weekday()) % 7
        t.append(f"    *   {first.strftime('%B')} 1 is a {WEEKDAYS[first.weekday()]}. "
                 + (f"So the first {WEEKDAYS[wd]} of the month is the 1st itself." if off == 0 else
                    f"Counting on from {WEEKDAYS[first.weekday()]}, {WEEKDAYS[wd]} comes {off} day{'s' if off != 1 else ''} "
                    f"later, so the first {WEEKDAYS[wd]} of the month is the {1 + off}{_th(1 + off)}."))
        if nth:
            t.append(f"    *   The {ORD[nth]} {WEEKDAYS[wd]} is {nth} week{'s' if nth != 1 else ''} after the first: "
                     f"{1 + off} + {7 * nth} = {today.day}.")
        t.append(f"    *   Today is {long(today)}, which is {mdy(today)}.")
    t += ["", f"2.  **The date asked for:** \"{ask}\"."]
    if ask == "today":
        t.append(f"    *   That is today itself: {long(today)}.")
    elif ask in SHIFT_DAYS:
        k = SHIFT_DAYS[ask]
        if ask in SHIFT_SAY:
            t.append(f"    *   {SHIFT_SAY[ask][0].upper()}{SHIFT_SAY[ask][1:]}, so I go {abs(k)} days {'on' if k > 0 else 'back'} from {long(today)}.")
        else:
            t.append(f"    *   That is {abs(k)} day{'s' if abs(k) != 1 else ''} {'after' if k > 0 else 'before'} {long(today)}.")
        t.append(f"    *   {walk(today, k)}.")
        t.append(f"    *   The date is {long(right)}.")
    elif "month" in ask:
        n = (right.year - today.year) * 12 + right.month - today.month
        t.append(f"    *   That is the same day of the month, {abs(n)} month{'s' if abs(n) != 1 else ''} {'later' if n > 0 else 'earlier'}: "
                 f"from {today.strftime('%B')} {today.year} to {right.strftime('%B')} {right.year}, and day {today.day} exists there.")
        t.append(f"    *   The date is {long(right)}.")
    elif ask == "a year and a day from today":
        mid = years(today, 1)
        t.append(f"    *   First one year on: the same month and day in {mid.year}, {long(mid)}. Then one more day.")
        t.append(f"    *   {walk(mid, 1)}.")
        t.append(f"    *   The date is {long(right)}.")
    else:
        n = right.year - today.year
        t.append(f"    *   That is the same month and day, {abs(n)} year{'s' if abs(n) != 1 else ''} {'later' if n > 0 else 'earlier'}: "
                 f"{today.year} {'+' if n > 0 else '-'} {abs(n)} = {right.year}.")
        t.append(f"    *   The date is {long(right)}.")
    t += ["", f"3.  **In MM/DD/YYYY:** month {right.month:02d}, day {right.day:02d}, year {right.year}: {mdy(right)}.", "",
          "4.  **The options:**"]
    letter = None
    for i, c in enumerate(q["choices"]):
        L = puzzles.LETTERS[i]
        if c == mdy(right):
            letter = L
            t.append(f"    *   ({L}) {c} - this is the date.")
        else:
            t.append(f"    *   ({L}) {c} - not it.")
    t += ["", f"The date {ask} is {mdy(right)}: option ({letter})."]
    visible = (f"Today is {long(today)}. The date {ask} is {long(right)}, which is {mdy(right)} in MM/DD/YYYY: option "
               f"({letter}).\n\n\\boxed{{{letter}}}")
    return "\n".join(t), visible


def puzzle(rng, family, full=False):
    """One puzzle of a family -> (problem, answer); full: also its structure (for the written working)."""
    while True:
        lead, today, how = lead_of(rng, family)
        if family == "two":
            ask = rng.choice(list(TWO))
            right = TWO[ask](today)
        elif family == "edge":
            ask = rng.choice(DAY_SHIFTS)
            right = SHIFTS[ask](today)
        elif family in STORY_FAMILIES:
            ask = rng.choice(list(STORY_SHIFTS))
            right = STORY_SHIFTS[ask](today)
        else:
            ask = rng.choice(list(SHIFTS))
            right = SHIFTS[ask](today)
        if right is None or not 1800 < right.year < 2200:
            continue
        wrong = {years(right, k) for k in (-1, 1, rng.choice([-40, -20, 30, 50]))}
        wrong |= {right + k * DAY for k in (-1, 1, 7, -7, 2, -2)} | {months(right, rng.choice([-1, 1])), today}
        if right.day <= 12 and right.day != right.month:
            wrong.add(right.replace(month=right.day, day=right.month))
        wrong -= {right, None}
        if len(wrong) < 5:
            continue
        choices = [mdy(d) for d in rng.sample(sorted(wrong), 5)] + [mdy(right)]
        rng.shuffle(choices)
        problem, answer = puzzles._choice(f"{lead} What is the date {ask} in MM/DD/YYYY?", choices, mdy(right))
        if full:
            return problem, answer, {"today": today, "how": how, "ask": ask, "right": right, "choices": choices}
        return problem, answer


def make(per, seed, families=FAMILIES, prefix="dwide", source="bbhsynth", avoid=()):
    fps, rows, seen = data.bench_fingerprints(), [], set(avoid)
    for fam in families:
        rng, n = random.Random(f"dwide:{seed}:{fam}"), 0
        while n < per:
            if fam == "toolkit":
                (problem, answer), q = puzzles.date_understanding(rng), None
            else:
                problem, answer, q = puzzle(rng, fam, full=True)
            f = data.fingerprint(problem)
            if f in fps or f in seen:
                continue
            seen.add(f)
            rows.append({"id": f"{prefix}_{fam}_{n}", "source": source, "task": "exact", "subject": "date_understanding",
                         "family": fam, "problem": problem, "answer": answer})
            if q is not None:
                structures[rows[-1]["id"]] = q
            n += 1
    return rows


structures = {}   # id -> the structure of the puzzles made in this process (for their written workings)


def working_rows(rows):
    """The puzzles' written workings as answer rows for a likelihood fit (wsp.fit --objective sft): the text a model
    would generate (the thinking, its closing mark, the visible answer), marked right and finished. The toolkit's own
    form has no structure here and gets no row."""
    out = []
    for r in rows:
        q = structures.get(r["id"])
        if q is None:
            continue
        thinking, visible = working(q)
        text = thinking + "\n\n</think>\n\n" + visible
        out.append({"id": r["id"], "k": 0, "source": r["source"], "gold": r["answer"], "pred": r["answer"], "correct": True,
                    "cut": False, "think_closed": True, "finish": "stop", "kind": "correct", "tail_dup": 0.0,
                    "n_tokens": len(text) // 3, "text": text})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=60)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="s198dw")
    ap.add_argument("--families", nargs="+", default=list(FAMILIES), help=f"also: {' '.join(STORY_FAMILIES)}")
    ap.add_argument("--prefix", default="dwide")
    ap.add_argument("--source", default="bbhsynth")
    ap.add_argument("--avoid", nargs="*", default=[])
    ap.add_argument("--workings", help="also write the puzzles' written workings as fit rows (a .jsonl.gz)")
    a = ap.parse_args()
    sets_dir = ROOT / "recipe" / "var" / "fastcheck" / "sets"
    avoid = {data.fingerprint(json.loads(x)["problem"]) for n in a.avoid
             for x in (sets_dir / f"{n}.jsonl").read_text(encoding="utf-8").split("\n") if x.strip()}
    rows = make(a.per, a.seed, tuple(a.families), a.prefix, a.source, avoid)
    (sets_dir / f"{a.out}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta = {"set": a.out, "per": a.per, "seed": a.seed, "items": len(rows), "prefix": a.prefix, "source": a.source,
            "avoid": a.avoid, "by_family": dict(Counter(r["family"] for r in rows)),
            "answers": dict(sorted(Counter(r["answer"] for r in rows).items()))}
    if a.workings:
        import gzip  # noqa: PLC0415
        wr = working_rows(rows)
        Path(a.workings).parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(a.workings, "wt", encoding="utf-8") as f:
            for r in wr:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        meta["workings"] = len(wr)
    (Path(__file__).resolve().parent / "sets").mkdir(exist_ok=True)
    (Path(__file__).resolve().parent / "sets" / f"{a.out}.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
