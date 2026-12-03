"""kx_gen.py: puzzles of eleven kinds, each in two shapes, every answer exact. The in/out-shape design (generated
puzzles with exact answers, to show what the practice shapes cannot) follows 0009627721-0031; the kinds, the out shapes
and the readers here are new.

  in   the toolkit's own practice shape (`wsp.puzzles`, called unchanged with our seed)
  out  other shapes of the same kind, written here: longer or deeper items, other sentence orders, other
       references, other layouts of the same drawing

Every item of every kind but geometric shapes is decided twice: by the program that writes it (its own state) and
again from its text alone by the reader of its kind (`decide`); an item whose two decisions differ is an error
(`python kx_gen.py selftest` checks both shapes, and every shipped practice puzzle of the ten kinds with a reader, from
its text). Geometric shapes has no reader: its "out" puzzle is the toolkit's drawing with its sides re-written, and its
answer is the toolkit program's.

Kinds: boolean_expressions, multistep_arithmetic_two, web_of_lies, navigate, object_counting, word_sorting,
hyperbaton, geometric_shapes, temporal_sequences, tracking_shuffled_objects_{five,seven}_objects.
"""
import gzip
import itertools
import json
import math
import random
import re
import sys

from wsp import puzzles as P

KINDS = ["boolean_expressions", "multistep_arithmetic_two", "web_of_lies", "navigate", "object_counting",
         "word_sorting", "hyperbaton", "geometric_shapes", "temporal_sequences",
         "tracking_shuffled_objects_five_objects", "tracking_shuffled_objects_seven_objects"]


# --- boolean expressions -------------------------------------------------------------------------------------------

def boolean_out(rng):
    """Deeper and longer: depth 3, 6-9 values, runs of up to three nots."""
    def expr(depth):
        if depth == 0 or rng.random() < 0.15:
            s = rng.choice(["True", "False"])
        else:
            s = f"{expr(depth - 1)} {rng.choice(['and', 'or'])} {expr(depth - 1)}"
            if rng.random() < 0.6:
                s = f"( {s} )"
        return "not " * rng.choice([0, 0, 1, 1, 2, 3]) + s
    while True:
        s = expr(3)
        if 6 <= sum(s.count(v) for v in ("True", "False")) <= 9:
            return f"{s} is", str(_bool(s))


def _bool(s):
    toks = s.replace("(", " ( ").replace(")", " ) ").split()
    pos = 0

    def atom():
        nonlocal pos
        t = toks[pos]
        if t == "not":
            pos += 1
            return not atom()
        if t == "(":
            pos += 1
            v = disj()
            pos += 1
            return v
        pos += 1
        return t == "True"

    def conj():
        nonlocal pos
        v = atom()
        while pos < len(toks) and toks[pos] == "and":
            pos += 1
            w = atom()
            v = v and w
        return v

    def disj():
        nonlocal pos
        v = conj()
        while pos < len(toks) and toks[pos] == "or":
            pos += 1
            w = conj()
            v = v or w
        return v
    return disj()


# --- arithmetic ----------------------------------------------------------------------------------------------------

def arithmetic_out(rng):
    """Three bracketed groups, or two whose terms hold a bracket of their own; numbers -12..12."""
    def term():
        if rng.random() < 0.3:
            a, b = rng.randint(-9, 9), rng.randint(-9, 9)
            return f"({a} {rng.choice('+-*')} {b})"
        return str(rng.randint(-12, 12))

    def group(k):
        return "(" + "".join(f" {rng.choice('+-*')} {term()}" if i else term() for i in range(k)) + ")"
    if rng.random() < 0.5:
        s = f"({group(rng.randint(3, 4))} {rng.choice('+-*')} {group(rng.randint(3, 4))} {rng.choice('+-')} " \
            f"{group(rng.randint(2, 3))})"
    else:
        s = f"({group(rng.randint(4, 5))} {rng.choice('+-*')} {group(rng.randint(4, 5))})"
    return f"{s} =", str(_arith(s))


def _arith(s):
    if not re.fullmatch(r"[\d\s()+\-*=]+", s):
        raise ValueError(s)
    return eval(s.rstrip("= "), {"__builtins__": {}})  # noqa: S307 - digits, brackets, + - * only (checked)


# --- web of lies ---------------------------------------------------------------------------------------------------

def lies_out(rng):
    """Six to eight people; a statement may be about anyone named before, not only the one just before, and the
    statements come in an order that is not the order of the chain."""
    n = rng.randint(6, 8)
    people = rng.sample(P.NAMES, n)
    truth = {people[0]: rng.random() < 0.5}
    first = f"{people[0]} {'tells the truth' if truth[people[0]] else 'lies'}."
    said = []
    for i, p in enumerate(people[1:], 1):
        about = people[i - 1] if rng.random() < 0.5 else rng.choice(people[:i])
        says_truth = rng.random() < 0.5
        truth[p] = truth[about] == says_truth
        said.append(f"{p} says {about} {'tells the truth' if says_truth else 'lies'}.")
    q = people[-1]
    if rng.random() < 0.5:
        rest = said[:-1]
        rng.shuffle(rest)
        said = rest + said[-1:]
    parts = [first] + said
    return f"Question: {' '.join(parts)} Does {q} tell the truth?", "Yes" if truth[q] else "No"


def _lies(text):
    body, q = re.match(r"Question: (.*) Does (\w+) tell the truth\?", text).groups()
    facts = {}
    rules = []
    for s in re.findall(r"[^.]+\.", body):
        s = s.strip()
        m = re.fullmatch(r"(\w+) (tells the truth|lies)\.", s)
        if m:
            facts[m.group(1)] = m.group(2) == "tells the truth"
            continue
        m = re.fullmatch(r"(\w+) says (\w+) (tells the truth|lies)\.", s)
        rules.append((m.group(1), m.group(2), m.group(3) == "tells the truth"))
    while q not in facts:
        for p, about, st in rules:
            if p not in facts and about in facts:
                facts[p] = facts[about] == st
    return "Yes" if facts[q] else "No"


# --- navigate ------------------------------------------------------------------------------------------------------

def navigate_out(rng):
    """Turns, and steps in any direction relative to the way one faces ("Take 3 steps left." after "Turn right."),
    or facing forward with seven to eleven moves of up to 15 steps."""
    want = rng.random() < 0.45
    rel = {"forward": 0, "right": 1, "backward": 2, "left": 3}
    vec = ((0, 1), (1, 0), (0, -1), (-1, 0))
    if rng.random() < 0.5:
        while True:
            acts, h, x, y = [], 0, 0, 0
            for _ in range(rng.randint(4, 9)):
                if rng.random() < 0.3:
                    t = rng.choice(["Turn left.", "Turn right.", "Turn around."])
                    h = (h + {"Turn left.": 3, "Turn right.": 1, "Turn around.": 2}[t]) % 4
                    acts.append(t)
                else:
                    d, n = rng.choice(list(rel)), rng.randint(1, 10)
                    dx, dy = vec[(h + rel[d]) % 4]
                    x, y = x + n * dx, y + n * dy
                    acts.append(f"Take {n} step{'s' * (n > 1)} {d}.")
            if want and (x, y) != (0, 0):  # undo with relative steps from the current heading
                for (dx, dy), n in (((1, 0), -x), ((0, 1), -y)):
                    if n:
                        world = vec.index((dx * (1 if n > 0 else -1), dy * (1 if n > 0 else -1)))
                        d = {v: k for k, v in rel.items()}[(world - h) % 4]
                        acts.append(f"Take {abs(n)} step{'s' * (abs(n) > 1)} {d}.")
                x, y = 0, 0
            if len(acts) <= 13 and ((x, y) == (0, 0)) == want and all(int(n) <= 15 for n in re.findall(r"\d+", " ".join(acts))):
                break
        text = " ".join(acts)
    else:
        dirs = {"forward": (0, 1), "backward": (0, -1), "left": (-1, 0), "right": (1, 0)}
        while True:
            moves = [(rng.choice(list(dirs)), rng.randint(1, 15)) for _ in range(rng.randint(7, 11))]
            pos = [sum(dirs[d][i] * n for d, n in moves) for i in (0, 1)]
            if want and pos != [0, 0]:
                fix = []
                if pos[0]:
                    fix.append(("left" if pos[0] > 0 else "right", abs(pos[0])))
                if pos[1]:
                    fix.append(("backward" if pos[1] > 0 else "forward", abs(pos[1])))
                moves = moves[:len(moves) - len(fix)] if len(moves) - len(fix) >= 5 else moves
                pos = [sum(dirs[d][i] * n for d, n in moves) for i in (0, 1)]
                fix = []
                if pos[0]:
                    fix.append(("left" if pos[0] > 0 else "right", abs(pos[0])))
                if pos[1]:
                    fix.append(("backward" if pos[1] > 0 else "forward", abs(pos[1])))
                for f in fix:
                    moves.insert(rng.randrange(len(moves) + 1), f)
                pos = [0, 0]
            if 7 <= len(moves) <= 12 and all(1 <= n <= 15 for _, n in moves) and (pos == [0, 0]) == want:
                break
        text = "Always face forward. " + " ".join(f"Take {n} step{'s' * (n > 1)} {d}." for d, n in moves)
    return (f"If you follow these instructions, do you return to the starting point? {text}\nOptions:\n- Yes\n- No",
            "Yes" if want else "No")


def _navigate(text):
    body = text.split("starting point? ", 1)[1].split("\nOptions", 1)[0]
    rel = {"forward": 0, "right": 1, "backward": 2, "left": 3}
    vec = ((0, 1), (1, 0), (0, -1), (-1, 0))
    h = x = y = 0
    for s in re.findall(r"[^.]+\.", body):
        s = s.strip()
        if s == "Always face forward.":
            continue
        if s.startswith("Turn"):
            h = (h + {"Turn left.": 3, "Turn right.": 1, "Turn around.": 2}[s]) % 4
            continue
        m = re.fullmatch(r"Take (\d+) steps?(?: (forward|backward|left|right))?\.", s)
        n, d = int(m.group(1)), m.group(2) or "forward"
        dx, dy = vec[(h + rel[d]) % 4]
        x, y = x + n * dx, y + n * dy
    return "Yes" if (x, y) == (0, 0) else "No"


# --- object counting -----------------------------------------------------------------------------------------------

def counting_out(rng):
    """Ten to fourteen things, counts up to ten, two or three other kinds mixed in."""
    kind = rng.choice([k for k in P.COUNT_KINDS if k != "objects"])
    words = rng.sample(P.COUNT_KINDS[kind].split(), rng.randint(6, 10))
    items = [(w, rng.choice([1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), True) for w in words]
    others = [k for k in P.COUNT_KINDS if k != kind and not {k, kind} <= {"objects", "musical instruments"}]
    for k in rng.sample(others, rng.randint(2, min(3, len(others)))):
        for w in rng.sample(P.COUNT_KINDS[k].split(), rng.randint(1, 2)):
            items.insert(rng.randrange(len(items) + 1), (w, rng.choice([1, 2, 3, 5]), False))
    question = f"I have {P._list([P._count_phrase(w, k) for w, k, _ in items])}. How many {kind} do I have?"
    return question, str(sum(k for _, k, own in items if own))


_SING = {}


def _counting(text):
    if not _SING:
        for kind, ws in P.COUNT_KINDS.items():
            for w in ws.split():
                _SING[w] = kind
                _SING[P.PLURAL.get(w, w + "s")] = kind
                _SING["head of " + w] = kind
    body, kind = re.match(r"I have (.*)\. How many (.+) do I have\?", text).groups()
    total = 0
    for part in re.split(r", and |, | and ", body):
        part = part.strip()
        m = re.match(r"(an|a|\w+) (.*)", part)
        n = 1 if m.group(1) in ("a", "an") else P.NUMBER_WORDS.index(m.group(1))
        if _SING[m.group(2)] == kind:
            total += n
    return str(total)


# --- word sorting --------------------------------------------------------------------------------------------------

def sorting_out(rng, vocab):
    """Ten to twenty-four words, some or many sharing their first three letters (groups of two or three, each with
    one to three words of no group): from just past the practice lengths to far past them."""
    stems = {}
    for w in vocab:
        stems.setdefault(w[:3], []).append(w)
    crowded = [v for v in stems.values() if len(v) >= 4]
    n, group, loose = rng.randint(10, 24), rng.choice((2, 3)), rng.randint(1, 3)
    words = set()
    while len(words) < n:
        words |= set(rng.sample(rng.choice(crowded), group))
        words |= {rng.choice(vocab) for _ in range(loose)}
    words = rng.sample(sorted(words), len(words))
    return f"Sort the following words alphabetically: List: {' '.join(words)}", " ".join(sorted(words))


def _sorting(text):
    return " ".join(sorted(text.split("List: ", 1)[1].split()))


# --- hyperbaton ----------------------------------------------------------------------------------------------------

def hyperbaton_out(rng):
    """Four to six adjectives; the wrong option differs from the right one by one swap of neighbours."""
    cats = sorted(rng.sample(range(len(P.ADJECTIVES)), rng.randint(4, min(6, len(P.ADJECTIVES)))))
    words = [rng.choice(P.ADJECTIVES[c]) for c in cats]
    noun = rng.choice(P.NOUNS)
    i = rng.randrange(len(words) - 1)
    bad = words[:i] + [words[i + 1], words[i]] + words[i + 2:]
    right, wrong = " ".join(words + [noun]), " ".join(bad + [noun])
    choices = [right, wrong] if rng.random() < 0.5 else [wrong, right]
    return P._choice("Which sentence has the correct adjective order:", choices, right)


_CAT = {}


def _hyperbaton(text):
    if not _CAT:
        for c, ws in enumerate(P.ADJECTIVES):
            for w in ws:
                _CAT[w] = c
    opts = re.findall(r"\(([AB])\) (.+)", text)
    for letter, s in opts:
        cs = [_CAT[w] for w in s.split()[:-1]]
        if cs == sorted(cs):
            return f"({letter})"
    raise ValueError(text)


# --- geometric shapes ----------------------------------------------------------------------------------------------

def shapes_out(rng):
    """The same drawings as the practice kind, written another way: sides drawn one by one in shuffled order (each
    side its own M ... L ...), or the same path with whole-number points. Arcs are skipped."""
    for _ in range(1000):
        q, a = P.geometric_shapes(rng)
        d = re.search(r'd="([^"]+)"', q).group(1)
        if " A " in d:  # arcs (sector, circle, ellipse) stay as they are
            continue
        pts = [tuple(map(float, p.split(","))) for p in re.findall(r"-?\d+\.\d+,-?\d+\.\d+", d)]
        segs = []
        if d.count("M") > 1:
            for part in d.split("M")[1:]:
                ab = re.findall(r"-?\d+\.\d+,-?\d+\.\d+", part)
                segs.append((ab[0], ab[1]))
        else:
            segs = list(zip(re.findall(r"-?\d+\.\d+,-?\d+\.\d+", d), re.findall(r"-?\d+\.\d+,-?\d+\.\d+", d)[1:]))
        if len(segs) < 2:
            continue
        style = rng.choice(["shuffled", "whole"])
        if style == "shuffled":
            rng.shuffle(segs)
            segs = [(b, c) if rng.random() < 0.5 else (c, b) for b, c in segs]
            nd = " ".join(f"M {b} L {c}" for b, c in segs)
        else:
            r = {p: f"{round(float(p.split(',')[0]))},{round(float(p.split(',')[1]))}" for s in segs for p in s}
            if len(set(r.values())) < len(r):
                continue
            nd = d
            for k, v in sorted(r.items(), key=lambda kv: -len(kv[0])):
                nd = nd.replace(k, v)
        return q.replace(d, nd), a
    raise RuntimeError("no shape")


# --- temporal sequences --------------------------------------------------------------------------------------------

def temporal_out(rng):
    """Six to eight sightings, the sightings listed out of time order, the free time anywhere (first, last, or in
    between); the closing time can fall before the last sighting ends."""
    who, place = rng.choice(P.NAMES), rng.choice(P.PLACES)
    wake = rng.randint(5, 8)
    k = rng.randint(5, 7)
    end = rng.randint(max(wake + k + 2, 17), 23)
    cuts = sorted(rng.sample(range(wake + 1, end), k))
    spans = list(zip([wake] + cuts, cuts + [end]))
    free = rng.randrange(len(spans))
    close = spans[free][1] if free == len(spans) - 1 or rng.random() < 0.5 else end
    witnesses = rng.sample([x for x in P.NAMES if x != who], len(spans))
    errands = rng.sample(P.ERRANDS, len(spans))
    seen = [f"{w} saw {who} {e} from {P._clock(a)} to {P._clock(b)}."
            for i, ((a, b), w, e) in enumerate(zip(spans, witnesses, errands)) if i != free]
    if close < end:  # the place closes when the free span ends; the sightings after it are still listed
        pass
    rng.shuffle(seen)
    lines = [f"{who} woke up at {P._clock(wake)}."] + seen + [f"The {place} was closed after {P._clock(close)}."]
    shown = [free] + rng.sample([i for i in range(len(spans)) if i != free], 3)
    choices = [f"{P._clock(spans[i][0])} to {P._clock(spans[i][1])}" for i in shown]
    rng.shuffle(choices)
    text = (f"Today, {who} went to the {place}. Between what times could they have gone?\nWe know that:\n"
            + "\n".join(lines) + f"\nBetween what times could {who} have gone to the {place}?")
    return P._choice(text, choices, f"{P._clock(spans[free][0])} to {P._clock(spans[free][1])}")


def _hour(s):
    m = re.fullmatch(r"(\d+)(am|pm)", s)
    h = int(m.group(1)) % 12
    return h + (12 if m.group(2) == "pm" else 0)


def _temporal(text):
    wake = _hour(re.search(r"woke up at (\d+[ap]m)", text).group(1))
    close = _hour(re.search(r"was closed after (\d+[ap]m)", text).group(1))
    busy = [(_hour(a), _hour(b)) for a, b in re.findall(r"from (\d+[ap]m) to (\d+[ap]m)\.", text)]
    for letter, a, b in re.findall(r"\(([A-D])\) (\d+[ap]m) to (\d+[ap]m)", text):
        a, b = _hour(a), _hour(b)
        if a >= wake and b <= close and all(b <= s or a >= e for s, e in busy):
            return f"({letter})"
    raise ValueError(text)


# --- tracking ------------------------------------------------------------------------------------------------------

NEW_SCENES = [
    ("{who} are sailors on a ship. At the start of the voyage, each of them is assigned a cabin: {start}.\nDuring the "
     "voyage, pairs of sailors swap cabins. {swaps} At the end of the voyage, {q} is in the",
     "{p} is in the {x}", "{a} and {b} swap cabins",
     [c + " cabin" for c in "bow stern port starboard upper lower middle captain's galley forward".split()], False),
    ("{who} are cooks in a kitchen. At the start of the shift, each of them is working a station: {start}.\nDuring the "
     "shift, pairs of cooks trade stations. {swaps} At the end of the shift, {q} is working the",
     "{p} is working the {x}", "{a} and {b} trade stations",
     ["grill", "fryer", "salad station", "pastry station", "sauce station", "oven", "wok", "dish station"], False),
    ("{who} are students choosing seats. At the start of the class, each of them sits at a desk: {start}.\nDuring the "
     "class, pairs of students switch desks. {swaps} At the end of the class, {q} sits at the",
     "{p} sits at the {x}", "{a} and {b} switch desks",
     [c + " desk" for c in "window door front back corner middle teacher's left right".split()], False),
]
PEOPLE_OUT = ("Hana", "Iker", "Jonas", "Kalani", "Lior", "Mina", "Nils")


def tracking_out(rng, n):
    """Our own scenes, other names, and one swap more than the practice kind; the swaps are told with "then" only
    (no "First"/"Finally")."""
    text, has, swap, pool, article = rng.choice(NEW_SCENES)
    people, things = list(PEOPLE_OUT[:n]), rng.sample(pool, n)
    held = dict(zip(people, things))
    swaps = []
    for _ in range(n + 1):
        a, b = rng.sample(people, 2)
        held[a], held[b] = held[b], held[a]
        swaps.append(swap.format(a=a, b=b))
    q = rng.choice(people)
    told = swaps[0][0].upper() + swaps[0][1:] + ". " + " ".join(f"Then {s}." for s in swaps[1:])
    question = text.format(who=P._list(people), q=q,
                           start=P._list([has.format(p=p, x=P._a(x) if article else x) for p, x in zip(people, things)]),
                           swaps=told)
    return P._choice(question, things, held[q])


def _tracking(text):
    m = re.search(r": (.*)\.\n", text)
    start = m.group(1)
    opts = dict(re.findall(r"\(([A-G])\) (.+)", text))
    things = sorted(opts.values(), key=len, reverse=True)
    who = re.split(r", and |, | and ", text.split(" are ", 1)[0])
    at = [start.index(f"{p} ") if start.startswith(f"{p} ") else start.index(f" {p} ") + 1 for p in who]
    held = {}
    for i, p in enumerate(who):
        clause = start[at[i]:at[i + 1] if i + 1 < len(who) else len(start)]
        held[p] = next(t for t in things if t in clause)
    for a, b in re.findall(r"(\w+) and (\w+) (?:swap|switch|trade)", text.split(".\n", 1)[1]):
        if a in held and b in held:
            held[a], held[b] = held[b], held[a]
    q = re.search(r"At the end of the \w+, (\w+)", text).group(1)
    right = held[q]
    return next(f"({k})" for k, v in opts.items() if v == right)


# --- the kinds -----------------------------------------------------------------------------------------------------

def generators(vocab):
    return {
        "boolean_expressions": (P.boolean_expressions, boolean_out, lambda t: str(_bool(t[:-3]))),
        "multistep_arithmetic_two": (P.multistep_arithmetic, arithmetic_out, lambda t: str(_arith(t))),
        "web_of_lies": (P.web_of_lies, lies_out, _lies),
        "navigate": (P.navigate, navigate_out, _navigate),
        "object_counting": (P.object_counting, counting_out, _counting),
        "word_sorting": (lambda r: P.word_sorting(r, vocab), lambda r: sorting_out(r, vocab), _sorting),
        "hyperbaton": (P.hyperbaton, hyperbaton_out, _hyperbaton),
        "geometric_shapes": (P.geometric_shapes, shapes_out, None),
        "temporal_sequences": (P.temporal_sequences, temporal_out, _temporal),
        "tracking_shuffled_objects_five_objects": (lambda r: P.tracking_shuffled_objects(r, 5),
                                                   lambda r: tracking_out(r, 5), _tracking),
        "tracking_shuffled_objects_seven_objects": (lambda r: P.tracking_shuffled_objects(r, 7),
                                                    lambda r: tracking_out(r, 7), _tracking),
    }


def decide(kind, text, vocab=None):
    f = generators(vocab or [])[kind][2]
    return f(text) if f else None


def make(kind, shape, n, seed, vocab, avoid=()):
    """n distinct items of one kind and shape; each decided again from its text."""
    gen_in, gen_out, reader = generators(vocab)[kind]
    gen = gen_in if shape == "in" else gen_out
    rng, seen, out = random.Random(f"kx:{seed}:{kind}:{shape}"), set(avoid), []
    while len(out) < n:
        q, a = gen(rng)
        if q in seen:
            continue
        seen.add(q)
        if reader is not None:
            b = reader(q)
            if b != a:
                raise AssertionError(f"{kind}/{shape}: program {a} but text {b}\n{q}")
        out.append({"problem": q, "answer": a, "subject": kind, "shape": shape})
    return out


def selftest():
    from wsp.data import PRACTICE_DIR  # noqa: PLC0415
    vocab = P._vocabulary()
    prac = [json.loads(x) for x in gzip.open(PRACTICE_DIR / "bbhsynth.jsonl.gz", "rt")]
    n = bad = 0
    for r in prac:
        if r["subject"] in KINDS and generators(vocab)[r["subject"]][2] is not None:
            n += 1
            got = decide(r["subject"], r["problem"], vocab)
            if got != r["answer"]:
                bad += 1
                print("PRACTICE MISMATCH", r["id"], got, r["answer"])
    print(f"practice puzzles re-decided from their text: {n - bad} of {n} agree")
    for k in KINDS:
        for shape in ("in", "out"):
            items = make(k, shape, 60, 0, vocab)
            print(f"{k:42s} {shape:3s} ok  e.g. {items[0]['answer']!s:12.12s} | {items[0]['problem'][:90]!r}")
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if selftest() else 1)
