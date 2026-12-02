"""Our own ordering-puzzle generator for the logical-deduction kinds (five and seven objects), with exact answers.

A puzzle is n objects in a fixed order (positions 0..n-1) and clues that pin the order down uniquely; the options name
every object at one position and exactly one is true. The answer is decided exactly by enumerating every order
(n <= 7: 5,040) and keeping those that every clue allows; a puzzle is kept only when exactly one order survives.

Clue shapes. "in" = only the shapes of the shipped practice puzzles: an object's rank named from its nearer end ("the
second from the left", "third-to-last", "the cheapest") and "X is before / after Y" in the scene's own words; "out" =
at least one other standard shape: a rank named from the farther end ("the fifth from the left" in a row of seven), a
rank denied ("is not the leftmost"), "X is before both Y and Z", "X comes somewhere between Y and Z", and in scenes of
places in a row or a sequence also "immediately before / after", "next to each other" and "exactly k ... between".
Clue sets: minimal (no clue implied by the others, as in the practice puzzles) or with one or two implied clues added,
always in random order. Scenes: "prac" = the practice puzzles' five, "new" = five of our own.

python3 ld_gen.py selftest                     # every practice puzzle re-decided from its sentences (answers agree)
python3 ld_gen.py make OUT.jsonl.gz N SEED     # N puzzles balanced over shapes x scene x objects (5 / 7)
"""
import gzip
import itertools
import json
import random
import re
import sys

ORD = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh"]
NUM = {3: "three", 5: "five", 7: "seven"}


def scene(setting, pool, the, verb, before, after, ends, suffixes, style, nouns, adj=None, rank_verb=None):
    """the: mention items with "the"; verb: the sentence verb ("is", "are", "" for golfers / runners, "lives");
    before / after: the order relation in the scene's words (position i < j: i `before` j); ends: (lo, hi) phrases;
    suffixes: (lo, hi) for ordinal ranks: " from the left" -> "the second from the left", "-cheapest" -> "the
    second-cheapest", "" / "-to-last" (golfers, runners) -> "second", "third-to-last", " floor from the bottom";
    style: "a" (listed with articles) or "bare"; nouns: (singular, plural); adj: (immediately before, immediately
    after) where adjacency reads naturally (rows and sequences), else None; rank_verb: the negated verb phrase."""
    return {"setting": setting, "pool": pool, "the": the, "verb": verb, "before": before, "after": after,
            "ends": ends, "suf": suffixes, "style": style, "nouns": nouns, "adj": adj, "rank_verb": rank_verb}


PRAC = [
    scene("On a branch, there are {n} birds: {items}.",
          "quail owl raven falcon robin crow hummingbird cardinal hawk sparrow magpie heron".split(), True, "is",
          "to the left of", "to the right of", ("the leftmost", "the rightmost"), (" from the left", " from the right"),
          "a", ("bird", "birds"), ("immediately to the left of", "immediately to the right of")),
    scene("On a shelf, there are {n} books: {items}.",
          [c + " book" for c in "red blue green yellow orange purple white black grey brown".split()], True, "is",
          "to the left of", "to the right of", ("the leftmost", "the rightmost"), (" from the left", " from the right"),
          "a", ("book", "books"), ("immediately to the left of", "immediately to the right of")),
    scene("In an antique car show, there are {n} vehicles: {items}.",
          "sedan truck limousine motorcycle station-wagon tractor bus convertible minivan hatchback coupe".split(), True,
          "is", "older than", "newer than", ("the oldest", "the newest"), ("-oldest", "-newest"), "a",
          ("vehicle", "vehicles")),
    scene("In a golf tournament, there were {n} golfers: {items}.",
          "Dana Joe Mel Rob Ana Eli Ada Mya Ivy Amy Eve Ken Bo Lu".split(), False, "", "finished above",
          "finished below", ("first", "last"), ("", "-to-last"), "bare", ("golfer", "golfers"),
          ("finished directly above", "finished directly below")),
    scene("A fruit stand sells {n} fruits: {items}.",
          "apples kiwis plums mangoes watermelons pears peaches oranges loquats cantaloupes".split(), True, "are",
          "less expensive than", "more expensive than", ("the cheapest", "the most expensive"),
          ("-cheapest", "-most expensive"), "bare", ("fruit", "fruits")),
]
NEW = [
    scene("At a bus stop, {n} people stand in a queue: {items}.",
          "Hana Omar Lena Igor Rosa Theo Wren Yara Cole Nils Pia Juno".split(), False, "is", "ahead of", "behind",
          ("at the front", "at the back"), (" from the front", " from the back"), "bare", ("person", "people"),
          ("directly ahead of", "directly behind")),
    scene("A building has {n} floors, and {n} tenants each live on a different floor: {items}.",
          "Akiko Bruno Chidi Dmitri Elena Farid Greta Hugo Ines Jonas Kaito Leila".split(), False, "lives",
          "on a lower floor than", "on a higher floor than", ("on the ground floor", "on the top floor"),
          (" floor from the bottom", " floor from the top"), "bare", ("tenant", "tenants"),
          ("on the floor directly below", "on the floor directly above"), rank_verb="does not live"),
    scene("In a race, {n} runners crossed the line one after another: {items}.",
          "Abel Bea Cyrus Dora Emil Fay Gus Hope Ira Jade Kurt Luz".split(), False, "", "finished ahead of",
          "finished behind", ("first", "last"), ("", "-to-last"), "bare", ("runner", "runners"),
          ("finished right ahead of", "finished right behind")),
    scene("In a museum, {n} paintings hang in a row on one wall: {items}.",
          [c + " painting" for c in "harbor forest desert glacier orchard meadow canyon lagoon volcano village".split()],
          True, "is", "to the left of", "to the right of", ("on the far left", "on the far right"),
          (" from the left", " from the right"), "a", ("painting", "paintings"),
          ("immediately to the left of", "immediately to the right of")),
    scene("A bakery has {n} cakes, each a different weight: {items}.",
          [c + " cake" for c in "lemon walnut cherry ginger almond carrot honey poppy mocha pear".split()], True,
          "is", "lighter than", "heavier than", ("the lightest", "the heaviest"), ("-lightest", "-heaviest"), "a",
          ("cake", "cakes")),
]
SCENES = {"prac": PRAC, "new": NEW}
OUT_KINDS = ("rankfar", "notrank", "imm", "next", "gap", "both", "between")


def mention(sc, x):
    return f"the {x}" if sc["the"] else x


def cap(s):
    return s[0].upper() + s[1:]


def rank_phrase(sc, i, n, far=False):
    """Position i of n (0 = the lo end), named from its nearer end (as the practice puzzles do) or the farther end."""
    lo, hi = sc["ends"]
    lo2, hi2 = sc["suf"]
    near_lo = i < n - 1 - i or (i == n - 1 - i and i % 2)
    from_lo = near_lo != far
    if from_lo and i == 0:
        return lo
    if not from_lo and i == n - 1:
        return hi
    k, suf = (i, lo2) if from_lo else (n - 1 - i, hi2)
    word = ORD[k]
    if suf in ("", "-to-last"):                    # golfers, runners: "second", "third-to-last"
        return word + suf
    if suf.startswith(" floor"):
        return f"on the {word}{suf}"
    return f"the {word}{suf}"


def subject(sc, x):
    m = cap(mention(sc, x))
    return f"{m} {sc['verb']}" if sc["verb"] else m


def sentence(sc, c, n):
    k = c[0]
    if k in ("rank", "rankfar"):
        ph = rank_phrase(sc, c[2], n, far=k == "rankfar")
        return f"{subject(sc, c[1]) if sc['verb'] else cap(mention(sc, c[1])) + ' finished'} {ph}."
    if k == "notrank":
        ph = rank_phrase(sc, c[2], n)
        if not sc["verb"]:
            return f"{cap(mention(sc, c[1]))} did not finish {ph}."
        if sc["rank_verb"]:
            return f"{cap(mention(sc, c[1]))} {sc['rank_verb']} {ph}."
        return f"{subject(sc, c[1])} not {ph}."
    rel_subject = subject(sc, c[1]) if sc["verb"] in ("is", "are", "lives") else cap(mention(sc, c[1]))
    if k == "before":
        return f"{rel_subject} {sc['before']} {mention(sc, c[2])}."
    if k == "after":
        return f"{rel_subject} {sc['after']} {mention(sc, c[2])}."
    if k == "imm":
        return f"{rel_subject} {sc['adj'][0]} {mention(sc, c[2])}."
    if k == "next":
        return f"{cap(mention(sc, c[1]))} and {mention(sc, c[2])} are next to each other."
    if k == "gap":
        g = c[3]
        word = ["", "one", "two", "three", "four"][g]
        noun = sc["nouns"][0] if g == 1 else sc["nouns"][1]
        return f"There {'is' if g == 1 else 'are'} exactly {word} {noun} between {mention(sc, c[1])} and {mention(sc, c[2])}."
    if k == "both":
        return f"{rel_subject} {sc['before']} both {mention(sc, c[2])} and {mention(sc, c[3])}."
    if k == "between":
        return f"In the order, {mention(sc, c[1])} comes somewhere between {mention(sc, c[2])} and {mention(sc, c[3])}."
    raise ValueError(k)


def holds(p, c):
    k = c[0]
    if k in ("rank", "rankfar"):
        return p[c[1]] == c[2]
    if k == "notrank":
        return p[c[1]] != c[2]
    if k == "before":
        return p[c[1]] < p[c[2]]
    if k == "after":
        return p[c[1]] > p[c[2]]
    if k == "imm":
        return p[c[2]] - p[c[1]] == 1
    if k == "next":
        return abs(p[c[1]] - p[c[2]]) == 1
    if k == "gap":
        return abs(p[c[1]] - p[c[2]]) == c[3] + 1
    if k == "both":
        return p[c[1]] < p[c[2]] and p[c[1]] < p[c[3]]
    if k == "between":
        return min(p[c[2]], p[c[3]]) < p[c[1]] < max(p[c[2]], p[c[3]])
    raise ValueError(k)


def candidates(sc, items, pos, n, shapes):
    cl = [("rank", x, pos[x]) for x in items]
    cl += [("before", x, y) if pos[x] < pos[y] else ("after", x, y) for x in items for y in items if x != y]
    if shapes == "out":
        cl += [("rankfar", x, pos[x]) for x in items if 0 < pos[x] < n - 1]
        cl += [("notrank", x, r) for x in items for r in (0, n - 1, 1, n - 2) if pos[x] != r]
        cl += [("both", x, y, z) for x in items for y in items for z in items
               if len({x, y, z}) == 3 and y < z and pos[x] < pos[y] and pos[x] < pos[z]]
        cl += [("between", x, y, z) for x in items for y in items for z in items
               if len({x, y, z}) == 3 and y < z and min(pos[y], pos[z]) < pos[x] < max(pos[y], pos[z])]
        if sc["adj"]:
            cl += [("imm", x, y) for x in items for y in items if pos[y] - pos[x] == 1]
            cl += [("next", x, y) for x in items for y in items if x < y and abs(pos[x] - pos[y]) == 1]
            cl += [("gap", x, y, abs(pos[x] - pos[y]) - 1) for x in items for y in items
                   if x < y and 2 <= abs(pos[x] - pos[y]) <= 4]
    return cl


def sample(rng, shapes, domain, n, extra):
    """-> (problem, answer letter, cell info) or None when the draw does not fit the cell."""
    sc = rng.choice(SCENES[domain])
    items = rng.sample(sc["pool"], n)
    truth = rng.sample(items, n)
    pos = {x: i for i, x in enumerate(truth)}
    perms = [dict(zip(items, p)) for p in itertools.permutations(range(n))]
    cl = candidates(sc, items, pos, n, shapes)
    rng.shuffle(cl)
    if shapes == "out":   # offer the other shapes first, so that the minimal set keeps some of them
        cl.sort(key=lambda c: 0 if c[0] in OUT_KINDS else 1)
    cands, chosen = perms, []
    for c in cl:
        if len(cands) == 1:
            break
        kept = [p for p in cands if holds(p, c)]
        if len(kept) < len(cands):
            cands, chosen = kept, chosen + [c]
    for c in list(chosen):                         # minimal: drop every clue the others imply
        rest = [d for d in chosen if d is not c]
        if sum(all(holds(p, d) for d in rest) for p in perms) == 1:
            chosen = rest
    if shapes == "out" and not any(c[0] in OUT_KINDS for c in chosen):
        return None
    if extra:
        implied = [c for c in cl if c not in chosen]
        rng.shuffle(implied)
        chosen = chosen + implied[:extra]
    rng.shuffle(chosen)
    sol = [p for p in perms if all(holds(p, c) for c in chosen)]
    assert len(sol) == 1 and sol[0] == pos, "not unique"
    q = rng.randrange(n)
    listing = [("an " if x[0] in "aeiou" else "a ") + x if sc["style"] == "a" else x for x in items]
    head = (f"The following paragraphs each describe a set of {NUM[n]} objects arranged in a fixed order. The "
            f"statements are logically consistent within each paragraph. ")
    body = sc["setting"].format(n=NUM[n], items=", ".join(listing[:-1]) + f", and {listing[-1]}")
    body += " " + " ".join(sentence(sc, c, n) for c in chosen)
    opts = "\n".join(f"({'ABCDEFG'[j]}) {sentence(sc, ('rank', x, q), n)[:-1]}" for j, x in enumerate(items))
    return head + body + "\nOptions:\n" + opts, f"({'ABCDEFG'[items.index(truth[q])]})", \
        {"shapes": shapes, "domain": domain, "n_obj": n, "extra": extra, "clues": [[str(v) for v in c] for c in chosen]}


def make(out, n_items, seed):
    rng = random.Random(seed)
    cells = [(s, d, k) for s in ("in", "out") for d in ("prac", "new") for k in (5, 7)]
    items, seen, i = [], set(), 0
    while len(items) < n_items:
        s, d, k = cells[i % len(cells)]
        got = sample(rng, s, d, k, rng.choice((0, 0, 1, 2)))
        if got is None or got[0] in seen:
            continue
        i += 1
        seen.add(got[0])
        items.append({"id": f"ldx_{seed}_{len(items)}", "problem": got[0], "answer": got[1], **got[2]})
    with gzip.open(out, "wt") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    return items


def decide_practice(prob):
    """Re-decide a shipped practice puzzle from its sentences -> answer letter, or None if a sentence is not parsed."""
    n = {"three": 3, "five": 5, "seven": 7}[re.search(r"a set of (\w+) objects", prob).group(1)]
    sc = next((s for s in PRAC if s["setting"].split("{n}")[0] in prob), None)
    if sc is None:
        return None
    body, opts = prob.split("\nOptions:\n")
    start = body.index(sc["setting"].format(n=NUM[n], items="§").split("§")[0])
    rest = body[start:]
    rest = rest[rest.index(".", rest.index(":")) + 1:]          # after the listing sentence
    sents = [s for s in re.split(r"(?<=\.)\s+", rest.strip()) if s]
    present = [x for x in sc["pool"] if any(re.search(r"\b" + re.escape(x) + r"\b", s) for s in sents + opts.splitlines())]
    if len(present) != n:
        return None
    by_text = {}
    for x in present:
        for i in range(n):
            by_text[sentence(sc, ("rank", x, i), n)] = ("rank", x, i)
        for y in present:
            if x != y:
                for k in ("before", "after"):
                    by_text[sentence(sc, (k, x, y), n)] = (k, x, y)
    clues = []
    for s in sents:
        if s not in by_text:
            return None
        clues.append(by_text[s])
    sol = [dict(zip(present, p)) for p in itertools.permutations(range(n))]
    sol = [p for p in sol if all(holds(p, c) for c in clues)]
    if len(sol) != 1:
        return None
    for line in opts.splitlines():
        m = re.match(r"\(([A-G])\) (.+)", line)
        c = by_text.get(m.group(2).strip() + ".")
        if c and c[0] == "rank" and sol[0][c[1]] == c[2]:
            return f"({m.group(1)})"
    return None


def selftest():
    rng = random.Random(0)
    for s in ("in", "out"):
        for d in ("prac", "new"):
            for k in (5, 7):
                got = 0
                while got < 15:
                    got += sample(rng, s, d, k, rng.choice((0, 1, 2))) is not None
    print("generation: 120 puzzles, each with exactly one order (asserted)")
    from wsp.data import PRACTICE_DIR
    rs = [json.loads(x) for x in gzip.open(PRACTICE_DIR / "bbhsynth.jsonl.gz", "rt") if x.strip()]
    ld = [r for r in rs if r["subject"].startswith("logical_deduction")]
    parsed = agree = 0
    miss = []
    for r in ld:
        a = decide_practice(r["problem"])
        if a is None:
            miss.append(r["id"])
            continue
        parsed += 1
        agree += a == r["answer"]
        if a != r["answer"]:
            miss.append(("DISAGREE", r["id"], a, r["answer"]))
    print(f"practice logical deduction (3, 5, 7 objects): re-decided {parsed}/{len(ld)}, agreement {agree}/{parsed}",
          miss[:5])


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    elif sys.argv[1] == "make":
        import collections
        its = make(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
        print(len(its), collections.Counter((i["shapes"], i["domain"], i["n_obj"]) for i in its))
