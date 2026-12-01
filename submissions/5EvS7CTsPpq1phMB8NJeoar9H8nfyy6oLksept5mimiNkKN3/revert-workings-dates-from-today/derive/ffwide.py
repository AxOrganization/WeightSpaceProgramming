"""ffwide: formal-fallacy arguments wider than the toolkit's practice puzzles, written and solved by a program.

    .venv/bin/python recipe/settle/ffwide.py [--per 60] [--seed 7] [--out s198ff]

Why: the toolkit's practice arguments (wsp.puzzles.formal_fallacies) are one or two rules "if (not) A [and (not) B]
then (not) C" and facts about one person, and a short working taught on them (PR #156's writer, as PR #194 ran it on
the 2B line) solves exactly that form: it supposes the conclusion false and pushes single values through the rules.
This set asks whether a model keeps reasoning when an argument leaves that form. Families, --per puzzles each, half
of them valid:

  toolkit   the toolkit's own program with new seeds (the form the working was taught on: the control)
  chain3    the same sentences, three rules instead of at most two
  noone     one rule said as "No one who is A is C." (the meaning of "whoever is A is not C": a form of words only)
  disj      one rule with two properties in its then-part: "Whoever is A is B or C."
  some      a premise or the conclusion about somebody: "There is somebody who is A and (not) B."

Every argument is about people and four properties drawn from the toolkit's own word lists, in the toolkit's
sentence frame and question, so a puzzle of this set looks like a practice puzzle. Validity is decided by search:
an argument of these forms is invalid exactly when some small group of people (the named person, a witness for each
"there is somebody", a counterexample for an "every" conclusion) makes every premise true and the conclusion false;
one person of each role is enough because every property is about a single person. Premises that cannot all be true
together, and conclusions that hold or fail whatever the premises say, are not used. Every puzzle is checked against
the toolkit's fingerprints of the benchmark questions (wsp.data.bench_fingerprints), as the toolkit checks its own.
Writes recipe/var/fastcheck/sets/OUT.jsonl (items in the toolkit's format: task "exact", answer "valid" or
"invalid"; "family" names the form) and recipe/settle/sets/OUT.meta.json (counts and the seed; the set is regenerated
from them). No benchmark item is read or written.
"""
import argparse
import itertools
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "external" / "WeightSpaceProgramming"))
from wsp import data, puzzles  # noqa: E402  (the toolkit's word lists, its generator and its fingerprint check)

TYPES = list(itertools.product([False, True], repeat=4))   # a person: which of the four properties they have
FAMILIES = ("toolkit", "chain3", "noone", "disj", "some")


def holds(lit, person):
    i, neg = lit
    return person[i] != neg


def rule_ok(st, person):
    """An "every" statement ("all", if-part literals, then-part literals joined by or) on one person."""
    return not all(holds(a, person) for a in st[1]) or any(holds(c, person) for c in st[2])


def counter_model(premises, concl):
    """True when some group of people makes every premise true and the conclusion false (concl None: the premises
    alone). Roles: the named person, a witness of each "some" premise, a counterexample of an "all" conclusion."""
    alls = [s for s in premises if s[0] == "all"]
    somes = [s for s in premises if s[0] == "some"]
    facts = [s for s in premises if s[0] == "fact"]
    person = bool(facts) or (concl is not None and concl[0] == "fact")
    counter = concl is not None and concl[0] == "all"
    roles = (1 if person else 0) + len(somes) + (1 if counter else 0)
    for group in itertools.product(TYPES, repeat=max(roles, 1)):
        if not all(rule_ok(s, p) for s in alls for p in group):
            continue
        k = 0
        if person:
            who = group[0]
            k = 1
            if not all(holds(f[1], who) for f in facts):
                continue
            if concl is not None and concl[0] == "fact" and holds(concl[1], who):
                continue
        if not all(all(holds(l, group[k + j]) for l in s[1]) for j, s in enumerate(somes)):
            continue
        if counter and rule_ok(concl, group[k + len(somes)]):
            continue
        if concl is not None and concl[0] == "some" and any(all(holds(l, p) for l in concl[1]) for p in group):
            continue
        return True
    return False


def valid(premises, concl):
    return not counter_model(premises, concl)


def simple_rule(rng, cons_neg=0.35):
    k = rng.choice([1, 1, 2])
    ante = [(i, rng.random() < 0.3) for i in rng.sample(range(4), k)]
    c = rng.choice([i for i in range(4) if i not in [a for a, _ in ante]])
    return ("all", ante, [(c, rng.random() < cons_neg)])


def draw(rng, family):
    """-> (premises, conclusion, {statement index: form of words}) of one family, not yet checked."""
    words = {}
    if family == "chain3":
        prem = [simple_rule(rng) for _ in range(3)]
        concl = simple_rule(rng) if rng.random() < 0.6 else ("fact", (rng.randrange(4), rng.random() < 0.4))
        if concl[0] == "fact":
            prem.append(("fact", (rng.choice([i for i in range(4) if i != concl[1][0]]), rng.random() < 0.3)))
    elif family == "noone":
        a, c = rng.sample(range(4), 2)
        prem = [("all", [(a, False)], [(c, True)]), simple_rule(rng)]
        words[0] = "noone"
        if rng.random() < 0.5:
            concl = ("fact", (rng.randrange(4), rng.random() < 0.4))
            prem.append(("fact", (rng.choice([i for i in range(4) if i != concl[1][0]]), rng.random() < 0.3)))
        else:
            concl = simple_rule(rng)
    elif family == "disj":
        a, c1, c2 = rng.sample(range(4), 3)
        prem = [("all", [(a, rng.random() < 0.2)], [(c1, False), (c2, False)]), simple_rule(rng)]
        if rng.random() < 0.5:
            concl = ("fact", (rng.randrange(4), rng.random() < 0.4))
            prem.append(("fact", (rng.choice([i for i in range(4) if i != concl[1][0]]), rng.random() < 0.3)))
        else:
            concl = simple_rule(rng)
    else:   # some
        i, j = rng.sample(range(4), 2)
        some = ("some", [(i, False), (j, rng.random() < 0.4)])
        if rng.random() < 0.5:   # somebody in a premise, an "every" or "somebody" conclusion
            prem = [some, simple_rule(rng), simple_rule(rng)][: rng.choice([2, 3])]
            x, y = rng.sample(range(4), 2)
            concl = ("some", [(x, False), (y, rng.random() < 0.4)]) if rng.random() < 0.7 else simple_rule(rng)
        else:                     # rules and a fact about the named person, a "somebody" conclusion
            prem = [simple_rule(rng), simple_rule(rng)][: rng.choice([1, 2])]
            prem += [("fact", (f, rng.random() < 0.3)) for f in rng.sample(range(4), rng.choice([1, 2]))]
            concl = some
    return prem, concl, words


def text_of(rng, st, preds, who, form=None):
    def lit(l):
        return ("not " if l[1] else "") + preds[l[0]]

    def being(l):
        return ("not being " if l[1] else "being ") + preds[l[0]]
    if st[0] == "fact":
        return f"{who} is {lit(st[1])}."
    if st[0] == "some":
        return f"There is somebody who is {lit(st[1][0])} and {lit(st[1][1])}."
    ante, cons = st[1], st[2]
    if len(cons) == 2:
        s = f"Whoever is {lit(ante[0])} is {lit(cons[0])} or {lit(cons[1])}."
    elif form == "noone":
        s = f"No one who is {preds[ante[0][0]]} is {preds[cons[0][0]]}."
    elif len(ante) == 1:
        a, c = ante[0], cons[0]
        s = rng.choice([f"Whoever is {lit(a)} is {lit(c)}.", f"{being(a)} is sufficient for {being(c)}.",
                        f"{being(c)} is necessary for {being(a)}.", f"Everyone who is {lit(a)} is {lit(c)}, too."])
    else:
        a, b = sorted(ante, key=lambda x: x[1])   # as the toolkit: a negated property never first
        both = f"neither {preds[a[0]]} nor {preds[b[0]]}" if a[1] and b[1] else f"{lit(a)} and {lit(b)}"
        s = f"Whoever is {both} is also {lit(cons[0])}."
    return s[0].upper() + s[1:]


def puzzle(rng, family, want):
    """One checked puzzle of a family with the wanted answer -> (problem, answer)."""
    while True:
        prem, concl, words = draw(rng, family)
        if not counter_model(prem, None) or concl in prem or valid([], concl):
            continue                                  # premises that cannot hold together, or an empty conclusion
        if valid(prem, concl) != want:
            continue
        preds = puzzles._predicates(rng)
        who = rng.choice([x for x in puzzles.NAMES if not any(x in p for p in preds)])
        order = list(range(len(prem)))
        rng.shuffle(order)
        sents = [text_of(rng, prem[i], preds, who, words.get(i)) for i in order]
        lead, more = ["First", "To begin with", "To start with"], ["Next", "Moreover", "Second", "Plus", "Besides"]
        low = lambda s: s if s.startswith(who) else s[0].lower() + s[1:]  # noqa: E731
        body = f"{rng.choice(lead)}, {low(sents[0])}" + "".join(f" {rng.choice(more)}, {low(s)}" for s in sents[1:])
        frame = rng.choice(["Here comes an argument", "Consider the following argument", "Someone puts forward this "
                            "argument", "Here is an argument about people and their relations"])
        text = (f'"{frame}: {body} {rng.choice(["Therefore", "Hence", "It follows that", "So"])}, '
                f'{low(text_of(rng, concl, preds, who))}"\nIs the argument, given the explicitly stated premises, '
                "deductively valid or invalid?\nOptions:\n- valid \n- invalid")
        return text, "valid" if want else "invalid"


def make(per, seed, families=FAMILIES, prefix="ffwide", source="bbhsynth", avoid=()):
    """per puzzles of each family, half of them valid; `avoid`: fingerprints of puzzles that must not come again
    (another set of this program's, so that a fit set and a readout share no puzzle)."""
    fps, rows, seen = data.bench_fingerprints(), [], set(avoid)
    for fam in families:
        rng, n = random.Random(f"ffwide:{seed}:{fam}"), 0
        while n < per:
            if fam == "toolkit":
                problem, answer = puzzles.formal_fallacies(rng)
                if (answer == "valid") != (n % 2 == 0):
                    continue
            else:
                problem, answer = puzzle(rng, fam, n % 2 == 0)
            f = data.fingerprint(problem)
            if f in fps or f in seen:
                continue
            seen.add(f)
            rows.append({"id": f"{prefix}_{fam}_{n}", "source": source, "task": "exact", "subject": "formal_fallacies",
                         "family": fam, "problem": problem, "answer": answer})
            n += 1
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="s198ff")
    ap.add_argument("--families", nargs="+", default=list(FAMILIES))
    ap.add_argument("--prefix", default="ffwide", help="the ids are PREFIX_<family>_<n>")
    ap.add_argument("--source", default="bbhsynth",
                    help="the items' source (a fit set takes a name of its own: a source the fit holds is not fitted)")
    ap.add_argument("--avoid", nargs="*", default=[], help="sets of this program whose puzzles must not come again")
    a = ap.parse_args()
    sets_dir = ROOT / "recipe" / "var" / "fastcheck" / "sets"
    avoid = {data.fingerprint(json.loads(x)["problem"]) for n in a.avoid
             for x in (sets_dir / f"{n}.jsonl").read_text(encoding="utf-8").split("\n") if x.strip()}
    rows = make(a.per, a.seed, tuple(a.families), a.prefix, a.source, avoid)
    out = sets_dir / f"{a.out}.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta = {"set": a.out, "per": a.per, "seed": a.seed, "items": len(rows), "prefix": a.prefix, "source": a.source,
            "avoid": a.avoid,
            "by_family": {f: dict(Counter(r["answer"] for r in rows if r["family"] == f)) for f in a.families}}
    (Path(__file__).resolve().parent / "sets").mkdir(exist_ok=True)
    (Path(__file__).resolve().parent / "sets" / f"{a.out}.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
