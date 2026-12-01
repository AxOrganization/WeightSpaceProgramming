"""Our own deductive-argument generator for the formal-fallacies kind, with exact gold labels.

Semantics: monadic first-order logic with named individuals (standard: universals carry no existential import,
the domain is not empty). A statement is one of
  ("all", phi, psi)      everyone who is phi is psi
  ("some", phi)          somebody is phi
  ("notall", phi, psi)   not everyone who is phi is psi  (= somebody is phi and not psi)
  ("fact", c, phi)       the individual c is phi
where phi/psi are formulas over predicate indices: ("at", i), ("not", f), ("and", f, g), ("or", f, g).
Validity is decided exactly: in monadic logic a counter-model exists iff each requirement (a type for every named
individual, a witness for every particular premise, a witness against a universal conclusion) can be met by an
individual type (a truth assignment to the k predicates) allowed by every universal premise (and by the negated
conclusion when that is universal in effect). Types are independent, so the check is per requirement.

Shape sets: "in" = only the sentence shapes of the shipped practice puzzles (atomic facts; whoever / everyone who /
sufficient / necessary with a literal, two-literal conjunction or neither-nor if-part and a literal then-part);
"out" = at least one other standard shape (a disjunction, no / nobody, some / somebody / not every, every-A-is,
compound facts). Domains: "prac" = the practice puzzles' own (football clubs, family relations, our own names);
"new" = our own (societies, firms, hobbies).

python3 ff_gen.py selftest            # checker unit tests + agreement with the 128 shipped practice golds
python3 ff_gen.py make OUT.jsonl.gz N SEED   # N items balanced over shape x domain x gold
"""
import gzip
import itertools
import json
import random
import re
import sys

# ------------------------------------------------------------------------------------------------- semantics


def ev(f, t):
    op = f[0]
    if op == "at":
        return t[f[1]]
    if op == "not":
        return not ev(f[1], t)
    if op == "and":
        return ev(f[1], t) and ev(f[2], t)
    if op == "or":
        return ev(f[1], t) or ev(f[2], t)
    raise ValueError(f)


def neg(f):
    return f[1] if f[0] == "not" else ("not", f)


def valid(prems, concl, k):
    """True iff every model of the premises makes the conclusion true."""
    types = list(itertools.product([False, True], repeat=k))
    alls = [s for s in prems if s[0] == "all"]
    allowed = [t for t in types if all((not ev(s[1], t)) or ev(s[2], t) for s in alls)]
    needs = []                                    # formulas each needing one individual of an allowed type
    consts = {}
    for s in prems:
        if s[0] == "some":
            needs.append(s[1])
        elif s[0] == "notall":
            needs.append(("and", s[1], neg(s[2])))
        elif s[0] == "fact":
            consts.setdefault(s[1], []).append(s[2])
    c0 = concl[0]
    if c0 == "all":                               # its negation: somebody is phi and not psi
        needs.append(("and", concl[1], neg(concl[2])))
    elif c0 == "some":                            # its negation: everyone is not phi
        allowed = [t for t in allowed if not ev(concl[1], t)]
    elif c0 == "notall":                          # its negation: everyone who is phi is psi
        allowed = [t for t in allowed if (not ev(concl[1], t)) or ev(concl[2], t)]
    elif c0 == "fact":
        consts.setdefault(concl[1], []).append(neg(concl[2]))
    for fs in consts.values():
        needs.append(_conj(fs))
    if not needs:
        needs.append(("or", ("at", 0), ("not", ("at", 0))))   # the domain is not empty
    counter = all(any(ev(f, t) for t in allowed) for f in needs)
    return not counter


def _conj(fs):
    f = fs[0]
    for g in fs[1:]:
        f = ("and", f, g)
    return f


def consistent(prems, k):
    """Some model makes every premise true (otherwise everything follows)."""
    return not valid(prems, ("fact", "__z", ("and", ("at", 0), ("not", ("at", 0)))), k)


# ------------------------------------------------------------------------------------------------- English
ROLE_SETS = {
    "football": (["a supporter", "a critic", "a fan", "an expert", "a devotee", "a former member", "a follower",
                  "an opponent", "a backer", "an admirer"],
                 ["FC Brightwater", "Dynamo Velk", "Valemont Athletic", "Sporting Calderon", "Union Ostara",
                  "Nordvik United", "Kestrel Town", "Harbor City FC"]),
    "family": (["a cousin", "an uncle", "a half-sister", "a close friend", "a brother", "a nephew", "a grandson",
                "an aunt", "a stepsister", "a schoolmate", "a workmate", "a classmate", "an ancestor",
                "a great-grandfather"], None),
    "society": (["a member", "a patron", "a subscriber", "a volunteer", "a sponsor", "a founder", "a trustee",
                 "an honorary member"],
                ["the Orchard Chess Society", "Linden Gallery", "Harbor Monthly", "Cedar Theatre", "the Marlow Book Club",
                 "the Alder Choir", "the Fenwick Rowing Club", "the Quarry Hill Museum"]),
    "firm": (["an employee", "a consultant", "a supplier", "a client", "an auditor", "a partner", "a contractor",
              "a shareholder"],
             ["Quillon Labs", "Ostrava Freight", "Bellwether Bank", "Tamsin Foods", "Corvid Systems", "Pellam Studios",
              "Ardent Mills"]),
    "hobby": (None, ["a collector of antique maps", "a reader of crime novels", "a player of the oboe",
                     "a speaker of Welsh", "an owner of a sailboat", "a grower of orchids", "a keeper of bees",
                     "a builder of model ships", "a fan of silent films", "a maker of quilts", "a climber of glaciers",
                     "a student of Sanskrit"]),
}
NAMES = ["Fenna", "Nadine", "Ione", "Amberly", "Marisol", "Leopold", "Joaquin", "Eamon", "Tobias", "Greta", "Odile",
         "Rasmus", "Talia", "Wendell", "Priya", "Casimir", "Mirela", "Bertil", "Soraya", "Anouk", "Lucan", "Hedda",
         "Ilario", "Junia", "Kaspar", "Liesel", "Matteo", "Noor", "Osric", "Pia"]
DOMAINS = {"prac": ["football", "family"], "new": ["society", "firm", "hobby"]}
INTROS = {"prac": ["Someone puts forward this argument", "Here comes an argument",
                   "Here is an argument about people and their relations", "Consider the following argument"],
          "new": ["Look at the following argument", "Here is a piece of reasoning", "An argument is given below",
                  "Someone reasons as follows"]}
OPEN = ["First", "Second", "Next", "Plus", "Moreover", "Besides", "To begin with", "To start with"]
OPEN_NEW = ["Furthermore", "Also", "In addition"]
THUS = ["Therefore", "Hence", "So", "It follows that"]
THUS_NEW = ["Consequently", "Thus"]


def predicates(rng, domain, k):
    kind = rng.choice(DOMAINS[domain])
    roles, ents = ROLE_SETS[kind]
    out = set()
    while len(out) < k:
        if kind == "family":
            out.add(f"{rng.choice(roles)} of {rng.choice(NAMES)}")
        elif kind == "hobby":
            out.add(rng.choice(ents))
        else:
            out.add(f"{rng.choice(roles)} of {rng.choice(ents)}")
    return sorted(sorted(out), key=lambda _: rng.random())   # sorted first: independent of string hashing


def bare(np):                                      # "a member of X" -> "member of X"
    return re.sub(r"^an? ", "", np)


def lit(f, P):
    return ("not " + P[f[1][1]]) if f[0] == "not" else P[f[1]]


def is_lit(f):
    return f[0] == "at" or (f[0] == "not" and f[1][0] == "at")


def phrase(f, P):
    """An if-part / then-part phrase: literal, 'A and B', 'A or B', 'neither A nor B'."""
    if is_lit(f):
        return lit(f, P)
    if f[0] == "and" and f[1][0] == "not" and f[2][0] == "not" and is_lit(f[1]) and is_lit(f[2]):
        return f"neither {P[f[1][1][1]]} nor {P[f[2][1][1]]}"
    if f[0] in ("and", "or") and is_lit(f[1]) and is_lit(f[2]):
        return f"{lit(f[1], P)} {f[0]} {lit(f[2], P)}"
    raise ValueError(f)


def being(f, P):
    return phrase(f, P).replace("not ", "not being ", 1) if phrase(f, P).startswith("not ") else "being " + phrase(f, P)


def render(s, P, rng, shapes):
    """One statement in English; `shapes` = 'in' restricts to the practice puzzles' sentence shapes."""
    if s[0] == "fact":
        return f"{s[1]} is {phrase(s[2], P)}"
    if s[0] == "some":
        f = s[1]
        if f[0] == "and" and f[1][0] == "at" and rng.random() < 0.5:
            return f"some {bare(P[f[1][1]])} is {phrase(f[2], P)}"
        return rng.choice(["somebody is ", "there is somebody who is "]) + phrase(f, P)
    if s[0] == "notall":
        if s[1][0] == "at" and rng.random() < 0.6:
            return f"not every {bare(P[s[1][1]])} is {phrase(s[2], P)}"
        return f"not everyone who is {phrase(s[1], P)} is {phrase(s[2], P)}"
    a, b = s[1], s[2]
    pa, pb = phrase(a, P), phrase(b, P)
    opts = [f"whoever is {pa} is also {pb}"] if a[0] == "and" else [f"whoever is {pa} is {pb}"]
    if is_lit(a):
        opts += [f"everyone who is {pa} is {pb}, too", f"whoever is {pa} is {pb}"]
    if is_lit(a) and is_lit(b):
        opts += [f"{being(a, P)} is sufficient for {being(b, P)}", f"{being(b, P)} is necessary for {being(a, P)}"]
    if shapes == "out":
        if a[0] == "at" and is_lit(b):
            opts += [f"every {bare(P[a[1]])} is {pb}"]
            if b[0] == "not":
                opts += [f"no {bare(P[a[1]])} is {P[b[1][1]]}", f"nobody is both {P[a[1]]} and {P[b[1][1]]}"]
        if a[0] == "at" and b[0] == "or":
            opts += [f"every {bare(P[a[1]])} is {pb}", f"whoever is {pa} is either {pb.replace(' or ', ' or ')}"]
        if a[0] == "or":
            opts += [f"being {pa} is sufficient for being {pb}" if is_lit(b) and b[0] == "at" else f"whoever is {pa} is {pb}"]
    return rng.choice(opts)


def cap(s):
    return s[0].upper() + s[1:]


def to_problem(prems, concl, P, rng, shapes, domain):
    intro = rng.choice(INTROS[domain])
    opens = OPEN + (OPEN_NEW if shapes == "out" else [])
    thus = THUS + (THUS_NEW if shapes == "out" else [])
    first = rng.choice(["First", "To begin with", "To start with"])
    seq = [first] + [rng.choice([o for o in opens if o not in ("First", "To begin with", "To start with")])
                     for _ in prems[1:]]
    body = " ".join(f"{o}, {render(s, P, rng, shapes)}." for o, s in zip(seq, prems))
    c = f"{rng.choice(thus)}, {render(concl, P, rng, shapes)}."
    arg = f"\"{intro}: {body} {c}\""
    return (arg + "\nIs the argument, given the explicitly stated premises, deductively valid or invalid?"
            "\nOptions:\n- valid \n- invalid")


# ------------------------------------------------------------------------------------------------- sampling
def L(rng, i):
    return ("at", i) if rng.random() < 0.6 else ("not", ("at", i))


def conj2(rng, i, j):
    """Two literals joined by 'and', the positive one first ('A and not B'); two negatives read 'neither A nor B'."""
    a, b = L(rng, i), L(rng, j)
    if a[0] == "not" and b[0] == "at":
        a, b = b, a
    return ("and", a, b)


def antecedent(rng, idx, shapes):
    r = rng.random()
    if len(idx) >= 2 and r < 0.30:
        return conj2(rng, idx[0], idx[1]), idx[:2]
    if len(idx) >= 2 and r < 0.38:
        return ("and", ("not", ("at", idx[0])), ("not", ("at", idx[1]))), idx[:2]
    if shapes == "out" and len(idx) >= 2 and r < 0.58:
        return ("or", ("at", idx[0]), ("at", idx[1])), idx[:2]
    return L(rng, idx[0]), idx[:1]


def statement(rng, k, shapes, name, focus):
    """A random premise; `focus` biases which predicates it uses so the premises chain."""
    pool = list(range(k))
    rng.shuffle(pool)
    if focus is not None and rng.random() < 0.7:
        pool.remove(focus)
        pool.insert(0, focus)
    r = rng.random()
    if r < 0.30:                                   # a fact about the named individual
        if shapes == "out" and rng.random() < 0.35:
            a, b = pool[0], pool[1]
            f = rng.choice([("or", ("at", a), ("at", b)), ("and", ("not", ("at", a)), ("not", ("at", b))),
                            ("and", ("at", a), ("not", ("at", b)))])
            return ("fact", name, f), pool[1]
        return ("fact", name, L(rng, pool[0])), pool[0]
    if shapes == "out" and r < 0.42:
        if rng.random() < 0.5:
            return ("some", ("and", ("at", pool[0]), L(rng, pool[1]))), pool[1]
        return ("notall", ("at", pool[0]), ("at", pool[1])), pool[1]
    ante, used = antecedent(rng, pool, shapes)
    rest = [i for i in pool if i not in used] or pool[-1:]
    if shapes == "out" and len(rest) >= 2 and rng.random() < 0.25 and ante[0] == "at":
        cons = ("or", ("at", rest[0]), ("at", rest[1]))
    else:
        cons = L(rng, rest[0])
    return ("all", ante, cons), rest[0]


def conclusion(rng, k, shapes, name, has_fact):
    pool = list(range(k))
    rng.shuffle(pool)
    if has_fact and rng.random() < 0.7:
        return ("fact", name, L(rng, pool[0]))
    if shapes == "out" and rng.random() < 0.35:
        if rng.random() < 0.5:
            return ("some", ("and", ("at", pool[0]), L(rng, pool[1])))
        return ("notall", ("at", pool[0]), ("at", pool[1]))
    if rng.random() < 0.35:
        return ("all", conj2(rng, pool[0], pool[1]), L(rng, pool[2]))
    return ("all", L(rng, pool[0]), L(rng, pool[1]))


def has_out(st):
    def fo(f):
        return f[0] == "or" or any(fo(g) for g in f[1:] if isinstance(g, tuple))
    for s in st:
        if s[0] in ("some", "notall"):
            return True
        if s[0] == "fact" and not is_lit(s[2]):
            return True
        if s[0] == "all" and (fo(s[1]) or fo(s[2])):
            return True
    return False


def sample(rng, shapes, domain, want_valid):
    for _ in range(4000):
        k = rng.choice([3, 3, 4])
        name = rng.choice(NAMES)
        n = rng.choices([2, 3, 4], weights=[0.45, 0.4, 0.15])[0]
        prems, focus = [], None
        for _ in range(n):
            s, focus = statement(rng, k, shapes, name, focus)
            prems.append(s)
        concl = conclusion(rng, k, shapes, name, any(s[0] == "fact" for s in prems))
        st = prems + [concl]
        if shapes == "out" and not has_out(st):
            continue
        if shapes == "in" and has_out(st):
            continue
        if not consistent(prems, k):
            continue
        if valid([], concl, k):                    # a conclusion true in every model
            continue
        if repr(concl) in {repr(s) for s in prems}:  # the conclusion only repeats a premise
            continue
        v = valid(prems, concl, k)
        if v != want_valid:
            continue
        used = {i for s in st for i in re.findall(r"'at', (\d+)", repr(s))}
        if len(used) < k:                          # every predicate is used
            continue
        P = predicates(rng, domain, k)
        prob = to_problem(prems, concl, P, rng, shapes, domain)
        if re.search(r"\b(no|nobody|some|somebody|every|either|or)\b", prob.split("\nIs the argument")[0]) and shapes == "in":
            if re.search(r"\b(no|nobody|somebody|either)\b|\bsome \w|\bevery \w", prob.split("\nIs the argument")[0]):
                continue
        return {"problem": prob, "answer": "valid" if v else "invalid", "shapes": shapes, "domain": domain,
                "n_prem": n, "k": k, "logic": repr(st)}
    raise RuntimeError("no sample")


def make(out, n, seed):
    rng = random.Random(seed)
    items, seen = [], set()
    cells = [(s, d, v) for s in ("in", "out") for d in ("prac", "new") for v in (True, False)]
    i = 0
    while len(items) < n:
        s, d, v = cells[i % len(cells)]
        i += 1
        it = sample(rng, s, d, v)
        if it["problem"] in seen:
            continue
        seen.add(it["problem"])
        it["id"] = f"ffx_{seed}_{len(items)}"
        items.append(it)
    with gzip.open(out, "wt") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    return items


# ------------------------------------------------------------------------------------------------- self-test
def parse_practice(problem):
    """Our own reading of the shipped practice puzzles (their shapes only) -> (prems, concl, k) or None."""
    m = re.match(r'"[^:"]+: (.+) (?:Therefore|Hence|It follows that|So), (.+)\."\nIs the argument', problem, flags=re.S)
    if not m:
        return None
    body, ctext = m.group(1), m.group(2)
    pieces = [x for x in re.split(r"(?:^|(?<=\.) )(?:" + "|".join(OPEN) + r"), ", body) if x]
    P = {}

    def pid(np):
        np = np.strip()
        return P.setdefault(np, len(P))

    def litp(t):
        t = t.strip()
        return ("not", ("at", pid(t[4:]))) if t.startswith("not ") else ("at", pid(t))

    def ante(t):
        n = re.match(r"neither (.+) nor (.+)$", t)
        if n:
            return ("and", ("not", ("at", pid(n.group(1)))), ("not", ("at", pid(n.group(2)))))
        parts = re.split(r" and (?=(?:not )?an? )", t)
        if len(parts) == 2:
            return ("and", litp(parts[0]), litp(parts[1]))
        return litp(t)

    def sent(s):
        s = s.rstrip(".")
        for rx, f in [(r"[Ww]hoever is (.+) is also (.+)$", lambda a, b: ("all", ante(a), litp(b))),
                      (r"[Ee]veryone who is (.+?) is (.+), too$", lambda a, b: ("all", ante(a), litp(b))),
                      (r"[Ww]hoever is (.+?) is (.+)$", lambda a, b: ("all", ante(a), litp(b)))]:
            mm = re.match(rx, s)
            if mm:
                return f(mm.group(1), mm.group(2))
        mm = re.match(r"([Nn]ot being|[Bb]eing) (.+?) is (sufficient|necessary) for (not being|being) (.+)$", s)
        if mm:
            x = ("not", ("at", pid(mm.group(2)))) if mm.group(1).lower() == "not being" else ("at", pid(mm.group(2)))
            y = ("not", ("at", pid(mm.group(5)))) if mm.group(4) == "not being" else ("at", pid(mm.group(5)))
            return ("all", x, y) if mm.group(3) == "sufficient" else ("all", y, x)
        mm = re.match(r"(\w+) is (.+)$", s)
        if mm:
            return ("fact", mm.group(1).lower(), litp(mm.group(2)))
        return None

    prems = [sent(x) for x in pieces]
    concl = sent(ctext)
    if concl is None or not all(prems):
        return None
    return prems, concl, len(P)


def selftest():
    A, B, C = ("at", 0), ("at", 1), ("at", 2)
    nB = ("not", B)
    cases = [  # (premises, conclusion, k, expected)
        ([("all", A, B), ("all", B, C)], ("all", A, C), 3, True),                 # Barbara
        ([("all", A, B), ("all", C, B)], ("all", A, C), 3, False),                # undistributed middle
        ([("all", A, B), ("fact", "c", A)], ("fact", "c", B), 2, True),           # modus ponens
        ([("all", A, B), ("fact", "c", B)], ("fact", "c", A), 2, False),          # affirming the consequent
        ([("all", A, B), ("fact", "c", ("not", A))], ("fact", "c", nB), 2, False),  # denying the antecedent
        ([("all", A, B), ("fact", "c", nB)], ("fact", "c", ("not", A)), 2, True),   # modus tollens
        ([("all", A, nB), ("some", ("and", C, A))], ("notall", C, B), 3, True),   # Ferio
        ([("all", A, B)], ("some", ("and", A, B)), 2, False),                     # existential fallacy
        ([("fact", "c", ("or", A, B)), ("fact", "c", ("not", A))], ("fact", "c", B), 2, True),  # disjunctive syllogism
        ([("fact", "c", ("or", A, B)), ("fact", "c", A)], ("fact", "c", nB), 2, False),         # affirming a disjunct
        ([("all", ("or", A, B), C), ("fact", "c", B)], ("fact", "c", C), 3, True),
        ([("all", A, ("or", B, C)), ("fact", "c", A), ("fact", "c", nB)], ("fact", "c", C), 3, True),
        ([("all", A, B)], ("all", B, A), 2, False),                               # illicit conversion
        ([("all", A, B)], ("all", ("not", B), ("not", A)), 2, True),              # contraposition
        ([("some", ("and", A, B)), ("all", B, C)], ("some", ("and", A, C)), 3, True),  # Darii
        ([("notall", A, B)], ("some", ("and", A, ("not", B))), 2, True),
    ]
    bad = [(i, c) for i, (p, c, k, e) in enumerate(cases) if valid(p, c, k) != e]
    print("unit cases:", len(cases) - len(bad), "/", len(cases), "OK", bad or "")
    from wsp.data import PRACTICE_DIR  # the toolkit's shipped practice puzzles
    rs = [json.loads(x) for x in gzip.open(PRACTICE_DIR / "bbhsynth.jsonl.gz", "rt") if x.strip()]
    ff = [r for r in rs if r["subject"] == "formal_fallacies"]
    agree = parsed = 0
    miss = []
    for r in ff:
        q = parse_practice(r["problem"])
        if q is None:
            miss.append(r["id"])
            continue
        parsed += 1
        v = "valid" if valid(*q) else "invalid"
        agree += v == r["answer"]
        if v != r["answer"]:
            miss.append(("DISAGREE", r["id"]))
    print(f"practice FF: parsed {parsed}/{len(ff)}, gold agreement {agree}/{parsed}", miss[:8])


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    elif sys.argv[1] == "make":
        items = make(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
        import collections
        print(len(items), collections.Counter((i["shapes"], i["domain"], i["answer"]) for i in items))
