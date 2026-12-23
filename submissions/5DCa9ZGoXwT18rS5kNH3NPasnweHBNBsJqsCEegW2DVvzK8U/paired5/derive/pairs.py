"""Generate paired reasoning traces. Each pair changes what is asked, keeping the evidence fixed."""

import random
from fractions import Fraction


def options(rng, pool, target, position):
    assert len(pool) == len(set(pool)) == 4 and target in pool
    opts = sorted(set(pool) - {target})
    rng.shuffle(opts)
    opts.insert(position, target)
    return list(map(str, opts))


def conditional(rng):
    a, b, c, d = rng.sample(range(5, 60), 4)
    who, kind = rng.choice(
        [
            ("visitors", "annual passes"),
            ("members", "silver badges"),
            ("applicants", "certificates"),
            ("students", "scholarships"),
        ]
    )
    loc, other = rng.choice([("East", "West"), ("North", "South"), ("Red", "Green")])
    stem = f"Of {a + b} {who} from {loc}, {a} have {kind}. Of {c + d} from {other}, {c} have {kind}. One person is chosen uniformly."
    pool = [
        Fraction(a, a + c),
        Fraction(a, a + b),
        Fraction(a, a + b + c + d),
        Fraction(a + c, a + b + c + d),
    ]
    if len(set(pool)) < 4:
        return (yield from conditional(rng))
    for event, total, ix, question in [
        (
            f"holders of {kind}",
            a + c,
            0,
            f"the person has one of the {kind}, how likely is it they are from {loc}?",
        ),
        (
            f"people from {loc}",
            a + b,
            1,
            f"the person is from {loc}, how likely is it they have one of the {kind}?",
        ),
    ]:
        question = stem + " Given that " + question
        why = f"Restrict the sample to {event}. That leaves {total} people, of whom {a} meet both conditions. Dividing by the total population would give the joint probability. The conditional probability is {a}/{total} = {pool[ix]}."
        yield question, pool, pool[ix], why


def weighted(rng):
    left, right = rng.sample(range(12, 77), 2)
    n, m = rng.sample(range(2, 12), 2)
    unit = rng.choice(["points", "minutes", "credits", "hours"])
    stem = f"Group Red has {n} people and an average of {left} {unit}. Group Blue has {m} people and an average of {right} {unit}."
    total = n * left + m * right
    pool = [
        Fraction(total, n + m),
        Fraction(left + right, 2),
        Fraction(n * right + m * left, n + m),
        Fraction(total, n + m - 1),
    ]
    if len(set(pool)) < 4 or total % (n + m) or (left + right) % 2:
        return (yield from weighted(rng))
    for i, (q, why) in enumerate(
        [
            (
                "What is the mean for all individuals taken together?",
                f"Count each person once. The totals are {n} times {left} and {m} times {right}, together {total}. Divide by {n + m} people, giving {pool[0]} {unit}.",
            ),
            (
                "If each group counts equally, what is the mean of the two group averages?",
                f"The two groups have equal weight in this question even though their sizes differ. Add {left} and {right}, then divide by two to get {pool[1]} {unit}.",
            ),
        ]
    ):
        yield stem + " " + q, pool, pool[i], why


def constraint(rng):
    from itertools import permutations

    names = rng.sample(
        [
            "Omar",
            "Lucy",
            "Hana",
            "Nora",
            "Ren",
            "Wade",
            "Imani",
            "Felix",
            "Nils",
            "Safi",
            "Quinn",
            "Uma",
            "Thea",
            "Dev",
        ],
        4,
    )
    a, b, c, d = names
    step = rng.choice(["presents", "arrives", "speaks", "performs"])
    stem = f"Four people take consecutive turns. {a} {step} before {b}. {c} {step} immediately after {b}. {d} {step} before {c}."
    valid = [
        p
        for p in permutations(names)
        if p.index(a) < p.index(b) and p.index(c) == p.index(b) + 1 and p.index(d) < p.index(c)
    ]
    for j in (2, 3):
        assert {p[j] for p in valid} == {names[j - 1]}
        place = ["third", "last"][j - 2]
        q = stem + f" Who {step} {place}?"
        why = f"Treat {b} followed by {c} as a single block. {d} must precede the block since nobody can come between those two. {a} also precedes it. Either of the first two orders works. Thus {b} takes third place and {c} takes the last place. The requested person is {names[j - 1]}."
        yield q, names, names[j - 1], why


def rates(rng):
    a, b = rng.sample([2, 3, 4, 5, 6, 8, 9], 2)
    c = rng.randint(6, 25)
    if a == 2 * b or b == 2 * a:
        return (yield from rates(rng))
    d = c * a * b
    obj, dist, time = rng.choice(
        [
            ("robot", "meters", "seconds"),
            ("cyclist", "kilometers", "hours"),
            ("boat", "miles", "hours"),
        ]
    )
    stem = f"A {obj} travels {d} {dist} at {a} {dist} per {time[:-1]} and another {d} {dist} at {b} {dist} per {time[:-1]}. There are no stops."
    pool = [Fraction(2 * d, d // a + d // b), Fraction(a + b, 2), Fraction(a), Fraction(b)]
    for i, (q, why) in enumerate(
        [
            (
                "What is the average speed over the entire trip?",
                f"Each leg covers the same distance. The two times are {d // a} and {d // b} {time}. Thus divide {2 * d} by {d // a + d // b}, giving {pool[0]}.",
            ),
            (
                "What is the arithmetic mean of the two listed speed readings?",
                f"The question assigns equal weight to both speed readings. Elapsed time matters for the whole trip but is irrelevant here. Their mean is ({a} + {b}) / 2 = {pool[1]}.",
            ),
        ]
    ):
        yield stem + " " + q, pool, pool[i], why


def examples(seed, n):
    r = random.Random(seed)
    used = set()
    emitted = 0
    kinds = []
    while emitted < n:
        if not kinds:
            kinds = [constraint, conditional, weighted, rates]
            r.shuffle(kinds)
        if emitted % 4 == 0:
            positions = r.sample(range(4), 4)
        make = kinds.pop()
        rows = list(make(r))
        if len(rows) != 2 or any(q in used for q, *_ in rows):
            continue
        r.shuffle(rows)
        for question, pool, answer, reason in rows:
            used.add(question)
            pos = positions.pop()
            yield question, options(r, pool, answer, pos), pos, reason
            emitted += 1
            if emitted == n:
                break
