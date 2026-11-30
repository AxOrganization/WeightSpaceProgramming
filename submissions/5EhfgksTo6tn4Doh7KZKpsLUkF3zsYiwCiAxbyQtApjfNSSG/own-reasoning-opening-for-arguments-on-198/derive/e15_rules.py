"""e15_rules.py: the method's readings and its delivery rules, FIXED BEFORE ANY READING (see METHOD.md). The start (the
case's "base") is the parent's model. Comparisons are paired by problem (each problem's mean over its samples), SE over
problems; answers cut at the limit count as wrong.
  Gate P (the opening switches the start to a better way of working on the arguments): opening - start on fffit (our
          generated fitting arguments, two answers each) >= +8 points and >= 3 SE, or on its 'out' cells >= +12 and
          >= 3 SE; AND on the 'in' cells >= -3; AND on ffp (the shipped practice formal-fallacies puzzles) >= -10.
          Otherwise nothing is fitted.
  Gate R (an arm repairs the arguments, read on ffdev, which no opening or fit has seen): arm - start on ffdev >= +8
          and >= 3 SE, and on the 'in' cells >= -3.
  Delivery rule: the arms in their fixed order (ARMS: B, then U; our lab's order, METHOD.md "The layer"); the first
          that passes gate R and shows no BREAK on the guards is delivered, else nothing. A break (any one):
          the puzzles of the other 18 kinds (devguard) behind by more than 3.0 points and 3 SE, or one kind behind by
          more than 30; maths, IF1, IF2, four-option, stem4 or ten-option behind by more than 5.0 points and 3 SE;
          both IF sets together behind by more than 4.0; the share of answers cut at the limit in maths or a
          multiple-choice family up by more than 3 points; devguard's practice formal-fallacies puzzles behind by
          more than 30. (The guards catch a layer that broke something; they do not rank arms whose differences our
          lab found within the noise of these sets.)
  Reported, not deciding: every family's difference with its SE (marked when beyond 2 SE), ffdev by cell (shapes
  in/out x domain prac/new x gold), median answer tokens, the share of answers over 2,000 tokens, the share of wrong
  answers that call a valid argument invalid.
python e15_rules.py gateP DIR | gateR DIR ARM... | choose DIR ARM... | DIR        (DIR = $WSP_WORK/runs/<case>)"""
import collections
import gzip
import json
import math
import sys
from pathlib import Path

FAM = {"gsm8k": "word problems", "math": "maths", "bbhsynth": "puzzles", "ifsynth": "IF1", "tuluif": "IF2",
       "mmlucf": "four-option", "mmlupro4": "stem4", "mmlupro": "ten-option", "ffx": "arguments"}
GUARDS = ("devguard", "devmc4", "devmc10")
FF = "bbhsynth_formal_fallacies"
OPENINGS = ("o1", "o2")
ARMS = ("B", "U")      # the delivery order
BREAK_FAMILIES = ("maths", "IF1", "IF2", "four-option", "stem4", "ten-option")
ITEMS = {}


def items():
    if not ITEMS:
        from wsp.data import PRACTICE_DIR  # noqa: PLC0415  (our arguments, written there by e15_sets.py)
        ITEMS.update({r["id"]: r for r in map(json.loads, gzip.open(PRACTICE_DIR / "ffx.jsonl.gz", "rt"))})
    return ITEMS


def load(d, tag):
    for p in (Path(d) / f"{tag}.jsonl", Path(d) / f"{tag}.jsonl.gz"):
        if p.exists():
            op = gzip.open if p.suffix == ".gz" else open
            return [json.loads(x) for x in op(p, "rt") if x.strip()]
    return []


def ok(r):
    return int(bool(r["correct"]) and not r["cut"])


def fam(r):
    if r["id"].startswith(FF):
        return "practice FF"
    return FAM.get(r.get("source"), r.get("source"))


def means(rows, keep=lambda r: True):
    per = collections.defaultdict(list)
    for r in rows:
        if keep(r):
            per[r["id"]].append(ok(r))
    return {i: sum(v) / len(v) for i, v in per.items()}


def paired(a, b, keep=lambda r: True):
    ma, mb = means(a, keep), means(b, keep)
    v = [mb[i] - ma[i] for i in set(ma) & set(mb)]
    if len(v) < 2:
        return float("nan"), float("nan"), len(v)
    m = sum(v) / len(v)
    return 100 * m, 100 * math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)), len(v)


def acc(rows, keep=lambda r: True):
    m = means(rows, keep)
    return 100 * sum(m.values()) / len(m) if m else float("nan")


def cell(r, key):
    return items().get(r["id"], {}).get(key)


def out_cells(r):
    return cell(r, "shapes") == "out"


def in_cells(r):
    return cell(r, "shapes") == "in"


def med_tokens(rows):
    t = sorted(int(r["n_tokens"]) for r in rows)
    return t[len(t) // 2] if t else 0


def long_share(rows):
    return 100 * sum(int(r["n_tokens"]) > 2000 for r in rows) / len(rows) if rows else float("nan")


def v2i(rows):
    wrong = [r for r in rows if not ok(r)]
    vi = sum(1 for r in wrong if str(r.get("gold")) == "valid" and str(r.get("pred")) == "invalid")
    return f"{vi}/{len(wrong)}"


def table(d, tags, title):
    print(title)
    cells = [(s, dm) for s in ("in", "out") for dm in ("prac", "new")]
    print(f"  {'run':16s} {'all':>6s} " + " ".join(f"{s + '/' + dm:>9s}" for s, dm in cells) +
          f" {'valid':>6s} {'invalid':>7s} {'tokens':>7s} {'>2k%':>5s} {'v->i':>7s} {'cut%':>5s}")
    for t in tags:
        rows = load(d, t)
        if not rows:
            continue
        line = [f"{acc(rows):6.1f}"]
        for s, dm in cells:
            line.append(f"{acc(rows, lambda r, s=s, dm=dm: cell(r, 'shapes') == s and cell(r, 'domain') == dm):9.1f}")
        line.append(f"{acc(rows, lambda r: str(r.get('gold')) == 'valid'):6.1f}")
        line.append(f"{acc(rows, lambda r: str(r.get('gold')) == 'invalid'):7.1f}")
        cutp = 100 * sum(bool(r['cut']) for r in rows) / len(rows)
        print(f"  {t:16s} " + " ".join(line) + f" {med_tokens(rows):7d} {long_share(rows):5.1f} {v2i(rows):>7s} "
              f"{cutp:5.1f}  (n {len(rows)})")


def gate_p(d, verbose=True):
    """-> the opening to fit, or None."""
    base, bp = load(d, "base__fffit"), load(d, "base__ffp")
    good = []
    if verbose:
        table(d, ["base__fffit"] + [f"base__fffit.{o}" for o in OPENINGS], "fffit (our generated fitting arguments)")
        table(d, ["base__ffp"] + [f"base__ffp.{o}" for o in OPENINGS], "ffp (practice formal-fallacy copies)")
    for o in OPENINGS:
        e, ep = load(d, f"base__fffit.{o}"), load(d, f"base__ffp.{o}")
        if not base or not e:
            if verbose:
                print(f"  {o}: runs missing")
            continue
        a, ase, n = paired(base, e)
        x, xse, nx = paired(base, e, out_cells)
        i, ise, ni = paired(base, e, in_cells)
        p, pse, npp = paired(bp, ep) if bp and ep else (float("nan"), float("nan"), 0)
        passed = ((a >= 8 and a >= 3 * ase) or (x >= 12 and x >= 3 * xse)) and i >= -3 and not (p < -10) and npp > 0
        if passed:
            good.append((a, o))
        if verbose:
            print(f"  {o} - start: fffit {a:+.1f} +- {ase:.1f} ({n}); out cells {x:+.1f} +- {xse:.1f} ({nx}); in cells "
                  f"{i:+.1f} +- {ise:.1f} ({ni}); ffp {p:+.1f} +- {pse:.1f} ({npp}) -> {'PASS' if passed else 'fail'}")
    best = max(good)[1] if good else None
    if verbose:
        print(f"GATE P: {'GO with ' + best if best else 'STOP'}")
    return best


def gate_r(d, arm):
    base, e = load(d, "base__ffdev"), load(d, f"{arm}__ffdev")
    if not base or not e:
        return None
    a, ase, n = paired(base, e)
    i, ise, ni = paired(base, e, in_cells)
    return (a >= 8 and a >= 3 * ase and i >= -3), a, ase, i


def cutp(rows, f):
    rs = [r for r in rows if fam(r) == f]
    return 100 * sum(bool(r["cut"]) for r in rs) / len(rs) if rs else 0.0


def judge(d, arm, verbose=True):
    """-> (deliverable, ffdev gain): gate R passed, guards read, no break (the delivery rule in the docstring)."""
    g = gate_r(d, arm)
    if g is None:
        return False, float("nan")
    passed, a, ase, i = g
    base, ed = [], []
    for s in GUARDS:
        base += load(d, f"base__{s}")
        ed += load(d, f"{arm}__{s}")
    have = bool(set(r["id"] for r in base) & set(r["id"] for r in ed))
    lines, broke = [], []
    for f in sorted({fam(r) for r in base}, key=str):
        m, se, k = paired(base, ed, lambda r, f=f: fam(r) == f)
        if f in BREAK_FAMILIES and m < -5.0 and m < -3 * se:
            broke.append(f)
        lines.append(f"    {f:14s} {m:+6.2f} +- {se:4.2f} ({k}){'  <-- below 2 SE' if m < -2 * se else '  <-- above 2 SE' if m > 2 * se else ''}"
                     f"   cut {cutp(ed, f):4.1f}% (start {cutp(base, f):4.1f}%)")
    pz, pzse, _ = paired(base, ed, lambda r: fam(r) == "puzzles")
    kinds = {}
    for r in base:
        if fam(r) == "puzzles":
            kinds[r["id"].rsplit("_", 1)[0]] = 1
    worst = min((paired(base, ed, lambda r, k=k: r["id"].rsplit("_", 1)[0] == k)[0] for k in kinds), default=0.0)
    ifm, ifse, _ = paired(base, ed, lambda r: fam(r) in ("IF1", "IF2"))
    pff = paired(base, ed, lambda r: fam(r) == "practice FF")[0]
    cuts_ok = all(cutp(ed, f) <= cutp(base, f) + 3.0 for f in ("maths", "four-option", "stem4", "ten-option"))
    rules = {"gate R (ffdev >= +8 & 3 SE, in cells >= -3)": passed, "guards read": have,
             "puzzles not behind by > 3.0 and 3 SE, no kind behind by > 30":
                 have and not (pz < -3.0 and pz < -3 * pzse) and not (worst < -30),
             "maths, IF1, IF2, four-option, stem4, ten-option not behind by > 5.0 and 3 SE": have and not broke,
             "IF together not behind by > 4.0": have and not (ifm < -4.0),
             "cuts up <= 3 points": have and cuts_ok,
             "practice FF not behind by > 30": have and not (pff < -30)}
    if verbose:
        print(f"\n{arm} - start (paired by problem): ffdev {a:+.1f} +- {ase:.1f}, in cells {i:+.1f}")
        print("\n".join(lines) if have else "    (guards not read)")
        if have:
            print(f"    worst puzzle kind {worst:+.1f}; puzzles {pz:+.2f} +- {pzse:.2f}; IF together {ifm:+.2f} +- {ifse:.2f}")
        for k, v in rules.items():
            print(f"    {'PASS' if v else ('BREAK' if have and k != 'gate R (ffdev >= +8 & 3 SE, in cells >= -3)' else 'fail')}  {k}")
    return all(rules.values()), a


def choose(d, arms):
    """The first arm, in the given (fixed) order, that passes gate R and shows no break; None when none does."""
    for arm in arms:
        if judge(d, arm, verbose=False)[0]:
            return arm
    return None


def main(d):
    print(f"READINGS (dir {d})")
    o = gate_p(d)
    arms = [a for a in ARMS if load(d, f"{a}__ffdev")]
    table(d, ["base__ffdev"] + [f"{a}__ffdev" for a in arms], "\nffdev (our generated arguments, never fitted)")
    for arm in arms:
        judge(d, arm)
    best = choose(d, arms)
    print(f"\nDELIVERY RULE (order {', '.join(ARMS)}): {'GO with ' + best + ' (opening ' + str(o) + ')' if best else 'NO-GO'}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gateP":
        print(gate_p(sys.argv[2], verbose=False) or "STOP")
    elif cmd == "gateR":   # the arms past gate R, in the given order
        res = [(gate_r(sys.argv[2], a), a) for a in sys.argv[3:]]
        print(" ".join(a for g, a in res if g and g[0]) or "NONE")
    elif cmd == "choose":
        print(choose(sys.argv[2], sys.argv[3:]) or "NONE")
    else:
        main(cmd)
