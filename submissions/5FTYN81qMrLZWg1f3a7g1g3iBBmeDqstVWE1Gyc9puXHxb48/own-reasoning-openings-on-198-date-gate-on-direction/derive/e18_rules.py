"""e18_rules.py: the method's readings and its delivery rules, FIXED BEFORE ANY READING (see METHOD.md). The start (the
case's "base") is the parent's model. Comparisons are paired by problem (each problem's mean over its samples), SE over
problems; answers cut at the limit count as wrong.
  Gate P   (the argument opening switches the start to a better way of working on the arguments): o2 - start on fffit
           (our generated fitting arguments, two answers each) >= +8 points and >= 3 SE, or on its 'out' cells >= +12
           and >= 3 SE; AND on the 'in' cells >= -3; AND on ffp (the shipped practice formal-fallacies puzzles) >= -10.
           Otherwise nothing is fitted.
  Gate PL  (the ordering opening does the same on the orderings): L3 - start on ldfit (our generated fitting orderings,
           two answers each) >= +4 points and >= 3 SE, or on its 'out' cells >= +8 and >= 3 SE; AND on the 'in' cells
           >= -3; AND on ldp (the shipped practice five- / seven-object puzzles) >= -5. Otherwise arms E and C are
           not fitted.
  Gate PD  (the date opening did not go wrong in the run): the date opening - start on dufit (our generated fitting
           dates) and dup (the shipped practice date puzzles) together, two answers each, >= 0 points; AND on dufit's
           cells whose stated date is today >= -3; AND on dup >= -5. Otherwise arm E is not fitted. (Its gain was
           measured in our lab, METHOD.md "The openings"; a single reading of +4 points and 3 SE, our earlier entry's
           bar, would stop a gain of that size about one time in three: METHOD.md "Gate PD".)
  Gate R   (an arm repairs what it was fitted on; read on ffdev / lddev / dudev, which no opening run or fit has seen):
           every arm: arm - start on ffdev >= +8 and >= 3 SE with the 'in' cells >= -3; C and E also on lddev >= +3 and
           >= 2 SE with the 'in' cells >= -3; E also on dudev (two answers of the arm to each problem) not behind by more
           than 2 points, and not behind by more than 3 on the cells whose stated date is today. (The date part's gain
           was measured in our lab, METHOD.md "The layer"; in the run dudev checks that it did not go wrong.)
  Delivery rule: the arms in their fixed order (ARMS: E, then C, then B; our lab's order, METHOD.md "The layer"); the first
           that passes gate R and shows no BREAK on the guards is delivered, else nothing. A break (any one): the
           puzzles of the kinds the layer does not repair (devguard) behind by more than 3.0 points and 3 SE,
           or one kind behind by more than 30; maths, IF1, IF2, four-option, stem4 or ten-option behind by more than
           5.0 points and 3 SE; both IF sets together behind by more than 4.0; the share of answers cut at the limit in
           maths or a multiple-choice family up by more than 3 points; devguard's practice formal-fallacies, five- /
           seven-object or date puzzles behind by more than 30. (The guards catch a layer that broke
           something; they do not rank arms whose differences our lab found within the noise of these sets.)
  Reported, not deciding: every family's difference with its SE (marked when beyond 2 SE), ffdev, lddev and dudev by cell,
  median answer tokens, the share of answers over 2,000 tokens, the share of wrong answers that call a valid argument
  invalid.
python e18_rules.py gateP DIR | gatePL DIR | gatePD DIR | gateR DIR ARM... | choose DIR ARM... | DIR  (DIR = $WSP_WORK/runs/<case>)"""
import collections
import gzip
import json
import math
import sys
from pathlib import Path

FAM = {"gsm8k": "word problems", "math": "maths", "bbhsynth": "puzzles", "ifsynth": "IF1", "tuluif": "IF2",
       "mmlucf": "four-option", "mmlupro4": "stem4", "mmlupro": "ten-option", "ffx": "arguments", "ldx": "orderings",
       "dux": "dates"}
GUARDS = ("devguard", "devmc4", "devmc10")
FF = "bbhsynth_formal_fallacies"
LDK = ("bbhsynth_logical_deduction_five_objects", "bbhsynth_logical_deduction_seven_objects")
DUK = "bbhsynth_date_understanding"
OPENING, LD_OPENING, DU_OPENING = "o2", "L3", "D2"
ARMS = ("E", "C", "B")      # the delivery order
BREAK_FAMILIES = ("maths", "IF1", "IF2", "four-option", "stem4", "ten-option")
ITEMS = {}


def items():
    if not ITEMS:
        from wsp.data import PRACTICE_DIR  # noqa: PLC0415  (our arguments, orderings and dates, written by e18_sets.py)
        for name in ("ffx", "ldx", "dux"):
            ITEMS.update({r["id"]: r for r in map(json.loads, gzip.open(PRACTICE_DIR / f"{name}.jsonl.gz", "rt"))})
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
    if r["id"].startswith(LDK):
        return "practice LD"
    if r["id"].startswith(DUK):
        return "practice DU"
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


def cutp_rows(rows):
    return 100 * sum(bool(r["cut"]) for r in rows) / len(rows) if rows else float("nan")


def v2i(rows):
    wrong = [r for r in rows if not ok(r)]
    vi = sum(1 for r in wrong if str(r.get("gold")) == "valid" and str(r.get("pred")) == "invalid")
    return f"{vi}/{len(wrong)}"


def ff_table(d, tags, title):
    print(title)
    cells = [(s, dm) for s in ("in", "out") for dm in ("prac", "new")]
    print(f"  {'run':18s} {'all':>6s} " + " ".join(f"{s + '/' + dm:>9s}" for s, dm in cells) +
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
        print(f"  {t:18s} " + " ".join(line) + f" {med_tokens(rows):7d} {long_share(rows):5.1f} {v2i(rows):>7s} "
              f"{cutp_rows(rows):5.1f}  (n {len(rows)})")


def ld_table(d, tags, title):
    print(title)
    cells = [(s, k) for s in ("in", "out") for k in (5, 7)]
    print(f"  {'run':18s} {'all':>6s} " + " ".join(f"{s}/{k}".rjust(7) for s, k in cells) +
          f" {'prac':>6s} {'new':>6s} {'tokens':>7s} {'>2k%':>5s} {'cut%':>5s}")
    for t in tags:
        rows = load(d, t)
        if not rows:
            continue
        line = [f"{acc(rows):6.1f}"]
        for s, k in cells:
            line.append(f"{acc(rows, lambda r, s=s, k=k: cell(r, 'shapes') == s and cell(r, 'n_obj') == k):7.1f}")
        for dm in ("prac", "new"):
            line.append(f"{acc(rows, lambda r, dm=dm: cell(r, 'domain') == dm):6.1f}")
        print(f"  {t:18s} " + " ".join(line) + f" {med_tokens(rows):7d} {long_share(rows):5.1f} {cutp_rows(rows):5.1f}"
              f"  (n {len(rows)})")


def practice_table(d, tags, title):
    print(title)
    for t in tags:
        rows = load(d, t)
        if rows:
            print(f"  {t:18s} all {acc(rows):5.1f}  tokens {med_tokens(rows):6d}  >2k {long_share(rows):5.1f}  cut "
                  f"{cutp_rows(rows):4.1f}  (n {len(rows)})")


def gate_p(d, verbose=True):
    """-> the argument opening, or None."""
    base, bp, e, ep = load(d, "base__fffit"), load(d, "base__ffp"), load(d, f"base__fffit.{OPENING}"), load(d, f"base__ffp.{OPENING}")
    if verbose:
        ff_table(d, ["base__fffit", f"base__fffit.{OPENING}"], "fffit (our generated fitting arguments)")
        practice_table(d, ["base__ffp", f"base__ffp.{OPENING}"], "ffp (the shipped practice formal-fallacies puzzles)")
    if not (base and e and bp and ep):
        if verbose:
            print("GATE P: runs missing")
        return None
    a, ase, n = paired(base, e)
    x, xse, nx = paired(base, e, out_cells)
    i, ise, ni = paired(base, e, in_cells)
    p, pse, npp = paired(bp, ep)
    passed = ((a >= 8 and a >= 3 * ase) or (x >= 12 and x >= 3 * xse)) and i >= -3 and not (p < -10) and npp > 0
    if verbose:
        print(f"  {OPENING} - start: fffit {a:+.1f} +- {ase:.1f} ({n}); out cells {x:+.1f} +- {xse:.1f} ({nx}); in cells "
              f"{i:+.1f} +- {ise:.1f} ({ni}); ffp {p:+.1f} +- {pse:.1f} ({npp}) -> {'PASS' if passed else 'fail'}")
        print(f"GATE P: {'GO with ' + OPENING if passed else 'STOP'}")
    return OPENING if passed else None


def gate_pl(d, verbose=True):
    """-> the ordering opening, or None."""
    base, bp, e, ep = load(d, "base__ldfit"), load(d, "base__ldp"), load(d, f"base__ldfit.{LD_OPENING}"), load(d, f"base__ldp.{LD_OPENING}")
    if verbose:
        ld_table(d, ["base__ldfit", f"base__ldfit.{LD_OPENING}"], "ldfit (our generated fitting orderings)")
        practice_table(d, ["base__ldp", f"base__ldp.{LD_OPENING}"], "ldp (the shipped practice five- / seven-object puzzles)")
    if not (base and e and bp and ep):
        if verbose:
            print("GATE PL: runs missing")
        return None
    a, ase, n = paired(base, e)
    x, xse, nx = paired(base, e, out_cells)
    i, ise, ni = paired(base, e, in_cells)
    p, pse, npp = paired(bp, ep)
    passed = ((a >= 4 and a >= 3 * ase) or (x >= 8 and x >= 3 * xse)) and i >= -3 and not (p < -5) and npp > 0
    if verbose:
        print(f"  {LD_OPENING} - start: ldfit {a:+.1f} +- {ase:.1f} ({n}); out cells {x:+.1f} +- {xse:.1f} ({nx}); in cells "
              f"{i:+.1f} +- {ise:.1f} ({ni}); ldp {p:+.1f} +- {pse:.1f} ({npp}) -> {'PASS' if passed else 'fail'}")
        print(f"GATE PL: {'GO with ' + LD_OPENING if passed else 'STOP (arm C is not fitted)'}")
    return LD_OPENING if passed else None


def today_cells(r):
    return cell(r, "anchor") == "today"


def other_cells(r):
    return cell(r, "anchor") == "other"


def du_table(d, tags, title):
    print(title)
    cells = [(s, a) for s in ("in", "out") for a in ("today", "other")]
    print(f"  {'run':18s} {'all':>6s} " + " ".join(f"{s}/{a}".rjust(10) for s, a in cells) +
          f" {'tokens':>7s} {'>2k%':>5s} {'cut%':>5s}")
    for t in tags:
        rows = load(d, t)
        if not rows:
            continue
        line = [f"{acc(rows):6.1f}"]
        for s, a in cells:
            line.append(f"{acc(rows, lambda r, s=s, a=a: cell(r, 'shapes') == s and cell(r, 'anchor') == a):10.1f}")
        print(f"  {t:18s} " + " ".join(line) + f" {med_tokens(rows):7d} {long_share(rows):5.1f} {cutp_rows(rows):5.1f}"
              f"  (n {len(rows)})")


def gate_pd(d, verbose=True):
    """-> the date opening, or None."""
    base, bp, e, ep = load(d, "base__dufit"), load(d, "base__dup"), load(d, f"base__dufit.{DU_OPENING}"), load(d, f"base__dup.{DU_OPENING}")
    if verbose:
        du_table(d, ["base__dufit", f"base__dufit.{DU_OPENING}"], "dufit (our generated fitting dates)")
        practice_table(d, ["base__dup", f"base__dup.{DU_OPENING}"], "dup (the shipped practice date puzzles)")
    if not (base and e and bp and ep):
        if verbose:
            print("GATE PD: runs missing")
        return None
    a, ase, n = paired(base, e)
    x, xse, nx = paired(base, e, other_cells)
    i, ise, ni = paired(base, e, today_cells)
    p, pse, npp = paired(bp, ep)
    q, qse, nq = paired(base + bp, e + ep)          # dufit and dup together
    passed = q >= 0 and i >= -3 and not (p < -5) and npp > 0
    if verbose:
        print(f"  {DU_OPENING} - start: dufit + dup {q:+.1f} +- {qse:.1f} ({nq}); dufit {a:+.1f} +- {ase:.1f} ({n}); "
              f"stated-not-today cells {x:+.1f} +- {xse:.1f} ({nx}); stated-today cells {i:+.1f} +- {ise:.1f} ({ni}); "
              f"dup {p:+.1f} +- {pse:.1f} ({npp}) -> {'PASS' if passed else 'fail'}")
        print(f"GATE PD: {'GO with ' + DU_OPENING if passed else 'STOP (arm E is not fitted)'}")
    return DU_OPENING if passed else None


def gate_r(d, arm):
    """-> (passed, ffdev gain, SE, 'in', lddev gain, SE, 'in', dudev gain, SE, stated-today) or None when a run is missing."""
    bf, ef = load(d, "base__ffdev"), load(d, f"{arm}__ffdev")
    if not (bf and ef):
        return None
    a, ase, _ = paired(bf, ef)
    ai, _, _ = paired(bf, ef, in_cells)
    passed = a >= 8 and a >= 3 * ase and ai >= -3
    b = bse = bi = c = cse = ci = float("nan")
    if arm in ("C", "E"):
        bl, el = load(d, "base__lddev"), load(d, f"{arm}__lddev")
        if not (bl and el):
            return None
        b, bse, _ = paired(bl, el)
        bi, _, _ = paired(bl, el, in_cells)
        passed = passed and b >= 3 and b >= 2 * bse and bi >= -3
    if arm == "E":
        bd, ed = load(d, "base__dudev"), load(d, f"{arm}__dudev")
        if not (bd and ed):
            return None
        c, cse, _ = paired(bd, ed)
        ci, _, _ = paired(bd, ed, today_cells)
        passed = passed and c >= -2 and ci >= -3
    return passed, a, ase, ai, b, bse, bi, c, cse, ci


def cutp(rows, f):
    rs = [r for r in rows if fam(r) == f]
    return 100 * sum(bool(r["cut"]) for r in rs) / len(rs) if rs else 0.0


def judge(d, arm, verbose=True):
    """-> (deliverable, ffdev gain): gate R passed, guards read, no break (the delivery rule in the docstring)."""
    g = gate_r(d, arm)
    if g is None:
        if verbose:
            print(f"\n{arm}: gate R runs missing")
        return False, float("nan")
    passed, a, ase, ai, b, bse, bi, c, cse, ci = g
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
    pld = paired(base, ed, lambda r: fam(r) == "practice LD")[0]
    pdu = paired(base, ed, lambda r: fam(r) == "practice DU")[0]
    cuts_ok = all(cutp(ed, f) <= cutp(base, f) + 3.0 for f in ("maths", "four-option", "stem4", "ten-option"))
    rules = {"gate R": passed, "guards read": have,
             "puzzles not behind by > 3.0 and 3 SE, no kind behind by > 30":
                 have and not (pz < -3.0 and pz < -3 * pzse) and not (worst < -30),
             "maths, IF1, IF2, four-option, stem4, ten-option not behind by > 5.0 and 3 SE": have and not broke,
             "IF together not behind by > 4.0": have and not (ifm < -4.0),
             "cuts up <= 3 points": have and cuts_ok,
             "practice FF, LD and DU not behind by > 30": have and not (pff < -30) and not (pld < -30) and not (pdu < -30)}
    if verbose:
        ld = (f"; lddev {b:+.1f} +- {bse:.1f} (in {bi:+.1f})" if arm in ("C", "E") else "") + \
             (f"; dudev {c:+.1f} +- {cse:.1f} (stated today {ci:+.1f})" if arm == "E" else "")
        print(f"\n{arm} - start (paired by problem): ffdev {a:+.1f} +- {ase:.1f} (in {ai:+.1f}){ld}")
        print("\n".join(lines) if have else "    (guards not read)")
        if have:
            print(f"    worst puzzle kind {worst:+.1f}; puzzles {pz:+.2f} +- {pzse:.2f}; IF together {ifm:+.2f} +- {ifse:.2f}; "
                  f"practice FF {pff:+.1f}; practice LD {pld:+.1f}; practice DU {pdu:+.1f}")
        for k, v in rules.items():
            print(f"    {'PASS' if v else ('BREAK' if have and k != 'gate R' else 'fail')}  {k}")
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
    gate_pl(d)
    gate_pd(d)
    arms = [a for a in ARMS if load(d, f"{a}__ffdev")]
    ff_table(d, ["base__ffdev"] + [f"{a}__ffdev" for a in arms], "\nffdev (our generated arguments, never fitted)")
    ld_table(d, ["base__lddev"] + [f"{a}__lddev" for a in arms], "\nlddev (our generated orderings, never fitted)")
    du_table(d, ["base__dudev"] + [f"{a}__dudev" for a in arms], "\ndudev (our generated dates, never fitted)")
    for arm in arms:
        judge(d, arm)
    best = choose(d, arms)
    print(f"\nDELIVERY RULE (order {', '.join(ARMS)}): {'GO with ' + best if best else 'NO-GO'} (openings {o}, {LD_OPENING}, {DU_OPENING})")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gateP":
        print(gate_p(sys.argv[2], verbose=False) or "STOP")
    elif cmd == "gatePL":
        print(gate_pl(sys.argv[2], verbose=False) or "STOP")
    elif cmd == "gatePD":
        print(gate_pd(sys.argv[2], verbose=False) or "STOP")
    elif cmd == "gateR":   # the arms past gate R, in the given order
        res = [(gate_r(sys.argv[2], a), a) for a in sys.argv[3:]]
        print(" ".join(a for g, a in res if g and g[0]) or "NONE")
    elif cmd == "choose":
        print(choose(sys.argv[2], sys.argv[3:]) or "NONE")
    else:
        main(cmd)
