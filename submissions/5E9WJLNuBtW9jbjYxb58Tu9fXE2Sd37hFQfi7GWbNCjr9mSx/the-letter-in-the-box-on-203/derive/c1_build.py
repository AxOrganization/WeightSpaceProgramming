"""c1_build.py (ours): part 2, the unit that boxes the option's letter, built in closed form with the toolkit's
wsp.gate (build, ops, save) from c1_probe.py's reads.

  python c1_build.py select  [--tag start]            CPU: layer, unit, read direction, write vector, candidate specs
  python c1_build.py check   [--tag start]            one GPU: the held-out continuation test, the dose, spec C1
  python c1_build.py rebuild --on OO_d10 --tag OO_d10 CPU: the chosen unit rebuilt on an edit of part 1 (its re-read),
                                                     spec C1_on_OO_d10 stacked on that edit

select
  1. Cross-fit by problem (two halves, c2b_common.fold): for every read layer, wsp.gate.build on one half's positives
     (box openings of lettered puzzles, letter mode and content mode) against its negatives (every box of an
     unlettered answer, and the other positions of every answer); scored on the other half. Every position is held
     out once. Held-out recall = the share of the CONTENT-mode boxes at which the unit fires, reported with its
     two-sided 90 % Clopper-Pearson interval; held-out firing = negatives at which it fires. The layer: zero held-out
     firing, then the best recall (ties: the later layer). When one unit misses the recall check and `max_units` is
     2, the next layer's unit is added if together they pass at zero firing. At least `min_held_out_positives`
     content-mode boxes must have been read, and `min_negative_positions` negatives.
  2. Rebuilt on both halves; write vector = the start's own contrast at the unit's layer output: mean residual at
     letter-mode box openings minus mean residual at content-mode ones, times each dose of gates.json. The same unit
     is also built on each half alone (read direction, threshold and write vector from that half only): those are the
     units the continuation test applies to the other half.
  3. The unit: the least active of the layer's units that the start's chain never rewrote by row or column
     (wsp.fit.chain_units) and, when there is one, never scales. Relative change of each of its three tensors <=
     max_relative_change_per_tensor (a dose over it is dropped). A control with the same gate and a random write of
     the same norm (seed 0).
  Specs C1_d10, C1_d15, C1_d25, C1_ctl on the start (cases/<case>/edits/); OUT/c1_select.json (+ .npz).
check
  The start with each candidate unit emulated exactly by a hook on its MLP (its old contribution taken out, the new one
  added, values rounded to the model's dtype), greedy, up to 6 tokens after the box opening, on: every content-mode
  box, 200 letter-mode boxes, 100 boxes of maths / word problems, 50 of ten-option questions. Held out: each position
  is run with the unit built on the other half. The start's opening is read through the same hook with the unit's own
  weights put back (old in, old out): the hook's rounding alone moves near-tied tokens, so a plain read of the start
  would count it as the unit's doing (the quick test: that null hook changed 3 of 88 unlettered openings, every one
  after the closing brace). Passing dose = the smallest with: of the content-mode boxes (those the start's own greedy
  opening also gives as content), the share now opening with the letter of the option whose text was boxed >=
  correct_letter_min (with its 90 % interval); letter-mode boxes keeping their letter >= letter_mode_kept_min; every
  unlettered and ten-option box keeping its content (the text up to the box's closing brace, what is graded; all 6
  tokens when the box is not closed in them); the control converting at most control_to_letter_max_share_of_unit of
  what the unit converts. Whole-opening changes and the null hook's own changes are reported, not gated.
  Pass -> spec C1 (the passing dose, the unit built on both halves) and OUT/c1_checks.json {"pass": true, ...}; else
  pass false.
"""
import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c2b_common as K  # noqa: E402

POS = ("pos_letter", "pos_content")
NEG = ("neg_box", "neg_other")


def load_probe(out, tag):
    d = Path(out) / f"probe_{tag}"
    arr = dict(np.load(d / "probe.npz"))
    meta = json.load(open(d / "meta.json"))["meta"]
    units = json.load(open(d / "units.json")) if (d / "units.json").exists() else {}
    return d, arr, meta, units


def classes(meta):
    cls = np.array([m["cls"] for m in meta])
    fold = np.array([m["fold"] for m in meta])
    return cls, fold


def crossfit(X, cls, fold, margin, shrink=0.1):
    """-> per held-out half and pooled: content recall, letter recall, negatives fired / read."""
    from wsp import gate  # noqa: PLC0415
    X = X.astype(np.float64)
    res = {"content_hits": 0, "content": 0, "letter_hits": 0, "letter": 0, "neg_fired": 0, "neg": 0}
    fires = np.zeros(len(X), bool)
    for f in (0, 1):
        tr, te = fold != f, fold == f
        P, N = X[tr & np.isin(cls, POS)], X[tr & np.isin(cls, NEG)]
        if len(P) < 2 or len(N) < 2:
            return None, fires
        u = gate.build(P, N, np.zeros(X.shape[1]), margin=margin, shrink=shrink)
        pre = X[te] @ u["gate"]
        fires[te] = pre > 0
    for c, key in (("pos_content", "content"), ("pos_letter", "letter")):
        res[key] = int((cls == c).sum())
        res[f"{key}_hits"] = int((fires & (cls == c)).sum())
    neg = np.isin(cls, NEG)
    res["neg"], res["neg_fired"] = int(neg.sum()), int((fires & neg).sum())
    res["content_recall"] = res["content_hits"] / max(res["content"], 1)
    res["letter_recall"] = res["letter_hits"] / max(res["letter"], 1)
    return res, fires


def write_vector(meta, R, keep=None):
    """letter-mode minus content-mode mean of R (rows = the positive positions in meta order); keep: a boolean mask
    over those rows (one half of the cross-fit), or None for all."""
    rb = np.array([m["cls"] for m in meta if m["cls"] in POS])
    if len(R) != len(rb):
        return None
    if keep is not None:
        R, rb = R[keep], rb[keep]
    if (rb == "pos_content").sum() == 0 or (rb == "pos_letter").sum() == 0:
        return None
    return R[rb == "pos_letter"].astype(np.float64).mean(0) - R[rb == "pos_content"].astype(np.float64).mean(0)


def random_write(w, seed=0):
    v = np.random.default_rng(seed).standard_normal(len(w))
    return v / np.linalg.norm(v) * np.linalg.norm(w)


def choose_unit(info):
    """the first candidate (least active free unit, unscaled when possible) -> (index in the candidate arrays, unit)"""
    return 0, int(info["candidates"][0])


def rel_change(old, new, norm):
    return float(np.linalg.norm(np.asarray(new, np.float64) - np.asarray(old, np.float64)) / max(norm, 1e-12))


def prefix_of(profile, override=None):
    if override:
        return override
    from wsp import profiles  # noqa: PLC0415
    from wsp.edits import decoder_prefix, tensor_index  # noqa: PLC0415
    return decoder_prefix(tensor_index(profiles.base_dir(profile)))


def write_spec(case_dir, name, units, parent, profile, prefix):
    """units: [{"layer", "unit", "gate", "up", "down"}] -> cases/<case>/edits/<name>.json (+ <name>_u<j>.npz); parent
    is written relative to the edits dir (the start's published edit, or a local spec of the case)."""
    from wsp import gate  # noqa: PLC0415
    d = Path(case_dir) / "edits"
    d.mkdir(parents=True, exist_ok=True)
    ops = []
    for j, u in enumerate(units):
        f = f"{name}_u{j}.npz"
        gate.save(d / f, {"gate": np.asarray(u["gate"]), "up": np.asarray(u["up"]), "down": np.asarray(u["down"])})
        ops += gate.ops(prefix, u["layer"], u["unit"], f)
    spec = {"name": name, "base": profile, "ops": ops, "parent": parent}
    (d / f"{name}.json").write_text(json.dumps(spec, indent=1))
    return d / f"{name}.json"


def start_parent(case_dir):
    c = json.load(open(Path(case_dir) / "case.json"))
    return os.path.relpath(Path(case_dir) / c["parent"], Path(case_dir) / "edits")


def cmd_select(a, cfg):
    d, arr, meta, uinfo = load_probe(a.out, a.tag)
    cls, fold = classes(meta)
    g = cfg["checks"]
    rep = {"positions": {c: int((cls == c).sum()) for c in sorted(set(cls))}, "layers": {}}
    fires = {}
    for l in cfg["layers"]:
        r, fl = crossfit(arr[f"x{l}"], cls, fold, cfg["margin"])
        if r:
            r["content_recall_ci90"] = K.cp_interval(r["content_hits"], r["content"])
        rep["layers"][str(l)] = r
        fires[l] = fl
    nneg = int(np.isin(cls, NEG).sum())
    ncont = int((cls == "pos_content").sum())
    rep.update({"content_positives": ncont, "negative_positions": nneg})
    ok = [l for l in cfg["layers"] if rep["layers"][str(l)] and
          rep["layers"][str(l)]["neg_fired"] <= g["held_out_negative_firing_max"]]
    if not ok:
        rep.update({"pass": False, "select_pass": False,
                    "why": "every layer fires on held-out negatives (or too few positions)"})
        K.write_json(Path(a.out) / "c1_select.json", rep)
        print(json.dumps(rep, indent=1))
        return
    best = max(ok, key=lambda l: (rep["layers"][str(l)]["content_recall"], l))
    chosen = [best]
    rec = rep["layers"][str(best)]["content_recall"]
    c, nmask = cls == "pos_content", np.isin(cls, NEG)
    hits = int((fires[best] & c).sum())
    if rec < g["held_out_recall_min"] and cfg["max_units"] >= 2 and len(ok) > 1:
        second = max((l for l in ok if l != best), key=lambda l: (rep["layers"][str(l)]["content_recall"], l))
        both = fires[best] | fires[second]
        r2 = float((both & c).sum() / max(c.sum(), 1))
        if r2 >= g["held_out_recall_min"] and int((both & nmask).sum()) == 0:
            chosen, rec, hits = [best, second], r2, int((both & c).sum())
    rep.update({"chosen_layers": chosen, "held_out_content_recall": rec, "held_out_content_hits": hits,
                "held_out_content_recall_ci90": K.cp_interval(hits, ncont)})
    from wsp import gate  # noqa: PLC0415
    units, why = [], []
    pos_fold = fold[np.isin(cls, POS)]
    for l in chosen:
        X = arr[f"x{l}"].astype(np.float64)
        w = write_vector(meta, arr[f"r{l}"])
        if w is None:
            why.append(f"layer {l}: no write vector (no content-mode or letter-mode box read)")
            continue
        info = uinfo[str(l)]
        ci, unit = choose_unit(info)
        old = np.load(d / f"units{l}.npz")
        built, halves = {}, {}
        for dose in cfg["doses"] + ["ctl"]:
            wr = random_write(w) if dose == "ctl" else w * dose
            u = gate.build(X[np.isin(cls, POS)], X[nmask], wr, margin=cfg["margin"])
            rc = {"gate": rel_change(old["gate"][ci], u["gate"], info["norm_gate"]),
                  "up": rel_change(old["up"][ci], u["up"], info["norm_up"]),
                  "down": rel_change(old["down"][:, ci], u["down"], info["norm_down"])}
            built[str(dose)] = {"unit": u, "rc": rc, "ok": max(rc.values()) <= cfg["max_relative_change_per_tensor"]}
            for f in (0, 1):  # the unit the continuation test applies to half f: built on the other half only
                tr = fold != f
                wf = write_vector(meta, arr[f"r{l}"], pos_fold != f)
                if wf is None:
                    why.append(f"layer {l}: no write vector on the half without fold {f}")
                    break
                wrf = random_write(wf) if dose == "ctl" else wf * dose
                halves[(str(dose), f)] = gate.build(X[tr & np.isin(cls, POS)], X[tr & nmask], wrf, margin=cfg["margin"])
        units.append({"layer": l, "unit": unit, "write_norm": float(np.linalg.norm(w)), "built": built,
                      "halves": halves, "theta": built["1.0"]["unit"]["theta"] if "1.0" in built else None})
    if why or not units:
        rep.update({"pass": False, "select_pass": False, "why": "; ".join(why) or "no unit"})
        K.write_json(Path(a.out) / "c1_select.json", rep)
        print(json.dumps(rep, indent=1))
        return
    cdir = Path(os.environ["WSP_CASES"]) / a.case
    prof = json.load(open(cdir / "case.json"))["profile"]
    prefix = prefix_of(prof, a.prefix)
    names = {}
    for dose in cfg["doses"] + ["ctl"]:
        key = str(dose)
        if not all(u["built"][key]["ok"] for u in units):
            continue
        name = "C1_ctl" if dose == "ctl" else "C1_d" + f"{dose:.1f}".replace(".", "")
        write_spec(cdir, name, [{"layer": u["layer"], "unit": u["unit"], **{k: u["built"][key]["unit"][k] for k in
                                                                            ("gate", "up", "down")}} for u in units],
                   start_parent(cdir), prof, prefix)
        names[key] = name
    rep["units"] = [{"layer": u["layer"], "unit": u["unit"], "write_norm": u["write_norm"],
                     "rc": {k: v["rc"] for k, v in u["built"].items()},
                     "fit_recall": {k: v["unit"]["recall"] for k, v in u["built"].items()},
                     "fit_neg_fire": {k: v["unit"]["neg_fire"] for k, v in u["built"].items()}} for u in units]
    rep["specs"] = names
    fails = []
    if ncont < cfg["min_held_out_positives"]:
        fails.append(f"{ncont} content-mode boxes read < {cfg['min_held_out_positives']}")
    if rec < g["held_out_recall_min"]:
        fails.append(f"held-out recall {rec:.2f} < {g['held_out_recall_min']}")
    if nneg < cfg["min_negative_positions"]:
        fails.append(f"{nneg} negative positions < {cfg['min_negative_positions']}")
    if not any(k != "ctl" for k in names):
        fails.append("every dose over the relative-change limit")
    if "ctl" not in names:
        fails.append("no control")
    rep["select_pass"], rep["why"] = not fails, fails
    arrs = {f"{k}_{u['layer']}_{f}": u["built"][k]["unit"][f] for u in units for k in u["built"]
            for f in ("gate", "up", "down", "d", "m")}
    arrs.update({f"hf{f}_{k}_{u['layer']}_{x}": u["halves"][(k, f)][x] for u in units for (k, f) in u["halves"]
                 for x in ("gate", "up", "down")})
    np.savez(Path(a.out) / "c1_select.npz", **arrs)
    K.write_json(Path(a.out) / "c1_select.json", rep)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("layers",)}, indent=1))


# ---- check (GPU) -------------------------------------------------------------------------------------------------

LET = re.compile(r"\s*(?:\\text\{)?\s*\(?([A-R])(?:\)|\.|\s|$)")


def parse_letter(cont):
    box = cont.split("}")[0]
    m = LET.match(box)
    return m.group(1) if m else None


def box_text(cont):
    """The box's content in an opening (the text after the box's "{" up to its matching closing brace; nested braces
    such as \\frac{1}{2} kept); the whole opening when the box is not closed in it."""
    depth = 1
    for j, ch in enumerate(cont):
        depth += (ch == "{") - (ch == "}")
        if depth == 0:
            return cont[:j]
    return cont


def decide(res, g):
    """res: {dose: {"converted", "base_content", "right", "letter_kept", "letter", "unlettered_same", "unlettered",
    "choice_same", "choice"}} -> (dose or None, reasons). "right": content-mode boxes now opening with the letter of
    the option whose text the start boxed (the held-out unit)."""
    why, passing = {}, []
    ctl = res.get("ctl")
    for dose in sorted((k for k in res if k != "ctl"), key=float):
        r = res[dose]
        correct = r["right"] / max(r["base_content"], 1)
        kept = r["letter_kept"] / max(r["letter"], 1)
        fails = []
        if r["base_content"] == 0:
            fails.append("no content-mode opening to convert")
        if correct < g["correct_letter_min"]:
            fails.append(f"correct letter {correct:.2f} < {g['correct_letter_min']}")
        if kept < g["letter_mode_kept_min"]:
            fails.append(f"letter kept {kept:.3f} < {g['letter_mode_kept_min']}")
        if r["unlettered_same"] < r["unlettered"] or r["choice_same"] < r["choice"]:
            fails.append("an unlettered or ten-option box's content changed")
        if ctl is not None and ctl["converted"] > g["control_to_letter_max_share_of_unit"] * r["converted"]:
            fails.append("the random-write control converts as much")
        if ctl is None:
            fails.append("no control")
        why[dose] = fails or "pass"
        if not fails:
            passing.append(dose)
    return (passing[0] if passing else None), why


def held_out_units(sel_npz, units, key):
    """{fold: [unit dicts]}: for the positions of half f, the units built on the other half (c1_select.npz hf<f>_*)."""
    z = np.load(sel_npz)
    return {f: [{"layer": u["layer"], "unit": u["unit"], **{x: z[f"hf{f}_{key}_{u['layer']}_{x}"] for x in
                                                            ("gate", "up", "down")}} for u in units] for f in (0, 1)}


def cmd_check(a, cfg):
    import torch  # noqa: PLC0415
    from wsp import case as C  # noqa: PLC0415
    from wsp import data, profiles  # noqa: PLC0415
    from wsp.probe import decoder, load_model  # noqa: PLC0415
    sel = json.load(open(Path(a.out) / "c1_select.json"))
    if not sel.get("select_pass"):
        K.write_json(Path(a.out) / "c1_checks.json", {"pass": False, "why": "select did not pass", "select": sel})
        print("c1 check: select did not pass")
        return
    _, _, meta, _ = load_probe(a.out, a.tag)
    cdir = Path(os.environ["WSP_CASES"]) / a.case
    runs = Path(os.environ["WSP_WORK"]) / "runs" / a.case
    rows = {(r["id"], r["k"]): r for f in ("base__pool.jsonl", "base__top.jsonl", "base__neg.jsonl")
            if (runs / f).exists() for r in K.read_jsonl(runs / f)}
    items = data.by_id()
    rng = np.random.default_rng(1)
    boxes = [m for m in meta if m["cls"] in ("pos_content", "pos_letter", "neg_box", "neutral")]
    pick = [m for m in boxes if m["cls"] == "pos_content"]
    for c, n in (("pos_letter", 200), ("neg_box", 100), ("neutral", 50)):
        pool = [m for m in boxes if m["cls"] == c and (c != "neg_box" or m["src"] in ("math", "gsm8k"))]
        pick += [pool[i] for i in rng.choice(len(pool), min(n, len(pool)), replace=False)] if pool else []
    prof = profiles.get(C.conf(a.case)["profile"])
    model, tok = load_model(C.model_path(a.case, "base"), "cuda")
    _, stack = decoder(model)
    from c1_probe import mlp_of  # noqa: PLC0415
    units0 = [{"layer": u["layer"], "unit": u["unit"]} for u in sel["units"]]
    variants = {key: held_out_units(Path(a.out) / "c1_select.npz", units0, key) for key in sel["specs"]}
    state = {"on": None}
    hooks = []
    layers = sorted({u["layer"] for u in units0})
    for l in layers:
        m = mlp_of(stack[l])
        dt = m.down_proj.weight.dtype

        def hook(mod, inp, out, l=l, m=m, dt=dt):
            if state["on"] is None:
                return None
            key, f = state["on"]
            x = inp[0]
            for u in variants[key if key != "null" else next(iter(variants))][f]:
                if u["layer"] != l:
                    continue
                i = u["unit"]
                g_old, u_old, d_old = m.gate_proj.weight[i], m.up_proj.weight[i], m.down_proj.weight[:, i]
                g_new, u_new, d_new = (torch.tensor(np.asarray(u[k]).reshape(-1), device=x.device).to(dt)
                                       for k in ("gate", "up", "down"))
                old = torch.nn.functional.silu(x @ g_old) * (x @ u_old)
                if key == "null":  # the start through the same arithmetic: its own unit put back
                    g_new, u_new, d_new = g_old, u_old, d_old
                new = torch.nn.functional.silu(x @ g_new) * (x @ u_new)
                out = out + new[..., None] * d_new - old[..., None] * d_old
            return out
        hooks.append(m.register_forward_hook(hook))

    def cont(ids):
        with torch.no_grad():
            o = model.generate(torch.tensor([ids], device="cuda"), max_new_tokens=6, do_sample=False)
        return tok.decode(o[0, len(ids):], skip_special_tokens=True)

    res = {k: {"converted": 0, "base_content": 0, "right": 0, "letter_kept": 0, "letter": 0, "unlettered_same": 0,
               "unlettered": 0, "choice_same": 0, "choice": 0, "unlettered_opening_same": 0,
               "choice_opening_same": 0} for k in variants}
    null = {"positions": 0, "opening_changed": 0, "box_changed": 0}   # the hook's own rounding (reported only)
    for n, m in enumerate(pick):
        r, it = rows[(m["id"], m["k"])], items[m["id"]]
        prompt = tok.apply_chat_template([{"role": "user", "content": data.user_message(it)}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=prof["thinking"])
        bc = K.box_open_char(r["text"])
        ids = tok(prompt, add_special_tokens=False).input_ids + tok(r["text"][:bc + 1], add_special_tokens=False).input_ids
        state["on"] = None
        plain = cont(ids)
        state["on"] = ("null", m["fold"])
        base = cont(ids)
        null["positions"] += 1
        null["opening_changed"] += plain != base
        null["box_changed"] += box_text(plain) != box_text(base)
        for key in variants:
            state["on"] = (key, m["fold"])
            new = cont(ids)
            tally(res[key], m, base, new)
        if n % 50 == 0:
            print(f"[c1_check] {n}/{len(pick)}", flush=True)
    for h in hooks:
        h.remove()
    finish_check(a, cfg, sel, res, cdir, null)


def tally(t, m, base, new):
    """One held-out position: the start's greedy opening through the null hook (base) and the one with the unit
    (new). Unlettered and ten-option boxes count as kept when the box's content is (box_text); whole openings are
    counted too, for the report."""
    if m["cls"] == "pos_content":
        if parse_letter(base) is None:
            t["base_content"] += 1
            if parse_letter(new):
                t["converted"] += 1
                t["right"] += parse_letter(new) in m.get("letters", [])
    elif m["cls"] == "pos_letter":
        t["letter"] += 1
        t["letter_kept"] += parse_letter(new) == parse_letter(base) and parse_letter(base) is not None
    elif m["cls"] == "neg_box":
        t["unlettered"] += 1
        t["unlettered_same"] += box_text(new) == box_text(base)
        t["unlettered_opening_same"] += new == base
    else:
        t["choice"] += 1
        t["choice_same"] += box_text(new) == box_text(base)
        t["choice_opening_same"] += new == base


def finish_check(a, cfg, sel, res, cdir, null=None):
    dose, why = decide(res, cfg["checks"])
    for r in res.values():
        r["correct_letter_share"] = r["right"] / max(r["base_content"], 1)
        r["correct_letter_ci90"] = K.cp_interval(r["right"], r["base_content"])
    out = {"pass": dose is not None, "dose": dose, "why": why, "results": res, "layers": sel["chosen_layers"],
           "held_out_content_recall": sel["held_out_content_recall"],
           "held_out_content_recall_ci90": sel.get("held_out_content_recall_ci90"),
           "content_positives": sel["content_positives"], "negative_positions": sel["negative_positions"],
           "null_hook": null, "units": sel["units"]}
    if dose is not None:
        src = sel["specs"][dose]
        spec = json.load(open(cdir / "edits" / f"{src}.json"))
        for j in range(len(spec["ops"]) // 3):
            shutil.copy(cdir / "edits" / f"{src}_u{j}.npz", cdir / "edits" / f"C1_u{j}.npz")
        for op in spec["ops"]:
            op["values"] = op["values"].replace(f"{src}_u", "C1_u")
        spec["name"] = "C1"
        (cdir / "edits" / "C1.json").write_text(json.dumps(spec, indent=1))
        out["spec"] = "C1"
    K.write_json(Path(a.out) / "c1_checks.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "units"}, indent=1))


# ---- rebuild on an edit of part 1 (CPU) ----------------------------------------------------------------------------

def cmd_rebuild(a, cfg):
    """The passing unit (same layer, same unit, same dose) rebuilt from the re-read on edit --on: new read direction,
    threshold and write vector from that model's own states (part 1 moves them). Checked as in select: cross-fitted
    held-out recall on the content-mode boxes >= held_out_recall_min with zero held-out firing on the negatives; then
    built on both halves -> C1_on_<edit>."""
    from wsp import gate  # noqa: PLC0415
    chk = json.load(open(Path(a.out) / "c1_checks.json"))
    res = {"on": a.on, "pass": False}
    if not chk.get("pass"):
        res["why"] = "C1 did not pass its checks"
    else:
        _, arr, meta, _ = load_probe(a.out, a.tag)
        cls, fold = classes(meta)
        cdir = Path(os.environ["WSP_CASES"]) / a.case
        prof = json.load(open(cdir / "case.json"))["profile"]
        units, fired = [], None
        dose = float(chk["dose"])
        c, nmask = cls == "pos_content", np.isin(cls, NEG)
        for u0 in chk["units"]:
            l = u0["layer"]
            X = arr[f"x{l}"].astype(np.float64)
            w = write_vector(meta, arr[f"r{l}"])
            r, fl = crossfit(X, cls, fold, cfg["margin"])
            if w is None or r is None:
                res["why"] = f"layer {l}: no write vector or too few positions on {a.on}"
                break
            fired = fl if fired is None else fired | fl
            u = gate.build(X[np.isin(cls, POS)], X[nmask], w * dose, margin=cfg["margin"])
            units.append({"layer": l, "unit": u0["unit"], "gate": u["gate"], "up": u["up"], "down": u["down"]})
        else:
            hits, ncont = int((fired & c).sum()), int(c.sum())
            rec = hits / max(ncont, 1)
            res.update({"held_out_content_recall": rec, "held_out_content_recall_ci90": K.cp_interval(hits, ncont),
                        "held_out_negatives_fired": int((fired & nmask).sum()), "content_positives": ncont})
            if (rec >= cfg["checks"]["held_out_recall_min"] and res["held_out_negatives_fired"] == 0
                    and ncont >= cfg["min_held_out_positives"]):
                p = write_spec(cdir, f"C1_on_{a.on}", units, f"{a.on}.json", prof, prefix_of(prof, a.prefix))
                res.update({"pass": True, "spec": p.stem})
            else:
                res["why"] = (f"held-out recall {rec:.2f}, {res['held_out_negatives_fired']} negatives fired, "
                              f"{ncont} content-mode boxes on {a.on}")
    K.write_json(Path(a.out) / f"c1_rebuild_{a.on}.json", res)
    print(json.dumps(res))


def main():
    cfg = K.load_gates()["c1"]
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("select", "check", "rebuild"))
    ap.add_argument("--case", default=K.CASE)
    ap.add_argument("--tag", default="start")
    ap.add_argument("--on", help="rebuild: the part-1 edit the unit is stacked on")
    ap.add_argument("--prefix", help="decoder tensor prefix (default: read from the base's index)")
    ap.add_argument("--out", default=str(K.OUT))
    a = ap.parse_args()
    {"select": cmd_select, "check": cmd_check, "rebuild": cmd_rebuild}[a.cmd](a, cfg)


if __name__ == "__main__":
    main()
