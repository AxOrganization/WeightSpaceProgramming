"""c1_probe.py (ours): part 2's teacher-forced reads of the start's own practice answers (one GPU; the model is loaded
with the toolkit's wsp.probe.load_model, the hooks are ours because the gated unit reads the MLP INPUT of its layer).

  python c1_probe.py [--model base] [--layers 12 16 20 23] [--tag start] [--shard 0/1]
  python c1_probe.py --merge [--tag start]

Which answers are read (deterministic, from the case's runs base__pool, base__top when the top-up ran, base__neg):
  - every content-mode answer to a lettered puzzle (pool and top-up), and up to `letter_mode_reads` letter-mode ones
    of the pool (evenly over the lettered kinds);
  - up to `unlettered_puzzle_reads` answers to puzzles that are not lettered, and every answer to the shipped practice
    problems of base__neg (maths, word problems, ten-option questions, instruction requests).
At which positions (each a token of prompt + answer, as the model wrote it):
  - "box" positions: the token holding the "{" that opens the final box (it predicts the first character inside):
    pos_letter / pos_content for lettered puzzles (by how the answer ends), neg_box for every box of an unlettered
    answer, neutral for a ten-option question's box (its letter is right as it is; neither class);
  - `other_positions_per_sample` random positions of every answer read, prompt included (a unit below the last layer
    writes into later positions too): neg_other. A box of a lettered question is never a negative.
What is kept, per layer: the MLP input at every position (float16), the layer's output (the residual) at the box
positions of lettered puzzles (for the write vector), and per MLP unit how much it does at these positions
(mean |silu(gate . x) (up . x)| x |down column|), the units the start's chain rewrote (wsp.fit.chain_units, the
toolkit's own list) or scales, and the start's rows of the least active free units (for the unit choice and the
relative-change check). Output: OUT/probe_<tag>/ (shards part<i>.npz, then probe.npz + meta.json after --merge).
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c2b_common as K  # noqa: E402


def select_reads(items, pool_rows, neg_rows, cfg, top_rows=()):
    """[(row, item, group)] in a fixed order; group: lettered / unlettered / shipped. Top-up answers (top_rows) give
    content-mode reads only."""
    by_kind = {}
    for r in top_rows:
        it = items[r["id"]]
        if K.lettered(it) and K.answer_mode(it, r) == "content":
            by_kind.setdefault(("L", K.kind_of(it), "content"), []).append(r)
    for r in pool_rows:
        it = items[r["id"]]
        if K.lettered(it):
            mode = K.answer_mode(it, r)
            if mode in ("letter", "content"):
                by_kind.setdefault(("L", K.kind_of(it), mode), []).append(r)
        elif K.box_open_char(r["text"]) is not None and not r.get("cut"):
            by_kind.setdefault(("U", K.kind_of(it), ""), []).append(r)
    rng = random.Random("c2b-reads")
    out = []
    for key in sorted(by_kind):
        rs = sorted(by_kind[key], key=lambda r: (r["id"], r["k"]))
        if key[0] == "L" and key[2] == "content":
            out += [(r, "lettered") for r in rs]
    lk = sorted(k for k in by_kind if k[0] == "L" and k[2] == "letter")
    uk = sorted(k for k in by_kind if k[0] == "U")
    for keys, cap, grp in ((lk, cfg["letter_mode_reads"], "lettered"), (uk, cfg["unlettered_puzzle_reads"], "unlettered")):
        per = cap // max(len(keys), 1)
        for key in keys:
            rs = sorted(by_kind[key], key=lambda r: (r["id"], r["k"]))
            out += [(r, grp) for r in rng.sample(rs, min(per, len(rs)))]
    out += [(r, "shipped") for r in sorted(neg_rows, key=lambda r: (r["id"], r["k"])) if not r.get("cut")]
    return [(r, items[r["id"]], g) for r, g in out]


def positions(item, row, grp, n_prompt, offs, n_other, seed):
    """[(token index, class)] for one answer read; offs: (start, end) of each answer token in the answer text."""
    def tok_at(c):
        for j, (s, e) in enumerate(offs):
            if s <= c < e:
                return n_prompt + j
        return None
    text, out = row["text"], []
    box = K.box_open_char(text)
    boxes = {tok_at(c) for c in K.all_box_chars(text)} - {None}
    choice = item.get("task") == "choice"
    if box is not None and tok_at(box) is not None:
        t = tok_at(box)
        if grp == "lettered":
            out.append((t, "pos_" + K.answer_mode(item, row)))
        elif choice:
            out.append((t, "neutral"))
        else:
            out.append((t, "neg_box"))
    if grp != "lettered" and not choice:  # every other box of an unlettered answer must stay silent too
        out += [(t, "neg_box") for t in sorted(boxes) if t not in {p for p, _ in out}]
    taken = {p for p, _ in out} | (boxes if (grp == "lettered" or choice) else set())
    rng = random.Random(seed)
    cand = [j for j in range(n_prompt + len(offs)) if j not in taken]
    out += [(j, "neg_other") for j in rng.sample(cand, min(n_other, len(cand)))]
    return out


def mlp_of(layer):
    for _, m in layer.named_modules():
        if all(hasattr(m, k) for k in ("gate_proj", "up_proj", "down_proj")):
            return m
    raise SystemExit("no gated MLP in the layer")


def chain_scaled(spec, layer_ids):
    """{layer: units} whose gate/up row or down column the chain scales (scale_rows / scale_cols): free to use, but
    the unit choice prefers units nothing in the chain touches."""
    from wsp.edits import _resolve, load_chain  # noqa: PLC0415
    from wsp.fit import MLP_RE  # noqa: PLC0415
    out = {l: set() for l in layer_ids}
    for s, d in load_chain(spec):
        for op in s["ops"]:
            m = MLP_RE.search(op["tensor"])
            if not m or int(m.group(1)) not in out or op["op"] not in ("scale_rows", "scale_cols"):
                continue
            if (op["op"] == "scale_rows") == (m.group(3) == "down_proj"):
                continue
            sel = op.get("rows" if op["op"] == "scale_rows" else "cols")
            sel = _resolve(sel, d).ravel() if sel is not None else np.arange(10 ** 6)
            out[int(m.group(1))].update((np.nonzero(sel)[0] if sel.dtype == bool else sel).tolist())
    return out


def run_reads(a, cfg):
    import torch  # noqa: PLC0415
    from wsp import case as C  # noqa: PLC0415
    from wsp import data, profiles  # noqa: PLC0415
    from wsp.probe import decoder, load_model  # noqa: PLC0415

    runs = Path(os.environ["WSP_WORK"]) / "runs" / a.case
    items = data.by_id()
    top = runs / "base__top.jsonl"
    reads = select_reads(items, K.read_jsonl(runs / "base__pool.jsonl"), K.read_jsonl(runs / "base__neg.jsonl"), cfg,
                         K.read_jsonl(top) if top.exists() else ())
    i_sh, n_sh = map(int, a.shard.split("/"))
    mine = [x for j, x in enumerate(reads) if j % n_sh == i_sh]
    prof = profiles.get(C.conf(a.case)["profile"])
    model, tok = load_model(C.model_path(a.case, a.model), "cuda")
    _, stack = decoder(model)
    mlps = {l: mlp_of(stack[l]) for l in a.layers}
    cap, hooks = {}, []
    for l in a.layers:
        hooks.append(mlps[l].register_forward_pre_hook(lambda m, i, l=l: cap.__setitem__(("x", l), i[0][0])))
        hooks.append(stack[l].register_forward_hook(
            lambda m, i, o, l=l: cap.__setitem__(("r", l), (o[0] if isinstance(o, tuple) else o)[0])))
    X = {l: [] for l in a.layers}
    R = {l: [] for l in a.layers}
    meta, skipped = [], 0
    for j, (row, it, grp) in enumerate(mine):
        prompt = tok.apply_chat_template([{"role": "user", "content": data.user_message(it)}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=prof["thinking"])
        p_ids = tok(prompt, add_special_tokens=False).input_ids
        enc = tok(row["text"], add_special_tokens=False, return_offsets_mapping=True)
        ids = p_ids + enc["input_ids"]
        if len(ids) > cfg["max_read_tokens"]:
            skipped += 1
            continue
        pos = positions(it, row, grp, len(p_ids), enc["offset_mapping"], cfg["other_positions_per_sample"],
                        f"{row['id']}:{row['k']}")
        if not pos:
            continue
        with torch.no_grad():
            model(input_ids=torch.tensor([ids], device="cuda"), logits_to_keep=1, use_cache=False)
        idx = torch.tensor([p for p, _ in pos], device="cuda")
        boxl = [p for p, c in pos if c in ("pos_letter", "pos_content")]
        for l in a.layers:
            X[l].append(cap[("x", l)].index_select(0, idx).half().cpu().numpy())
            if boxl:
                R[l].append(cap[("r", l)].index_select(0, torch.tensor(boxl, device="cuda")).float().cpu().numpy())
        for p, c in pos:
            meta.append({"id": row["id"], "k": row["k"], "kind": K.kind_of(it), "src": row.get("source"), "cls": c,
                         "pos": p, "fold": K.fold(row["id"]), "n_tok": len(ids),
                         **({"letters": K.content_letters(it, row["pred"]), "gold": it["answer"][1],
                             "box_char": K.box_open_char(row["text"])} if c in ("pos_letter", "pos_content") else {})})
        if j % 100 == 0:
            print(f"[c1_probe] {j}/{len(mine)} reads, {len(meta)} positions", flush=True)
    for h in hooks:
        h.remove()
    d = Path(a.out) / f"probe_{a.tag}"
    d.mkdir(parents=True, exist_ok=True)
    arr = {f"x{l}": np.concatenate(X[l]) if X[l] else np.zeros((0, 1), np.float16) for l in a.layers}
    arr.update({f"r{l}": np.concatenate(R[l]) if R[l] else np.zeros((0, 1), np.float32) for l in a.layers})
    np.savez(d / f"part{i_sh}.npz", **arr)
    json.dump({"meta": meta, "skipped_long": skipped, "reads": len(mine)}, open(d / f"part{i_sh}.json", "w"))
    if i_sh == 0 and a.model == "base":  # unit statistics need the start's weights: shard 0 of the start's read
        units(a, model, mlps, arr, d)
    print(f"[c1_probe] shard {a.shard}: {len(mine)} reads, {skipped} longer than {cfg['max_read_tokens']} tokens skipped, "
          f"{len(meta)} positions -> {d}", flush=True)


def units(a, model, mlps, arr, d):
    """Per layer: each unit's activity at the read positions, the chain's rewritten / scaled units, tensor norms and the
    start's rows of the 16 least active free units."""
    import torch  # noqa: PLC0415
    from wsp import case as C  # noqa: PLC0415
    from wsp.fit import chain_units  # noqa: PLC0415
    spec = C._spec_of(a.case, "base")
    rewritten = chain_units(spec) if spec else {}
    scaled = chain_scaled(spec, a.layers) if spec else {l: set() for l in a.layers}
    out = {}
    for l in a.layers:
        m = mlps[l]
        G, U, D = (w.weight.detach().float() for w in (m.gate_proj, m.up_proj, m.down_proj))
        x = torch.tensor(arr[f"x{l}"][:20000], device=G.device).float()
        act = torch.zeros(G.shape[0], device=G.device)
        for c in range(0, len(x), 1024):
            xc = x[c:c + 1024]
            act += (torch.nn.functional.silu(xc @ G.T) * (xc @ U.T)).abs().sum(0)
        score = (act / max(len(x), 1) * D.norm(dim=0)).cpu().numpy()
        bad = set(rewritten.get(l, set()))
        free = [u for u in np.argsort(score) if u not in bad]
        pick = [int(u) for u in free if u not in scaled[l]][:16] or [int(u) for u in free][:16]
        out[l] = {"activity": score.tolist(), "rewritten": sorted(map(int, bad)), "scaled": sorted(map(int, scaled[l])),
                  "norm_gate": float(G.norm()), "norm_up": float(U.norm()), "norm_down": float(D.norm()),
                  "candidates": pick}
        np.savez(d / f"units{l}.npz", gate=G[pick].cpu().numpy(), up=U[pick].cpu().numpy(),
                 down=D[:, pick].cpu().numpy(), units=np.array(pick))
    json.dump(out, open(d / "units.json", "w"))


def merge(a):
    d = Path(a.out) / f"probe_{a.tag}"
    parts = sorted(d.glob("part*.npz"), key=lambda p: int(p.stem[4:]))
    if not parts:
        raise SystemExit(f"no shards in {d}")
    arrs = [dict(np.load(p)) for p in parts]
    metas = [json.load(open(p.with_suffix(".json"))) for p in parts]
    keys = sorted(arrs[0])
    np.savez(d / "probe.npz", **{k: np.concatenate([x[k] for x in arrs if len(x[k])]) for k in keys})
    meta = [m for x in metas for m in x["meta"]]
    json.dump({"meta": meta, "skipped_long": sum(x["skipped_long"] for x in metas),
               "reads": sum(x["reads"] for x in metas)}, open(d / "meta.json", "w"))
    cnt = {}
    for m in meta:
        cnt[m["cls"]] = cnt.get(m["cls"], 0) + 1
    print(f"[c1_probe] merged {len(parts)} shards: {cnt}")


def main():
    cfg = K.load_gates()["c1"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=K.CASE)
    ap.add_argument("--model", default="base", help="base (the start) or an edit of the case (re-read on it)")
    ap.add_argument("--layers", type=int, nargs="+", default=cfg["layers"])
    ap.add_argument("--tag", default="start")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--out", default=str(K.OUT))
    a = ap.parse_args()
    merge(a) if a.merge else run_reads(a, cfg)


if __name__ == "__main__":
    main()
