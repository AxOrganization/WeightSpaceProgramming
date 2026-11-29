#!/usr/bin/env python3
"""proj_fix.py: repair a composed gain stack so that it stops costing puzzles without giving back what it gains.

From teacher-forced reads of practice answers only. One step in the space of the stack's log-gains (a few rounds):
  - puzzle rows: the mean token log-prob of the START's own right puzzle answers is brought back to the start's value
    (per answer, positive part; kinds named by --pz-boost weigh more);
  - held rows (weight --w-hold): per problem, the margin  mean log-prob(right answer) - mean log-prob(wrong answer)
    is kept at the stack's value: the start's own answer pairs (--pairs), restarts from one cut point (--branch-pairs)
    and GAIN pairs (--gain-pairs STACK_ROWS:START_ROWS: the stack's own right answer against the start's wrong answer
    on problems the stack newly solves).
  delta = M^-1 J^T (J M^-1 J^T + ridge)^-1 t, J = d(rows)/d(log-gains). With --fisher NAME=ROWS the metric is
  M = 1 + lam * F, F = the diagonal Fisher information of the stack's own answers in ROWS (each set scaled to mean 1):
  the gains move least where the stack's own answers are most sensitive to them. Without it M = 1 (minimum norm).
Other options (--protect, --outmetric, --extra-items, the attribution prune) are variants we measured and do not use in
the entry's run; METHOD.md reports what they read.
Every reading is printed for the fit rows and for held-out rows (other puzzles, other pairs) before anything is saved.

  python proj_fix.py --model M --states P=fits/P/state.pt Q=... CF=... E=... --pz hold.jsonl --pz-test base__pdev.jsonl \
      --pairs word=wfit.jsonl --gain-pairs wgain=S__sw.jsonl:wfit.jsonl mgain=S__mpool.jsonl:pool__mpool.jsonl \
      --branch-pairs maths=edb__mpool.jsonl --fisher mstack=S__mpool.jsonl wstack=S__sw.jsonl --fisher-lam 1000 --out fits/XF
Saves OUT/fix/state.pt (the repair, fit_gains state format: export with `ec/fit_gains.py export --levels 256`).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def quant(lg, levels, min_log):
    x = lg.double().cpu().numpy()
    out = np.zeros_like(x)
    for grp in np.array_split(np.argsort(x), levels):
        if len(grp) and abs(float(x[grp].mean())) >= min_log:
            out[grp] = float(x[grp].mean())
    return torch.tensor(out, dtype=torch.float32)


def h01(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--states", nargs="+", required=True)
    ap.add_argument("--pz", required=True, help="the champion's own puzzle answers (right ones are used) for the fix")
    ap.add_argument("--pz-test", required=True, help="puzzle answers to OTHER problems, read only")
    ap.add_argument("--pairs", nargs="+", required=True, help="NAME=rows.jsonl: the champion's answers x k per problem")
    ap.add_argument("--branch-pairs", nargs="*", help="NAME=branches.jsonl: right / wrong continuations of one cut point, held")
    ap.add_argument("--outmetric", nargs="*", help="NAME=ROWS (the STACK's own answers): FULL per-layer metric: the fix is the minimum change in 1 + lam * C, C = the squared change of each layer's MLP output (units) and attention output (heads) on these answers' tokens per unit change of the log-gains at the stack, C = (A^T A) o (W^T W); directions that leave the layer outputs on these families unchanged are free")
    ap.add_argument("--om-n", type=int, default=100)
    ap.add_argument("--om-win", type=int, default=4096)
    ap.add_argument("--om-lam", type=float, default=100.0)
    ap.add_argument("--lean", action="store_true", help="skip the per-layer and pruned-stack reports (they cost a full sweep each)")
    ap.add_argument("--fisher", nargs="*", help="NAME=ROWS (the STACK's own answers): the fix is taken in the metric 1 + lam * F, F = diagonal Fisher of these answers at the stack, each set scaled to mean 1: coordinates the stack's own behaviour there is sensitive to move less")
    ap.add_argument("--fisher-n", type=int, default=120)
    ap.add_argument("--fisher-win", type=int, default=768)
    ap.add_argument("--fisher-ctx", type=int, default=2600, help="prompt + preceding answer tokens before a Fisher window (memory)")
    ap.add_argument("--fisher-lam", type=float, default=10.0)
    ap.add_argument("--extra-items", help="jsonl of extra practice items (toolkit item format), e.g. new generated puzzles")
    ap.add_argument("--protect", nargs="*", help="LAYER:FRAC: the fix may not move the top FRAC of that layer's coordinates by |log-gain|")
    ap.add_argument("--pz-boost", nargs="*", help="KIND:WEIGHT: puzzle rows of this kind weigh WEIGHT in the fix (all its right answers are used)")
    ap.add_argument("--gain-pairs", nargs="*", help="NAME=STACK_ROWS:CHAMPION_ROWS: the stack's right vs the champion's wrong answers, held")
    ap.add_argument("--bp-max-ctx", type=int, default=4500, help="skip branch pairs whose prompt + prefix is longer (GPU memory)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", default="qwen35-0.8b-think")
    ap.add_argument("--n-pz", type=int, default=240)
    ap.add_argument("--n-pairs", type=int, default=120, help="fit pairs per pair set (as many again held out)")
    ap.add_argument("--win", type=int, default=1536, help="answer tokens read per row")
    ap.add_argument("--w-hold", type=float, default=1.0, help="weight of the pair-hold rows against the puzzle rows")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--ridge", type=float, default=1e-2)
    ap.add_argument("--levels", type=int, default=32)
    ap.add_argument("--levels-out", type=int, default=256)
    ap.add_argument("--min-log", type=float, default=1e-4)
    ap.add_argument("--prune-ratio", type=float, default=1.0,
                    help="cut a coordinate when its puzzle cost exceeds ratio x its word + maths share")
    a = ap.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent / "ec"))    # the package keeps fit_gains.py in derive/ec
    from transformers import AutoTokenizer
    from fit_gains import heads_of
    from wsp import data, profiles
    from wsp.probe import decoder, load_model

    model, _ = load_model(a.model, "cuda")
    model.eval()
    model.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(a.model)
    dev = next(model.parameters()).device
    owner, layers = decoder(model)
    cfg = model.config.get_text_config()
    head = model.get_output_embeddings()

    specs = []
    for s in a.states:
        name, rest = s.split("=", 1)
        path, *mods = rest.split("@")
        specs.append((name, path, mods))
    sts = [torch.load(p, map_location="cpu") for _, p, _ in specs]
    meta = sts[0]["meta"]
    GL = [int(i) for i in meta["layers"]]

    def get(d, i):
        return d[i] if i in d else d.get(str(i))

    gm = {i: torch.zeros(layers[i].mlp.up_proj.out_features, device=dev, requires_grad=True) for i in GL}
    gh = {}
    for i in GL:
        layers[i].mlp.up_proj.register_forward_hook(lambda m, inp, o, i=i: o * torch.exp(gm[i]).to(o.dtype))
        proj, H, hd = heads_of(layers[i], cfg)
        gh[i] = torch.zeros(H, device=dev, requires_grad=True)

        def pre(m, args, i=i, hd=hd):
            x = args[0]
            return (x * torch.exp(gh[i]).to(x.dtype).repeat_interleave(hd),) + tuple(args[1:])
        proj.register_forward_pre_hook(pre)
    params = [gm[i] for i in GL] + [gh[i] for i in GL]
    sizes = [p.numel() for p in params]
    nl = len(GL)

    def as_flat(st, mods):
        lo, hi, kinds = min(GL), max(GL), {"mlp", "head"}
        for m in mods:
            if "-" in m:
                lo, hi = (int(x) for x in m.split("-"))
            elif m in ("mlp", "head"):
                kinds = {m}
        out = []
        for i in GL:
            v = quant(get(st["mlp"], i).float(), a.levels, a.min_log)
            out.append(v if (lo <= i <= hi and "mlp" in kinds) else torch.zeros_like(v))
        for i in GL:
            v = get(st["head"], i)
            v = torch.zeros(gh[i].numel()) if v is None else v.float().clone()
            v[v.abs() < a.min_log] = 0.0
            out.append(v if (lo <= i <= hi and "head" in kinds) else torch.zeros_like(v))
        return torch.cat(out)

    def set_theta(flat):
        with torch.no_grad():
            for p, part in zip(params, flat.split(sizes)):
                p.copy_(part.to(dev))

    single = {n: as_flat(s, mods) for (n, _, mods), s in zip(specs, sts)}
    theta = sum(single.values())
    zero = torch.zeros_like(theta)
    items = dict(data.by_id())
    if a.extra_items:
        items.update({r["id"]: r for r in (json.loads(l) for l in open(a.extra_items) if l.strip())})
    thinking = profiles.get(a.profile)["thinking"]

    def enc(r):
        s = tok.apply_chat_template([{"role": "user", "content": data.user_message(items[r["id"]])}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=thinking)
        return tok(s, add_special_tokens=False).input_ids, tok(r["text"], add_special_tokens=False).input_ids[: a.win]

    def rows_of(p):
        return [json.loads(l) for l in open(p) if l.strip()]

    def pz_rows(p, n, skip=()):
        out, seen = [], set(skip)
        for r in rows_of(p):
            if r["id"] in seen or not r.get("correct", True) or r.get("cut") or r["id"] not in items:
                continue
            seen.add(r["id"])
            pp, g = enc(r)
            out.append({"id": r["id"], "p": pp, "g": g})
        out.sort(key=lambda r: h01(r["id"]))
        return out[:n]

    def pair_rows(p, n):
        by = {}
        for r in rows_of(p):
            if r.get("cut") or r["id"] not in items or r.get("finish") not in (None, "stop"):
                continue
            by.setdefault(r["id"], []).append(r)
        prs = []
        for pid in sorted(by, key=h01):
            g = sorted(by[pid], key=lambda r: r.get("k", 0))
            right = [r for r in g if r.get("correct")]
            wrong = [r for r in g if not r.get("correct")]
            if right and wrong:
                (p1, g1), (p2, g2) = enc(right[0]), enc(wrong[0])
                prs.append({"id": pid, "p": p1, "r": g1, "w": g2})
            if len(prs) >= 2 * n:
                break
        return prs[:n], prs[n:2 * n]

    def branch_pair_rows(p, n, max_ctx=None):
        """the champion's own restarts from one point inside its thinking (an early-decision branch file): per cut point
        with mixed outcomes, one continuation that ends right and one that ends wrong; the margin is read on the first
        --win tokens of each continuation after the shared prompt + prefix (what an early-decision layer learns)"""
        by = {}
        for r in rows_of(p):
            if r.get("cut") or r["id"] not in items or r.get("finish") not in (None, "stop"):
                continue
            by.setdefault((r["id"], r.get("src_k"), r.get("prefix_n")), []).append(r)
        max_ctx = max_ctx or a.bp_max_ctx
        prs, used = [], set()
        for key in sorted(by, key=lambda k: h01(f"{k[0]}|{k[1]}|{k[2]}")):
            if key[0] in used:
                continue
            g = sorted(by[key], key=lambda r: r.get("j", 0))
            right = [r for r in g if r.get("correct")]
            wrong = [r for r in g if not r.get("correct")]
            if not (right and wrong):
                continue
            pp, _ = enc({"id": key[0], "text": ""})
            pre = tok(right[0]["prefix"], add_special_tokens=False).input_ids
            if len(pp) + len(pre) > max_ctx:
                continue
            c1 = tok(right[0]["cont"], add_special_tokens=False).input_ids[: a.win]
            c2 = tok(wrong[0]["cont"], add_special_tokens=False).input_ids[: a.win]
            prs.append({"id": key[0], "p": pp + pre, "r": c1, "w": c2})
            used.add(key[0])                                   # one cut point per problem
            if len(prs) >= 2 * n:
                break
        return prs[:n], prs[n:2 * n]

    pz_fit = pz_rows(a.pz, a.n_pz)
    boost = {}
    for spec in a.pz_boost or []:
        k, w = spec.rsplit(":", 1); boost[k] = float(w)
    if boost:   # make sure every right answer of a boosted kind is in the fit set
        have = {r["id"] for r in pz_fit}
        extra = [r for r in pz_rows(a.pz, 10 ** 6) if r["id"] not in have and any(k in r["id"] for k in boost)]
        pz_fit += extra
    wz = torch.tensor([max([boost[k] for k in boost if k in r["id"]] or [1.0]) for r in pz_fit])
    print(f"[pf] puzzle weights: {dict((k, sum(1 for r in pz_fit if k in r['id'])) for k in boost)} boosted, {len(pz_fit)} fit rows", flush=True)
    pz_test = pz_rows(a.pz_test, a.n_pz, skip={r["id"] for r in pz_fit})
    pairs = {}
    for s in a.pairs:
        name, path = s.split("=", 1)
        pairs[name] = pair_rows(path, a.n_pairs)
    for s in a.branch_pairs or []:
        name, path = s.split("=", 1)
        pairs[name] = branch_pair_rows(path, a.n_pairs)

    def gain_pair_rows(stack_path, base_path, n):
        """the STACK's own gains: problems where the stack wrote a right answer and the champion a finished wrong one;
        pair = (the stack's right answer, the champion's wrong answer). Holding these margins holds what the stack
        newly solves, whatever mechanism it uses"""
        def by(p):
            d = {}
            for r in rows_of(p):
                if r.get("cut") or r["id"] not in items or r.get("finish") not in (None, "stop"):
                    continue
                d.setdefault(r["id"], []).append(r)
            return d
        S, B = by(stack_path), by(base_path)
        prs = []
        for pid in sorted(set(S) & set(B), key=h01):
            right = [r for r in sorted(S[pid], key=lambda r: r.get("k", 0)) if r.get("correct")]
            wrong = [r for r in sorted(B[pid], key=lambda r: r.get("k", 0)) if not r.get("correct")]
            if right and wrong:
                (p1, g1), (_, g2) = enc(right[0]), enc(wrong[0])
                prs.append({"id": pid, "p": p1, "r": g1, "w": g2})
            if len(prs) >= 2 * n:
                break
        return prs[:n], prs[n:2 * n]
    for s in a.gain_pairs or []:
        name, paths = s.split("=", 1)
        sp, bp = paths.split(":", 1)
        pairs[name] = gain_pair_rows(sp, bp, a.n_pairs)
    for k in [k for k, v in pairs.items() if not len(v[0])]:
        print(f"[pf] pair set {k}: no usable pairs, left out", flush=True)
        del pairs[k]
    print(f"[pf] states {[n for n, _, _ in specs]}, gains {theta.numel()} (norm {float(theta.norm()):.3f}); puzzle rows fit "
          f"{len(pz_fit)} / test {len(pz_test)}; pairs " + ", ".join(f"{k} fit {len(v[0])} / test {len(v[1])}" for k, v in pairs.items())
          + f"; window {a.win} tokens", flush=True)

    def lp(p, g, grad=False):
        ids = torch.as_tensor([p + g], device=dev)
        with torch.set_grad_enabled(grad):
            hs = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
            n = len(p)
            lpv = F.log_softmax(head(hs[n - 1: n - 1 + len(g)]).float(), -1)
            return lpv.gather(1, torch.as_tensor(g, device=dev)[:, None])[:, 0].mean()

    def val(row, grad=False):
        if "g" in row:
            return lp(row["p"], row["g"], grad)
        return lp(row["p"], row["r"], grad) - lp(row["p"], row["w"], grad)

    def sweep(rows, flat):
        set_theta(flat)
        return torch.tensor([float(val(r)) for r in rows])

    def report(tag, flat):
        s = [f"puzzles fit {float((sweep(pz_fit, flat) - base['pzf']).mean()):+.4f}",
             f"puzzles TEST {float((sweep(pz_test, flat) - base['pzt']).mean()):+.4f}"]
        for k, (fi, te) in pairs.items():
            s.append(f"{k} margin fit {float((sweep(fi, flat) - base[k + 'f']).mean()):+.4f} TEST {float((sweep(te, flat) - base[k + 't']).mean()):+.4f}")
        print(f"[pf] {tag:24s} (vs champion, nats/token) | " + " | ".join(s), flush=True)

    base = {"pzf": sweep(pz_fit, zero), "pzt": sweep(pz_test, zero)}
    for k, (fi, te) in pairs.items():
        base[k + "f"], base[k + "t"] = sweep(fi, zero), sweep(te, zero)
    for n, v in ({} if a.lean else single).items():
        report(f"layer {n}", v)
    report("STACK", theta)
    held = {k: sweep(fi, theta) for k, (fi, _) in pairs.items()}       # the stack's margins, to be held

    def jac(rows):
        J, now = [], []
        for r in rows:
            for p in params:
                p.grad = None
            v = val(r, grad=True)
            v.backward()
            J.append(torch.cat([p.grad.detach().float().flatten().cpu() for p in params]))
            now.append(float(v))
        return torch.stack(J), torch.tensor(now)

    # ---- 2. attribution at the stack (linear shares), and the pruned stack
    set_theta(theta)
    Jp, _ = jac(pz_fit)
    Jw = {k: jac(fi)[0] for k, (fi, _) in pairs.items()}
    c_pz = Jp.mean(0) * theta                          # > 0: this coordinate's value raises the puzzle answers' log-prob
    c_gain = sum(J.mean(0) for J in Jw.values()) * theta
    cost = (-c_pz).clamp(min=0)
    cut = (cost > a.prune_ratio * c_gain.clamp(min=0)) & (cost > 0)
    pruned = theta.clone()
    pruned[cut] = 0.0
    print(f"[pf] attribution: coordinates moved {int((theta != 0).sum())}, cut {int(cut.sum())} "
          f"(linear puzzle cost removed {float(cost[cut].sum() / (cost.sum() + 1e-12)):.2f} of {float(cost.sum()):.4f}; "
          f"word + maths share removed {float(c_gain[cut].clamp(min=0).sum() / (c_gain.clamp(min=0).sum() + 1e-12)):.2f}); "
          f"cut on heads {int(cut[sum(sizes[:nl]):].sum())}", flush=True)
    if not a.lean:
        report("PRUNED stack", pruned)

    # ---- 1. projection fix
    free = torch.ones_like(theta)
    for spec in a.protect or []:
        name, frac = spec.rsplit(':', 1); v = single[name].abs(); k = int(float(frac) * int((v > 0).sum()))
        if k > 0:
            free[torch.topk(v, k).indices] = 0.0
    if a.protect:
        print(f"[pf] protected coordinates: {int((free == 0).sum())} of {free.numel()} ({a.protect})", flush=True)
    metric = torch.ones_like(theta)
    if a.fisher:
        set_theta(theta)
        Ft = torch.zeros_like(theta)
        for spec in a.fisher:
            name, path = spec.split("=", 1)
            first = {}
            for r in rows_of(path):
                if r.get("cut") or r["id"] not in items or r.get("finish") not in (None, "stop"):
                    continue
                first.setdefault(r["id"], r)                     # one finished answer of the stack per problem, right or wrong
            Fs, used = torch.zeros_like(theta), 0
            for pid in sorted(first, key=lambda x: h01(x + "|fisher")):
                r = first[pid]
                pp = tok(tok.apply_chat_template([{"role": "user", "content": data.user_message(items[pid])}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=thinking), add_special_tokens=False).input_ids
                g_all = tok(r["text"], add_special_tokens=False).input_ids
                room = a.fisher_ctx - len(pp)
                if room < 0 or len(g_all) < 32:
                    continue
                st = int(h01(pid + "|start") * (max(0, min(len(g_all) - a.fisher_win, room)) + 1))   # a window at a depth that fits
                w = g_all[st: st + a.fisher_win]
                for p in params:
                    p.grad = None
                (lp(pp + g_all[:st], w, grad=True) * len(w)).backward()
                Fs += torch.cat([p.grad.detach().float().flatten().cpu() for p in params]) ** 2
                used += 1
                if used >= a.fisher_n:
                    break
            Ft += Fs / (Fs.mean() + 1e-30)
            print(f"[pf] fisher {name}: {used} windows of the stack's own answers", flush=True)
        Ft /= len(a.fisher)
        metric = 1.0 / torch.sqrt(1.0 + a.fisher_lam * Ft)
        q = torch.quantile(Ft, torch.tensor([0.5, 0.9, 0.99]))
        print(f"[pf] fisher metric (lam {a.fisher_lam}): F / mean at 50 / 90 / 99% = {float(q[0]):.3f} / {float(q[1]):.3f} / {float(q[2]):.3f}; "
              f"coordinates damped below half {int((metric < 0.5).sum())} of {metric.numel()}; "
              f"share of the stack's squared norm on them {float((theta[metric < 0.5] ** 2).sum() / (theta ** 2).sum()):.2f}", flush=True)
    blocks = None
    if a.outmetric:
        set_theta(theta)
        n_units = [gm[i].numel() for i in GL]
        Sm = {i: torch.zeros(gm[i].numel(), gm[i].numel(), device=dev) for i in GL}
        Sh = {i: torch.zeros(gh[i].numel(), gh[i].numel(), device=dev) for i in GL}
        ospan, handles, ntok = [0, 0], [], 0

        def om_mlp(i):
            def f(m, args):
                x = args[0][0, ospan[0]: ospan[1]].float()
                Sm[i].add_(x.T @ x)
            return f

        def om_head(i, proj, H, hd):
            Wb = proj.weight.detach().float().reshape(proj.weight.shape[0], H, hd)
            def f(m, args):
                x = args[0][0, ospan[0]: ospan[1]].float().reshape(-1, H, hd)
                y = torch.einsum("thd,ohd->tho", x, Wb)
                Sh[i].add_(torch.einsum("tho,tgo->hg", y, y))
            return f
        for i in GL:
            handles.append(layers[i].mlp.down_proj.register_forward_pre_hook(om_mlp(i)))
            proj, H, hd = heads_of(layers[i], cfg)
            handles.append(proj.register_forward_pre_hook(om_head(i, proj, H, hd)))
        for spec in a.outmetric:
            name, path = spec.split("=", 1)
            first = {}
            for r in rows_of(path):
                if r.get("cut") or r["id"] not in items or r.get("finish") not in (None, "stop"):
                    continue
                first.setdefault(r["id"], r)
            used = 0
            for pid in sorted(first, key=lambda x: h01(x + "|om"))[: a.om_n]:
                pp = tok(tok.apply_chat_template([{"role": "user", "content": data.user_message(items[pid])}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=thinking), add_special_tokens=False).input_ids
                g_ = tok(first[pid]["text"], add_special_tokens=False).input_ids[: a.om_win]
                if len(g_) < 32:
                    continue
                ospan[0], ospan[1] = len(pp), len(pp) + len(g_)
                with torch.no_grad():
                    model.model(input_ids=torch.as_tensor([pp + g_], device=dev), use_cache=False)
                ntok += len(g_)
                used += 1
            print(f"[pf] output metric {name}: {used} answers of the stack", flush=True)
        for h_ in handles:
            h_.remove()
        blocks, off = [], 0
        for i in GL:                                        # MLP blocks, in the flat order
            W = layers[i].mlp.down_proj.weight.detach().float()
            C = ((Sm[i] / ntok) * (W.T @ W)).double().cpu()
            C = C / C.diagonal().mean()
            M = torch.eye(C.shape[0], dtype=torch.float64) + a.om_lam * C
            blocks.append((off, C.shape[0], torch.linalg.cholesky(M)))
            off += C.shape[0]
            del Sm[i]
        for i in GL:
            C = (Sh[i] / ntok).double().cpu()
            C = C / C.diagonal().mean()
            M = torch.eye(C.shape[0], dtype=torch.float64) + a.om_lam * C
            blocks.append((off, C.shape[0], torch.linalg.cholesky(M)))
            off += C.shape[0]
        assert off == theta.numel(), (off, theta.numel())
        print(f"[pf] output metric: {ntok} tokens, {len(blocks)} blocks, lam {a.om_lam}", flush=True)
    delta = torch.zeros_like(theta)
    for rnd in range(a.rounds):
        if rnd:
            set_theta(theta + delta)
            Jp, nowp = jac(pz_fit)
            Jw = {}
            noww = {}
            for k, (fi, _) in pairs.items():
                Jw[k], noww[k] = jac(fi)
        else:
            nowp = sweep(pz_fit, theta)
            noww = held
        tp = (base["pzf"] - nowp).clamp(min=0.0)
        rows_J = [Jp * wz[:, None]] + [a.w_hold * Jw[k] for k in pairs]
        rows_t = [tp * wz] + [a.w_hold * (held[k] - noww[k]) for k in pairs]
        J = torch.cat(rows_J).double()
        t = torch.cat(rows_t).double()
        if blocks is None:
            mm = (free * metric).double()
            J = J * mm[None, :]
            A = J @ J.T
            A = A + a.ridge * A.diagonal().mean() * torch.eye(len(t), dtype=torch.float64)
            step = ((J.T @ torch.linalg.solve(A, t)) * mm).float()
        else:
            Jw = torch.empty_like(J)
            for s0, n0, Lb in blocks:                      # J L^-T, block by block (M = L L^T)
                Jw[:, s0: s0 + n0] = torch.linalg.solve_triangular(Lb, J[:, s0: s0 + n0].T.contiguous(), upper=False).T
            if rnd == 0:
                e0, k0 = (J ** 2).sum(1), 0
                e1 = (Jw ** 2).sum(1)
                for nm, nr in [("puzzles", len(pz_fit))] + [(k, len(pairs[k][0])) for k in pairs]:
                    print(f"[pf] output metric keeps {float(e1[k0: k0 + nr].sum() / e0[k0: k0 + nr].sum()):.4f} of the squared "
                          f"gradient of the {nm} rows", flush=True)
                    k0 += nr
            A = Jw @ Jw.T
            A = A + a.ridge * A.diagonal().mean() * torch.eye(len(t), dtype=torch.float64)
            v = Jw.T @ torch.linalg.solve(A, t)
            st_ = torch.empty_like(v)
            for s0, n0, Lb in blocks:
                st_[s0: s0 + n0] = torch.linalg.solve_triangular(Lb.T.contiguous(), v[s0: s0 + n0, None], upper=True)[:, 0]
            step = st_.float()
        delta = delta + step
        print(f"[pf] round {rnd + 1}: puzzle lp lost (mean positive part) {float(tp.mean()):.4f}; step norm "
              f"{float(step.norm()):.4f}; fix norm {float(delta.norm()):.4f} vs stack {float(theta.norm()):.4f}; "
              f"cos(fix, stack) {float(delta @ theta / (delta.norm() * theta.norm() + 1e-12)):+.3f}", flush=True)
        report(f"STACK + fix r{rnd + 1}", theta + delta)

    parts = delta.split(sizes)
    dq = torch.cat([quant(parts[k], a.levels_out, a.min_log) for k in range(nl)] + [p.clone() for p in parts[nl:]])
    report("STACK + fix (exported)", theta + dq)
    pp = pruned.split(sizes)
    pq = torch.cat([quant(pp[k], a.levels_out, a.min_log) for k in range(nl)] + [p.clone() for p in pp[nl:]])
    if not a.lean:
        report("PRUNED (exported)", pq)

    out = Path(a.out)
    for tag, vec in (("fix", delta), ("pruned", pruned)):
        d = out / tag
        d.mkdir(parents=True, exist_ok=True)
        ps = vec.split(sizes)
        torch.save({"mlp": {i: ps[k].clone() for k, i in enumerate(GL)}, "head": {i: ps[nl + k].clone() for k, i in enumerate(GL)},
                    "meta": meta, "args": vars(a), "n_answers": len(pz_fit), "by_source": {"bbhsynth": len(pz_fit)}}, d / "state.pt")
        print(f"[pf] saved {d / 'state.pt'}", flush=True)


if __name__ == "__main__":
    main()
