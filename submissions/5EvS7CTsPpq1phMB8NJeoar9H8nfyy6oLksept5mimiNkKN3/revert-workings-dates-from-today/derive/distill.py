"""distill: on a GPU box, the toolkit's own fit (wsp.fit) on rows of models' answers chosen elsewhere: the rows fitted
into the start (here: rewritten MLP units, --params units), while the start's own right answers on the other kinds of
problem hold everything else (the fit's anchors: a KL to the start on their tokens); then the edit built on the start.
(Written first for sentence routes on another line, hence the --rows/--sentence and --branches forms below; this
method uses only --plain.)

    python3 distill.py prepare --case C --parent SID/edit/edit.json --rows ROWS.jsonl.gz [...] --sentence S
                               [--keep ROWS.jsonl.gz ... --keep-sources gsm8k math ifsynth tuluif bbhsynth]
    python3 distill.py prepare ... --plain-sources math gsm8k     (the model's own answers as they are, several per
                                                                   problem: for --objective rloo or pairs)
    python3 distill.py prepare --case C --parent SID/edit/edit.json --branches NAME=ROWS.jsonl.gz [...] --items ITEMS.jsonl
                               [--keep ROWS.jsonl.gz ... --keep-sources ...]
                                                                  (answers after one thinking, graded elsewhere, to
                                                                   requests of our own: for --objective pairs; each
                                                                   NAME is a run base__NAME.branches of the case, and
                                                                   ITEMS are the requests the toolkit does not know)
    python3 distill.py prepare --case C --parent SID/edit/edit.json --plain NAME=ROWS.jsonl.gz [...]
                                                                  (plain answers chosen elsewhere, a run base__NAME
                                                                   each: several fits of one case on different rows)
    python3 distill.py fit --case C --name N [--seeds 0 1 2 3] [--gpus 0,1,2,3] [--dose 1.0] [--runs RUN ...]
                           [--no-keep] [-- WSP_FIT_ARGS ...]
    DISTILL_SAMPLER=nll|kl,PEN,TEMP python3 distill.py fit ...     (the fit's losses read under the evaluation's
                                                                   sampler: patch_sampler)
    python3 distill.py spec --case C --name N2 --fits F_s0 F_s1 [--dose 1.5]     (fits already made, another dose)
    python3 distill.py build --case C --name N --out MODEL_DIR

prepare: `wsp.case init` without dev or holdout splits (the checks are fastcheck's own fresh sets, never fitted on),
the parent copied into the case; runs base__fit.jsonl (every answer of the sentence in ROWS, the sentence cut off: id
the plain problem, text the continuation after the forced start) and base__keep.jsonl (the plain answers of
--keep-sources in the --keep rows). fit: one `wsp.fit run` per seed, one GPU each, side by side (the starting model
built once first), then `wsp.fit spec` averaging them at --dose. build: the averaged spec built on the champion;
prints the payload and the largest relative changes against the rules' limits. Every build here uses build.py's
archive cache (the same weights as the toolkit's own loading, without re-reading the archive for every op).
Practice problems and the model's own answers only; run it with the toolkit on PYTHONPATH (the box's agent.env).
"""
import argparse
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# the line the case is on (DISTILL_PROFILE=qwen35-2b-think for the 2B line); the payload limit is the toolkit's per
# hidden unit times the base's hidden size (toolkit b0324e5: 4 MiB on 0.8B, 8 MiB on 2B)
PROFILE = os.environ.get("DISTILL_PROFILE", "qwen35-0.8b-think")
LIMITS = {"payload_bytes": 4096 * (2048 if "2b" in PROFILE else 1024), "relative_change_per_tensor": 0.5,
          "relative_change_global": 0.2}


def patch_resolver():
    sys.path.insert(0, str(HERE))
    import build  # noqa: PLC0415
    from wsp import edits  # noqa: PLC0415
    edits._resolve = build.fast_resolve(edits)


def extra_items_path(case):
    from wsp import case as C  # noqa: PLC0415
    return C.cdir(case) / "extra_items.jsonl"


def patch_items(case):
    """Requests of our own beside the toolkit's practice problems: the fit looks a row's request up by its id
    (wsp.data.by_id) to rebuild the prompt, and drops rows it does not find there."""
    path = extra_items_path(case)
    if not path.exists():
        return 0
    from wsp import data  # noqa: PLC0415
    extra = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            r = json.loads(line)
            extra[r["id"]] = r
    toolkit_by_id = data.by_id

    def by_id(spec="practice:all"):
        return {**toolkit_by_id(spec), **extra}

    data.by_id = by_id
    return len(extra)


def first_generated(ids, p):
    """{token id: the first position >= p where it stands}: p is the prompt's length, so these are the tokens the
    answer itself has generated (a continued start counts, as the toolkit samples it: wsp/prefix_penalty.py)."""
    first = {}
    for j in range(p, len(ids)):
        first.setdefault(ids[j], j)
    return first


def patch_sampler(mode, pen, temp, teacher_pen=0.0):
    """The fit's losses read under the evaluation's sampler instead of on the plain logits. The sampler lowers the
    logit of every token the answer has already generated by `pen` (the presence penalty: generated tokens only,
    the prompt's do not count), then divides the logits by `temp`. Set with DISTILL_SAMPLER=MODE,PEN,TEMP:
      nll   every likelihood of the fit (sft, rloo, pairs) is the sampled one: log softmax((z - pen * seen) / temp).
            A token the answer must repeat costs more there, so the fit works hardest where the penalty bites.
      kl    as nll, and the sft loss of a sample becomes KL(start without the penalty || edited with it) over the
            whole vocabulary at each credited token, both at `temp`: the edited model sampled with the penalty is
            pulled to what the start does when sampled without it (the samples should then be the start's answers
            sampled without the penalty). The anchors' KL stays as the toolkit has it.
    A fourth value, DISTILL_SAMPLER=kl,PEN,TEMP,TEACHER_PEN, gives the start a penalty of its own in that KL (0: none;
    above PEN: the edited model is pulled to what the start does under a stronger penalty than the evaluation's).
    """
    import torch  # noqa: PLC0415
    import torch.nn.functional as TF  # noqa: PLC0415
    from torch.utils.checkpoint import checkpoint  # noqa: PLC0415
    from wsp import fit as F  # noqa: PLC0415

    plain_sample = F._Tokens.sample

    def sample(self, r, credit="all", split=0, window=0):
        e = plain_sample(self, r, credit, split, window)
        if e is not None:
            e["p"] = len(self.prompt(r["id"], r["_hint"], r["_think"]))
        return e

    def first_tensor(H, e):
        dev = H.head.weight.device
        first = torch.full((H.head.weight.shape[0],), 1 << 30, dtype=torch.long, device=dev)
        f = first_generated(e["ids"][:e["stop"]], e["p"])
        if f:
            first[torch.tensor(list(f), device=dev)] = torch.tensor(list(f.values()), device=dev)
        return first, torch.arange(e["start"], e["stop"], device=dev)

    def sampled(H, hc, first, pc):
        """Log-probabilities under the sampler for the targets at positions pc (hidden states hc)."""
        z = H._logits(hc)
        return TF.log_softmax((z - pen * (first[None, :] < pc[:, None]).to(z.dtype)) / temp, -1)

    def logp(self, e, fork_q=0.0):
        h, tgt = self.hidden(e)
        first, pos = first_tensor(self, e)

        def lp(hc, tc, pc):
            return sampled(self, hc, first, pc).gather(1, tc[:, None])[:, 0]
        c = max(1, self.chunk // 2)
        out = torch.cat([checkpoint(lp, h[a:a + c], tgt[a:a + c], pos[a:a + c], use_reentrant=False)
                         for a in range(0, len(tgt), c)])
        return out, torch.ones_like(out)

    def comp(self, e, h0):
        """Mean over the credited positions of KL(start, no penalty || edited, penalty), both at temp."""
        h, _ = self.hidden(e)
        first, pos = first_tensor(self, e)

        def kl(hc, h0c, pc):
            z0 = self._logits(h0c)
            if teacher_pen:
                z0 = z0 - teacher_pen * (first[None, :] < pc[:, None]).to(z0.dtype)
            q0 = TF.log_softmax(z0 / temp, -1)
            return (q0.exp() * (q0 - sampled(self, hc, first, pc))).sum()
        c = max(1, self.chunk // 4)
        return sum(checkpoint(kl, h[a:a + c], h0[a:a + c], pos[a:a + c], use_reentrant=False)
                   for a in range(0, len(h), c)) / len(h)

    F._Tokens.sample = sample
    F._Head.logp = logp
    if mode == "kl":
        plain_loss = F._example_loss

        def example_loss(H, params, e, kl=1.0, beta=0.1, nll=1.0, fork_q=0.0):
            if e["kind"] == "nll":
                return e["w"] * comp(H, e, F._reference(params, lambda: H.hidden(e)[0])), None
            return plain_loss(H, params, e, kl, beta, nll, fork_q)
        F._example_loss = example_loss
    print(json.dumps({"sampler_loss": mode, "pen": pen, "temp": temp, "teacher_pen": teacher_pen}), flush=True)


def read_rows(paths):
    for p in paths:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def continuations(rows, sentence):
    """The sentence's answers with the forced start cut off: (rows for the fit, how many starts did not match)."""
    out, odd = [], 0
    for r in rows:
        pid, _, sent = r["id"].partition("@")
        if sent != sentence:
            continue
        n = int(r.get("prefix_chars") or 0)
        if not n or not r["text"][:n].endswith("\n\n"):  # the forced start is the sentence, then a blank line
            odd += 1
            continue
        out.append({k: v for k, v in r.items() if k != "prefix_chars"} | {"id": pid, "text": r["text"][n:]})
    return out, odd


def keep_rows(rows, sources):
    return [r for r in rows if "@" not in r["id"] and (r.get("source") or "") in sources]


def cmd_prepare(a):
    from wsp import case as C  # noqa: PLC0415
    from wsp.common import write_jsonl  # noqa: PLC0415
    if not (C.cdir(a.case) / "case.json").exists():
        subprocess.run([sys.executable, "-m", "wsp.case", "init", a.case, "--profile", PROFILE, "--parent", a.parent,
                        "--dev", "0", "--holdout", "0"], check=True)
    runs = C.RUNS / a.case
    runs.mkdir(parents=True, exist_ok=True)
    if a.branches:  # answers after one thinking to requests of our own, graded where the checkers are
        if not a.items:
            raise SystemExit("--branches needs --items (the requests)")
        items = [json.loads(x) for x in Path(a.items).read_text(encoding="utf-8").split("\n") if x.strip()]
        have = {}
        if extra_items_path(a.case).exists():  # a later prepare of the same case adds its requests
            have = {r["id"]: r for r in map(json.loads, filter(str.strip, extra_items_path(a.case).read_text(
                encoding="utf-8").split("\n")))}
        have.update({r["id"]: r for r in items})
        extra_items_path(a.case).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in have.values()),
                                            encoding="utf-8")
        known = {r["id"] for r in items}
        info = {"case": a.case, "items": len(items), "branches": {}}
        for spec in a.branches:
            name, _, path = spec.partition("=")
            rows = list(read_rows([path]))
            unknown = sum(r["id"] not in known for r in rows)
            if unknown or not rows:
                raise SystemExit(f"{name}: {len(rows)} rows, {unknown} of a request that is not in --items")
            write_jsonl(runs / f"base__{name}.branches.jsonl", rows)
            starts = {(r["id"], r.get("from_k")) for r in rows}  # no from_k: whole answers, one start each problem
            info["branches"][name] = {"rows": len(rows), "winning": sum(bool(r["correct"]) for r in rows),
                                      "thinkings": len(starts), "requests": len({i for i, _ in starts})}
    elif a.plain:  # several sets of the model's own plain answers, a run each (base__NAME)
        info = {"case": a.case, "plain": {}}
        if a.items:  # requests the toolkit does not know, added to the case's
            have = {}
            if extra_items_path(a.case).exists():
                have = {r["id"]: r for r in map(json.loads, filter(str.strip, extra_items_path(a.case).read_text(
                    encoding="utf-8").split("\n")))}
            for x in Path(a.items).read_text(encoding="utf-8").split("\n"):
                if x.strip():
                    r = json.loads(x)
                    have[r["id"]] = r
            extra_items_path(a.case).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in have.values()),
                                                encoding="utf-8")
        for spec in a.plain:
            name, _, path = spec.partition("=")
            rows = [r for r in read_rows([path]) if "@" not in r["id"]]
            if not rows:
                raise SystemExit(f"{name}: no rows in {path}")
            write_jsonl(runs / f"base__{name}.jsonl", rows)
            info["plain"][name] = {"rows": len(rows), "passing": sum(bool(r["correct"]) and not r.get("cut") for r in rows),
                                   "problems": len({r["id"] for r in rows})}
    else:
        if a.plain_sources:  # the model's own plain answers (e.g. several per problem, for rloo or pairs)
            fit, odd = keep_rows(read_rows(a.rows), set(a.plain_sources)), 0
        else:
            fit, odd = continuations(read_rows(a.rows), a.sentence)
        if not fit:
            raise SystemExit(f"no answers of sentence {a.sentence!r} / sources {a.plain_sources} in the rows")
        write_jsonl(runs / "base__fit.jsonl", fit)
        info = {"case": a.case, "sentence": a.sentence or None, "plain_sources": a.plain_sources, "fit_answers": len(fit),
                "fit_passing":
                sum(bool(r["correct"]) and not r.get("cut") for r in fit), "fit_problems": len({r["id"] for r in fit}),
                "starts_not_matching": odd, "by_source": {}}
        for r in fit:
            info["by_source"][r.get("source")] = info["by_source"].get(r.get("source"), 0) + 1
    if a.keep:
        keep = keep_rows(read_rows(a.keep), set(a.keep_sources))
        write_jsonl(runs / "base__keep.jsonl", keep)
        info["keep_answers"] = len(keep)
        info["keep_passing"] = sum(bool(r["correct"]) and not r.get("cut") for r in keep)
    print(json.dumps(info), flush=True)


def cmd_fit(a, extra):
    from wsp import case as C  # noqa: PLC0415
    patch_resolver()
    C.model_path(a.case, C.BASE)  # the starting model (the champion), built once before the fits start side by side
    runs = list(a.runs or ["base__fit"])
    if (C.RUNS / a.case / "base__keep.jsonl").exists() and "base__keep" not in runs and not a.no_keep:
        runs.append("base__keep")
    anchor = []
    if "base__keep" in runs:
        srcs = sorted({json.loads(x).get("source") for x in open(C.RUNS / a.case / "base__keep.jsonl") if x.strip()})
        anchor = ["--anchor", *srcs]
    gpus = (a.gpus or os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")
    procs = []
    for seed, gpu in zip(a.seeds, gpus * len(a.seeds)):
        name = f"{a.name}_s{seed}"
        cmd = [sys.executable, str(HERE / "distill.py"), "_fitone", "run", a.case, name, "--runs", *runs, *anchor,
               "--seed", str(seed), *extra]
        log = open(HERE.parent / f"fit_{name}.log", "w")
        procs.append((name, subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}, stdout=log,
                                             stderr=subprocess.STDOUT)))
        print(f"fit {name} on GPU {gpu}: log {log.name}", flush=True)
    bad = [n for n, p in procs if p.wait() != 0]
    if bad:
        raise SystemExit(f"fits failed: {bad} (their logs beside this folder)")
    subprocess.run([sys.executable, str(HERE / "distill.py"), "_fitone", "spec", a.case, a.name, "--fits",
                    *[n for n, _ in procs], "--dose", str(a.dose)], check=True)
    print(json.dumps({"spec": str(C.cdir(a.case) / "edits" / f"{a.name}.json"), "fits": [n for n, _ in procs]}),
          flush=True)


def cmd_spec(a):
    """Another spec from fits already made: other fits averaged, another dose (wsp.fit spec)."""
    from wsp import case as C  # noqa: PLC0415
    subprocess.run([sys.executable, str(HERE / "distill.py"), "_fitone", "spec", a.case, a.name, "--fits", *a.fits,
                    "--dose", str(a.dose)], check=True)
    print(json.dumps({"spec": str(C.cdir(a.case) / "edits" / f"{a.name}.json"), "fits": a.fits, "dose": a.dose}),
          flush=True)


def cmd_build(a):
    from wsp import case as C  # noqa: PLC0415
    from wsp import edits  # noqa: PLC0415
    patch_resolver()
    spec = C.cdir(a.case) / "edits" / f"{a.name}.json"
    tensors, payload = edits.spec_size(spec)
    subprocess.run([sys.executable, str(HERE / "build.py"), "--edit", str(spec), "--base", os.environ["AXONRY_BASE_DIR"],
                    "--out", a.out], check=True)
    man = json.loads((Path(a.out) / "wsp_edit_manifest.json").read_text())
    ts = man["tensors"]
    try:                                   # the toolkit's own limit on this base (b0324e5: per hidden unit)
        from wsp.rules import payload_limit  # noqa: PLC0415
        LIMITS["payload_bytes"] = payload_limit(os.environ["AXONRY_BASE_DIR"])
    except ImportError:
        pass
    sq = sum((t["relative_change_vs_parent"] * t["parent_norm"]) ** 2 for t in ts)
    norm = sum(t["parent_norm"] ** 2 for t in ts)
    print(json.dumps({"spec": str(spec), "own_tensors": tensors, "payload_bytes": payload,
                      "payload_ok": payload <= LIMITS["payload_bytes"],
                      "max_relative_change_vs_parent": max((t["relative_change_vs_parent"] for t in ts), default=0.0),
                      "relative_change_vs_parent_over_the_built_tensors": (sq / norm) ** 0.5 if norm else 0.0,
                      "limits": LIMITS}), flush=True)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "_fitone":  # one wsp.fit command with the archive cache
        patch_resolver()
        if len(sys.argv) > 3:
            patch_items(sys.argv[3])  # _fitone run|spec CASE NAME ...
        wait = float(os.environ.get("DISTILL_WAIT_FREE_GB") or 0)
        if wait and sys.argv[2] == "run":  # a GPU that a generation run still holds: wait for it, then keep enough
            import time  # noqa: PLC0415  # of it in use that the next run (it takes GPUs that are 90% free) leaves it
            import torch  # noqa: PLC0415
            from wsp import probe  # noqa: PLC0415
            torch.zeros(1, device="cuda")
            while torch.cuda.mem_get_info()[0] < wait * 2 ** 30:
                time.sleep(0.2)
            hold = [torch.empty(4 * 2 ** 30, dtype=torch.uint8, device="cuda")]
            print(f"[fit] GPU free at {time.strftime('%H:%M:%S', time.gmtime())}", flush=True)
            plain_load = probe.load_model

            def load_model(*args, **kw):
                out = plain_load(*args, **kw)
                hold.clear()
                torch.cuda.empty_cache()
                return out
            probe.load_model = load_model
        if os.environ.get("DISTILL_SAMPLER") and sys.argv[2] == "run":  # MODE,PEN,TEMP: losses under the sampler
            mode, pen, temp, *more = os.environ["DISTILL_SAMPLER"].split(",")
            patch_sampler(mode, float(pen), float(temp), float(more[0]) if more else 0.0)
        from wsp import fit  # noqa: PLC0415
        sys.argv = ["wsp.fit", *sys.argv[2:]]
        fit.main()
        return
    argv, extra = (sys.argv[1:], [])
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--case", required=True)
    p.add_argument("--parent", required=True)
    p.add_argument("--rows", nargs="*", default=[])
    p.add_argument("--branches", nargs="*", default=[], help="NAME=ROWS.jsonl.gz: graded answer branches, a run each")
    p.add_argument("--items", help="with --branches: the requests (JSONL), kept beside the case for the fit")
    p.add_argument("--sentence", default="", help="the forced sentence whose continuations are fitted")
    p.add_argument("--plain", nargs="*", default=[], help="NAME=ROWS.jsonl.gz: plain answers as a run base__NAME each")
    p.add_argument("--plain-sources", nargs="*", default=[],
                   help="instead of a sentence: the plain answers of these sources, as they are (rloo, pairs)")
    p.add_argument("--keep", nargs="*", default=[])
    p.add_argument("--keep-sources", nargs="*", default=["gsm8k", "math", "ifsynth", "tuluif", "bbhsynth"])
    f = sub.add_parser("fit")
    f.add_argument("--case", required=True)
    f.add_argument("--name", required=True)
    f.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    f.add_argument("--gpus")
    f.add_argument("--dose", type=float, default=1.0)
    f.add_argument("--runs", nargs="*", default=[], help="runs of the case to fit on (default: base__fit)")
    f.add_argument("--no-keep", action="store_true", help="no anchors from the case's keep rows")
    sp = sub.add_parser("spec")
    sp.add_argument("--case", required=True)
    sp.add_argument("--name", required=True)
    sp.add_argument("--fits", nargs="+", required=True)
    sp.add_argument("--dose", type=float, default=1.0)
    b = sub.add_parser("build")
    b.add_argument("--case", required=True)
    b.add_argument("--name", required=True)
    b.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        cmd_prepare(a)
    elif a.cmd == "fit":
        cmd_fit(a, extra)
    elif a.cmd == "spec":
        cmd_spec(a)
    else:
        cmd_build(a)


if __name__ == "__main__":
    main()
