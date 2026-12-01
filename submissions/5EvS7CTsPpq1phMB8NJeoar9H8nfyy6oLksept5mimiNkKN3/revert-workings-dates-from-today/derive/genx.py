"""genx: answers of a model to items of derive/puzzles.py (which are not in the toolkit's item index): the toolkit's
own sampling (wsp.gen: the profile's sampling with the given overrides, seeds from (id, sample, salt), graded by the
toolkit's grader), one vLLM per free GPU of the box.

    python3 derive/genx.py --items SHARD.jsonl --model MODEL_DIR --out ROWS.jsonl.gz [--n 4] [--salt fc]
                   [--sampling temperature=0.4,presence_penalty=1.0] [--profile qwen35-2b-think] [--no-text]

Items with a "prefix" continue that start of the thinking (a forced sentence). An item with "samples": s gets s
answers instead of --n (samples n-s .. n-1 of the toolkit's k0, so its seeds stay those of (id, k, salt)): a baseline
with four answers and sentences with two run in one call, one engine start per GPU. Writes ROWS.jsonl.gz and, last,
ROWS.done.json ({answers, tokens, seconds, tok_per_s, sampling}); a reader takes a shard as finished only when its
done file exists. Run it with the toolkit on PYTHONPATH (the box's agent.env).

The GPUs' shares run as worker processes of this script (wsp.gen's own split, per-GPU compile cache and process
group), each writing its answers to ROWS.parts/ as soon as its engine has them and leaving without the engine's
teardown, which once in a while does not end (the rehearsal of 2026-12-01: an answered share held its GPU and the run
for good); this process then stops the share's process group and merges the shares in the toolkit's order.
"""
import argparse
import gzip
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


def parse_sampling(text: str) -> dict:
    """'temperature=0.4,presence_penalty=1.0' -> {'temperature': 0.4, 'presence_penalty': 1.0}; ints stay ints."""
    out = {}
    for part in filter(None, (p.strip() for p in (text or "").split(","))):
        key, sep, val = part.partition("=")
        if not sep or not key:
            raise SystemExit(f"bad sampling override {part!r}: want key=value")
        try:
            num = float(val)
            out[key] = int(num) if num.is_integer() and "." not in val else num
        except ValueError:
            out[key] = val
    return out


def k0_of(items: list[dict], n: int) -> dict[str, int]:
    """The toolkit's per-problem first sample (k0) for items that ask for fewer answers than n."""
    out = {}
    for r in items:
        s = r.get("samples")
        if s is None:
            continue
        if not isinstance(s, int) or not 1 <= s <= n:
            raise SystemExit(f"item {r['id']}: samples {s!r} is not within 1..{n}")
        if s < n:
            out[r["id"]] = n - s
    return out


def load_items(path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").split("\n") if x.strip()]


def write_rows(rows, path, text=True) -> None:
    tmp = Path(str(path) + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r if text else {k: v for k, v in r.items() if k != "text"}, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_rows(path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def worker(a) -> None:
    """One GPU's share (CUDA_VISIBLE_DEVICES holds that GPU): sample, write, leave at once (no engine teardown)."""
    signal.signal(signal.SIGTERM, lambda *_: os.killpg(0, signal.SIGKILL))  # stopped: the engine goes with it
    from wsp import profiles  # noqa: PLC0415
    from wsp.gen import _generate  # noqa: PLC0415

    items = load_items(a.items)
    rows = _generate(a.model, items, profiles.get(a.profile), n=a.n, k0=k0_of(items, a.n) or 0, salt=a.salt,
                     sampling=parse_sampling(a.sampling))
    write_rows(rows, a.out)
    Path(str(a.out) + ".ok").write_text(f"{len(rows)}\n")
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


def _deathsig():  # a worker is stopped (and stops its engine) when this process dies
    try:
        import ctypes  # noqa: PLC0415
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except OSError:
        pass


def _stop(pid) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)  # the worker's group (start_new_session: its id is the worker's pid)
    except (ProcessLookupError, PermissionError):
        pass


def sample(a, items) -> list[dict]:
    """The answers, the shares run by workers (one per free GPU), merged in the toolkit's order."""
    from wsp import gen  # noqa: PLC0415

    smi_ids = "CUDA_VISIBLE_DEVICES" not in os.environ
    gpus = gen.visible_gpus()
    gpus = gen.free_gpus(gpus, 0.90)[: len(items)] if gpus else [None]
    parts = Path(str(a.out).replace(".jsonl.gz", "") + ".parts")
    parts.mkdir(parents=True, exist_ok=True)
    if len(gpus) > 1:
        print(f"[genx] {len(items)} problems over GPUs {','.join(gpus)}", flush=True)
    procs = {}
    try:
        for i, (g, share) in enumerate(zip(gpus, gen.split_items(items, len(gpus)))):
            src, dst = parts / f"items_{i}.jsonl", parts / f"rows_{i}.jsonl.gz"
            src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in share), encoding="utf-8")
            for old in (dst, Path(str(dst) + ".ok")):
                old.unlink(missing_ok=True)
            env = dict(os.environ)
            if g is not None:
                env["CUDA_VISIBLE_DEVICES"] = g
                env["TRITON_CACHE_DIR"] = os.path.expanduser(f"~/.triton/cache-gpu{g}")
                if smi_ids:
                    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            cmd = [sys.executable, __file__, "--worker", "--items", str(src), "--model", a.model, "--out", str(dst),
                   "--n", str(a.n), "--salt", a.salt, "--sampling", a.sampling, "--profile", a.profile]
            procs[i] = (subprocess.Popen(cmd, env=env, start_new_session=True, preexec_fn=_deathsig), dst)
        shares, waiting = {}, set(procs)
        while waiting:
            time.sleep(5)
            for i in sorted(waiting):
                p, dst = procs[i]
                if Path(str(dst) + ".ok").exists():  # answered: whatever the engine left behind is stopped
                    _stop(p.pid)
                    p.wait()
                    shares[i] = read_rows(dst)
                    waiting.discard(i)
                elif p.poll() is not None:
                    raise SystemExit(f"genx: the share on GPU {gpus[i]} ended (exit {p.returncode}) without its answers")
    finally:
        for p, _ in procs.values():
            _stop(p.pid)
    rows = gen.merge_rows(items, [shares[i] for i in sorted(shares)])
    shutil.rmtree(parts, ignore_errors=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--salt", default="fc")
    ap.add_argument("--sampling", default="")
    ap.add_argument("--profile", default="qwen35-2b-think")
    ap.add_argument("--no-text", action="store_true", help="drop the answers' text (smaller files)")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        worker(a)
    items = load_items(a.items)
    sampling = parse_sampling(a.sampling)
    k0_of(items, a.n)  # checks the items' "samples" before any engine starts
    t0 = time.time()
    rows = sample(a, items)
    dt = time.time() - t0
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_rows(rows, out, text=not a.no_text)
    tokens = sum(r["n_tokens"] for r in rows)
    done = {"answers": len(rows), "tokens": tokens, "seconds": round(dt, 1), "tok_per_s": round(tokens / max(dt, 1)),
            "sampling": sampling, "n": a.n, "salt": a.salt, "items": len(items)}
    Path(str(out).replace(".jsonl.gz", "") + ".done.json").write_text(json.dumps(done) + "\n")
    print(json.dumps(done), flush=True)


if __name__ == "__main__":
    main()
