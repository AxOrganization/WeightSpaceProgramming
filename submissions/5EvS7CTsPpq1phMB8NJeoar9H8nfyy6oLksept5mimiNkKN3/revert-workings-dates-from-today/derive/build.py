"""build: on a GPU box, the model a fast check runs: built by the toolkit's own build from a published edit (the flat
form of a champion: the whole chain as one edit on the base), and its model digest computed the way admission
publishes `model_digest`.

    python3 build.py --edit EDIT_JSON --base BASE_DIR --out MODEL_DIR [--want DIGEST] [--accept-rounding]

Exit 0 when the digest is the wanted one. A build on another CPU can round a few weights differently (seen on
2026-11-26 for champion #6: 20,828 weights within 2.4e-4, digest c4fc7074 against the published a57b0a3c); with
--accept-rounding a mismatch is reported and the model is kept, without it the model is refused.

Speed: the toolkit's build opens the edit's .npz archive again for every array an op names (wsp.edits._resolve calls
np.load each time), which for a champion's flat form (14,008 ops, one 25 MB archive) re-reads the archive's directory
about 28,000 times: about 15 minutes on a rented box. Here the same function is replaced, for this process only, by one
that keeps each archive open after its first use: the same arrays in the same order, so the same weights and the same
digest, in seconds. --toolkit-resolve keeps the toolkit's own (slow) path. The toolkit itself is not changed.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def fast_resolve(edits_module):
    """A drop-in for wsp.edits._resolve that opens every .npz once and keeps it open."""
    import numpy as np  # noqa: PLC0415
    toolkit_resolve = edits_module._resolve
    cache = {}

    def _resolve(v, base_dir):
        if v is None or isinstance(v, (list, int, float)):
            return toolkit_resolve(v, base_dir)
        path, _, key = str(v).partition("#")
        p = Path(base_dir) / path
        z = cache.get(p)
        if z is None:
            z = cache[p] = np.load(p)
        return np.asarray(z[key] if key else z)

    return _resolve


def digest(model_dir: Path) -> str:
    import torch  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415
    names = {t["name"] for t in json.loads((model_dir / "wsp_edit_manifest.json").read_text())["tensors"]}
    sha = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(f), "pt") as x:
            for k in x.keys():
                if k in names:
                    t = x.get_tensor(k)
                    b = (t.view(torch.int16) if t.dtype == torch.bfloat16 else t).numpy()
                    sha[k] = hashlib.sha256(b.tobytes()).hexdigest()
    h = hashlib.sha256()
    for n in sorted(sha):
        h.update(f"{n}\0{sha[n]}\n".encode())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--edit", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--want")
    ap.add_argument("--accept-rounding", action="store_true")
    ap.add_argument("--toolkit-resolve", action="store_true", help="the toolkit's own array loading (slow)")
    a = ap.parse_args()
    from wsp import edits  # noqa: PLC0415
    if not a.toolkit_resolve:
        edits._resolve = fast_resolve(edits)
    out = Path(a.out)
    t0 = time.time()
    if not (out / "wsp_edit_manifest.json").exists():
        edits.build(a.edit, str(out), base_dir=a.base)
    built_s = round(time.time() - t0, 1)
    got = digest(out)
    ok = a.want is None or got == a.want
    print(json.dumps({"model": str(out), "digest": got, "want": a.want, "match": ok, "build_seconds": built_s,
                      "resolve": "toolkit" if a.toolkit_resolve else "cached"}), flush=True)
    if not ok and not a.accept_rounding:
        sys.exit(f"digest {got[:12]} is not the published {a.want[:12]}: refused (--accept-rounding keeps it)")


if __name__ == "__main__":
    main()
