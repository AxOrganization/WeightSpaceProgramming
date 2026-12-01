"""merge: two stacked layers of this method as one edit on the parent (the form the upload takes).

    python derive/merge.py LOWER.json UPPER.json OUT_DIR [NAME]

LOWER is the revert's spec (a case started from the parent), UPPER the date layer's spec (a case started from LOWER).
The upper fit leaves alone every MLP unit the lower one rewrote (the toolkit's fit skips the units its start chain
already set: "N rewritten by the start's chain left out"), so the two sets of ops touch different rows and columns
and applying them one after the other equals applying them together. This writes OUT_DIR/NAME.json and
OUT_DIR/NAME.npz (NAME: edit): LOWER's ops, then UPPER's, every array renamed into one archive, "parent" as in LOWER (the parent's
published edit). It stops if the two layers write the same row or column of a tensor. Then check the result with
`axonry-check` (the organizer's admission) before uploading.
"""
import json
import sys
from pathlib import Path

import numpy as np


def layer(spec_path, tag, name):
    p = Path(spec_path)
    spec = json.load(open(p))
    arrays, ops, archives = {}, [], {}
    for op in spec["ops"]:
        op = dict(op)
        for key, val in list(op.items()):
            if isinstance(val, str) and "#" in val and val.split("#", 1)[0].endswith(".npz"):
                f, arr = val.split("#", 1)
                z = archives.setdefault(f, np.load(p.parent / f))
                new = f"{tag}_{arr}"
                arrays[new] = z[arr]
                op[key] = f"{name}.npz#{new}"
        ops.append(op)
    return spec, ops, arrays


def touched(ops, arrays, name):
    out = set()
    for op in ops:
        idx = op.get("rows") or op.get("cols")
        if isinstance(idx, str) and idx.startswith(f"{name}.npz#"):
            kind = "rows" if "rows" in op else "cols"
            for i in np.atleast_1d(arrays[idx.split("#", 1)[1]]).tolist():
                out.add((op["tensor"], kind, int(i)))
    return out


def main():
    lower, upper, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    name = sys.argv[4] if len(sys.argv) > 4 else "edit"
    s1, o1, a1 = layer(lower, "rv", name)
    s2, o2, a2 = layer(upper, "dt", name)
    clash = touched(o1, a1, name) & touched(o2, a2, name)
    if clash:
        raise SystemExit(f"the layers write {len(clash)} of the same rows/columns, e.g. {sorted(clash)[:3]}: not merged")
    out.mkdir(parents=True, exist_ok=True)
    spec = {k: v for k, v in s1.items() if k not in ("ops", "name")} | {"name": name, "ops": o1 + o2}
    json.dump(spec, open(out / f"{name}.json", "w"), indent=1)
    np.savez(out / f"{name}.npz", **a1, **a2)
    size = sum(v.nbytes for v in {**a1, **a2}.values())
    print(json.dumps({"ops": len(spec["ops"]), "arrays": len(a1) + len(a2), "array_bytes": size, "parent": spec.get("parent"),
                      "out": str(out)}))


if __name__ == "__main__":
    main()
