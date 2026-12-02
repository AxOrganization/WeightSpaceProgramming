"""deliver.py (ours): the delivery rule of METHOD.md, fixed before any reading, and the upload steps.

  python deliver.py upload           the unit alone on the start (spec C1), if its checks passed
  python deliver.py plan             print what `upload` would do, upload nothing

Rule:
  1. The unit passed its checks (OUT/c1_checks.json): spec C1 (the unit alone, on the start) is uploaded, once.
  2. It did not: nothing is uploaded; REPORT.md says why.
Every upload: `python -m wsp.upload <case> <edit> --task task.json --report REPORT.md --dry-run`, the payload of the
packaged spec against the base's limit (wsp.rules.payload_limit), the organizer's `axonry-check`, then the upload
itself. REH=1 stops before the upload (a rehearsal). Writes OUT/deliver.json.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c2b_common as K  # noqa: E402

REH = os.environ.get("REH", "") == "1"


def jload(p, default=None):
    p = Path(p)
    return json.load(open(p)) if p.exists() else default


def sh(cmd):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, cwd=K.WORK).returncode


def upload(case, edit):
    """package, payload, axonry-check, upload (REH=1: all but the upload) -> True when it is up (or would be)."""
    py = sys.executable
    up = f"{py} -m wsp.upload {case} {edit} --task task.json --report REPORT.md"
    pkg = f"{os.environ.get('WSP_WORK', '.')}/deliver/{case}__{edit}/edit"
    steps = [f"{up} --dry-run",
             f"{py} -c \"from wsp.edits import spec_size; from wsp.rules import payload_limit; from wsp import profiles; "
             f"import json; s = json.load(open('{pkg}/edit.json')); n = spec_size('{pkg}/edit.json'); "
             f"lim = payload_limit(profiles.base_dir(s['base'])); print('payload', n, 'limit', lim); "
             f"raise SystemExit(0 if n[1] <= lim else 1)\"",
             f"axonry-check {pkg} --task task.json"]
    if not REH:
        steps.append(up)
    for c in steps:
        if sh(c) != 0:
            print(f"{edit}: did not pass ({c[:90]}...): not uploaded", flush=True)
            return False
    print(f"{'rehearsal: packaged and checked, not uploaded' if REH else 'UPLOADED'} {edit}", flush=True)
    return True


def note(text):
    with open(K.WORK / "REPORT.md", "a") as f:
        f.write(text.rstrip() + "\n")


def plan(out):
    """-> (edit to upload or None, reason)."""
    chk = jload(out / "c1_checks.json", {"pass": False})
    if chk.get("pass"):
        return "C1", (f"the unit passed its checks: C1 alone on the start (layer(s) {chk.get('layers')}, "
                      f"dose {chk.get('dose')})")
    why = chk.get("why", "no c2b/c1_checks.json")
    return None, f"the unit did not pass its checks ({json.dumps(why)[:300]}): nothing is uploaded"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("upload", "plan"))
    ap.add_argument("--case", default=K.CASE)
    ap.add_argument("--out", default=str(K.OUT))
    a = ap.parse_args()
    out = Path(a.out)
    rec = jload(out / "deliver.json", {})
    edit, why = plan(out)
    print(why, flush=True)
    if a.what == "upload":
        if edit:
            ok = upload(a.case, edit)
            rec["upload"] = {"edit": edit, "uploaded": ok and not REH, "rehearsal": REH, "why": why}
            note(f"- Delivery: {why}; "
                 f"{'uploaded' if ok and not REH else 'packaged (rehearsal)' if ok else 'NOT uploaded (a check failed)'}.")
        else:
            rec["upload"] = {"edit": None, "uploaded": False, "why": why}
            note(f"- Delivery: {why}.")
        K.write_json(out / "deliver.json", rec)


if __name__ == "__main__":
    main()
