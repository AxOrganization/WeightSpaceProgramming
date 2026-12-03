"""npzcache.py: the toolkit's model build with each edit's .npz opened once per process. The idea and its core (a
replacement of wsp.edits._resolve that keeps each opened .npz) follow `_cache_npz` in 0009603843-0016's
derive/i168/compact.py; rewritten here as install / check / selftest.

The toolkit's build (wsp.edits.build -> apply_ops -> _resolve) opens the edit's .npz again for every op it applies.
A champion reaches a run in its archive form: one edit on the base that holds every op of its chain, all arrays in one
.npz (0009591920-0008's: 16,820 ops, one 27 MB .npz). Opening that file 16,820 times makes one build take about 30
minutes on a run machine's CPU (measured: 1,769 s), and a run builds that chain for every model it reads (the start
in each case, each candidate, and axonry-check on each upload). Here _resolve keeps each opened .npz for the rest of
the process. It reads the same arrays from the same file, so the model is the same bit for bit (measured: the same
sha256 for the built safetensors, 89 s). No toolkit file is changed: the function is replaced in this process only.

  import npzcache; npzcache.install()          in a process that builds models
  python npzcache.py check OUT_DIR --task T     axonry-check with the cache, in axonry-check's own interpreter
  python npzcache.py selftest
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def install():
    """replace wsp.edits._resolve in this process by one that opens each .npz once"""
    import numpy as np  # noqa: PLC0415
    from wsp import edits  # noqa: PLC0415
    if getattr(edits, "_npzcache", None) is not None:
        return
    opened = {}

    def _resolve(v, base_dir):
        if v is None or isinstance(v, (list, int, float)):
            return None if v is None else np.asarray(v)
        path, _, key = str(v).partition("#")
        p = str(Path(base_dir) / path)
        if p not in opened:
            opened[p] = np.load(p)
        z = opened[p]
        return np.asarray(z[key] if key else z)
    edits._resolve, edits._npzcache = _resolve, opened


def check_python(text):
    """the interpreter axonry-check runs: the one its script execs (`exec python3 -m axonry.sandbox_tools check "$@"`),
    or the #! interpreter of a console script"""
    m = re.search(r"exec\s+(\S+)\s+-m\s+axonry\.sandbox_tools\b", text)
    if m:
        return shutil.which(m.group(1)) or m.group(1)
    first = text.splitlines()[0] if text else ""
    if first.startswith("#!") and "python" in first:
        parts = first[2:].split()
        return parts[1] if os.path.basename(parts[0]) == "env" else parts[0]
    return sys.executable


def check(argv):
    """axonry-check OUT_DIR --task T with the cache installed, in axonry-check's own interpreter (it imports the same
    axonry and wsp); its exit status is axonry-check's"""
    exe = shutil.which("axonry-check")
    if exe is None:
        raise SystemExit("axonry-check not installed")
    py = check_python(Path(exe).read_text(errors="ignore"))
    code = (f"import sys; sys.path.insert(0, {str(HERE)!r}); import npzcache; npzcache.install(); "
            "from axonry.sandbox_tools import main; sys.exit(main(['check', *sys.argv[1:]]))")
    return subprocess.run([py, "-c", code, *argv]).returncode


def selftest():
    """the cached _resolve returns the same arrays as the toolkit's, and opens each file once"""
    import tempfile  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    from wsp import edits  # noqa: PLC0415
    orig = edits._resolve
    with tempfile.TemporaryDirectory() as d:
        a = {f"a{i}": np.arange(i + 3, dtype=np.float32) * 1.5 for i in range(50)}
        np.savez(Path(d) / "edit.npz", **a)
        want = [orig(f"edit.npz#a{i}", d) for i in range(50)] + [orig([1, 2], d), orig(None, d)]
        install()
        got = [edits._resolve(f"edit.npz#a{i}", d) for i in range(50)] + [edits._resolve([1, 2], d),
                                                                          edits._resolve(None, d)]
        assert all((x is None and y is None) or np.array_equal(x, y) for x, y in zip(want, got))
        assert len(edits._npzcache) == 1
    edits._resolve, edits._npzcache = orig, None
    assert check_python('#!/bin/sh\nexec python3 -m axonry.sandbox_tools check "$@"\n') == (shutil.which("python3")
                                                                                         or "python3")
    assert check_python("#!/usr/bin/env python3.12\nfrom axonry.sandbox_tools import main\n") == "python3.12"
    assert check_python("#!/opt/v/bin/python\nimport sys\n") == "/opt/v/bin/python"
    print("npzcache selftest ok")


def main():
    if sys.argv[1:2] == ["selftest"]:
        return selftest()
    if sys.argv[1:2] == ["check"]:
        return sys.exit(check(sys.argv[2:]))
    print(__doc__)
    return None


if __name__ == "__main__":
    main()
