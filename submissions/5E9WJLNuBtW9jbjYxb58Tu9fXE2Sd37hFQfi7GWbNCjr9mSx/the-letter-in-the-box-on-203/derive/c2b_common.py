"""c2b_common.py (ours): what every step of this entry shares. No GPU, no model: plain functions on practice items and
on the rows a `wsp.case run` writes ({"id", "k", "source", "gold", "n_tokens", "finish", "pred", "correct", "cut",
"think_closed", "kind", "text"}).

  - the case, the start and the file names of the run;
  - lettered-option questions: their options read from the item's own text, the answer a sample put in its last box,
    and whether that answer names an option by its letter ("letter mode") or by its content ("content mode");
  - the box-opening position of a sample (where the model writes the first character inside its last box);
  - one-sided and two-sided Clopper-Pearson bounds of a binomial rate (every share the run reports with an interval).
"""
import hashlib
import json
import os
import re
from pathlib import Path

PROFILE = "qwen35-2b-think"
PARENT = "0009622756-0008"          # entry.json's parent: the start
CASE = "c2b"
POOL_TAG, SCREEN_TAG = "pzf", "pzs"  # sources of the fresh puzzles: pzf_<kind> (pool), pzs_<kind> (screen)
TOP_TAG = "pzt"                      # the top-up puzzles: pzt_<kind> (drawn only when the pool gives too few positives)
KEEP_TAG = "pzk"                     # a source tag kind_of also reads (pzk_<kind>); this entry writes no such source
OUR_SETS = (POOL_TAG, SCREEN_TAG, TOP_TAG)   # the practice sets this entry adds; no shipped set is ever written
WORK = Path(os.environ.get("WORK_DIR", "/workspace/work"))
OUT = WORK / "c2b"                   # every file this entry writes outside the toolkit's case records

THINK_END = "</think>"
_OPT = re.compile(r"^\(([A-R])\)\s?(.*?)\s*$")
_LETTER = re.compile(r"\s*(?:\\text\{)?\s*(?:\(([A-R])\)|([A-R])(?:[.)]?\s*$|[.)]\s))")   # as the practice grader reads a letter
NUM_WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
             "seventeen eighteen nineteen twenty").split()


def read_jsonl(path):
    import gzip  # noqa: PLC0415
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(path).with_name(f".{Path(path).name}.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    tmp.replace(path)


def fold(pid, salt="c2b-fold"):
    """0 or 1, from the problem id alone (the two halves of the cross-fit; every sample of a problem in one half)."""
    return hashlib.sha1(f"{salt}:{pid}".encode()).digest()[0] & 1


def kind_of(item_or_row):
    """The puzzle kind of an item or a row (its source pzf_ / pzs_ / pzt_ / pzk_<kind>, or its subject)."""
    s = item_or_row.get("subject") or item_or_row.get("source") or ""
    for tag in (POOL_TAG, SCREEN_TAG, TOP_TAG, KEEP_TAG):
        if s.startswith(tag + "_"):
            return s[len(tag) + 1:]
    return s


def options(problem):
    """{letter: option text} of a question whose options are listed as "(A) ..." lines after "Options:"; {} else."""
    if "Options:" not in problem:
        return {}
    out = {}
    for line in problem.rsplit("Options:", 1)[1].splitlines():
        m = _OPT.match(line.strip())
        if m:
            out[m.group(1)] = m.group(2)
    return out


def lettered(item):
    """A question whose answer is an option letter "(X)" and whose options are lettered in its text."""
    return bool(re.fullmatch(r"\([A-R]\)", str(item.get("answer") or ""))) and bool(options(item.get("problem", "")))


def norm(s):
    """Content of a box or an option, compared loosely: \\text{} removed, case, spaces, outer brackets, a final period;
    a number word read as its number."""
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", str(s)).strip().strip(".").lower()
    s = re.sub(r"^\((.*)\)$", r"\1", s).strip()
    s = " ".join(s.replace(",", " ").split())
    return str(NUM_WORDS.index(s)) if s in NUM_WORDS else s


def letter_of(pred):
    """The letter a boxed answer names as the practice grader reads it, or None."""
    m = _LETTER.match(pred) if pred is not None else None
    return (m.group(1) or m.group(2)) if m else None


def answer_mode(item, row):
    """How a sample of a lettered question ends: "cut" (token limit), "open" (thinking never closed), "nobox",
    "letter" (the box names a letter), "content" (the box holds the text of one of the options), "other"."""
    if row.get("cut"):
        return "cut"
    if not row.get("think_closed", True):
        return "open"
    pred = row.get("pred")
    if pred is None:
        return "nobox"
    if letter_of(pred):
        return "letter"
    return "content" if content_letters(item, pred) else "other"


def content_letters(item, pred):
    """The letters whose option text equals the boxed text."""
    p = norm(pred)
    return [k for k, v in options(item["problem"]).items() if norm(v) == p]


def box_open_char(text):
    """Index in `text` of the "{" that opens the last box of the final answer (after the thinking), or None: the
    position whose next-token prediction is the first character inside the box."""
    end = text.rfind(THINK_END)
    start = end + len(THINK_END) if end >= 0 else 0
    i = text.rfind("\\boxed")
    while i >= start:
        j = i + len("\\boxed")
        while j < len(text) and text[j] == " ":
            j += 1
        if j < len(text) and text[j] == "{":
            return j
        i = text.rfind("\\boxed", start, i)
    return None


def all_box_chars(text):
    """Indices of every "{" opening a \\boxed anywhere in the text (thinking included)."""
    out, i = [], text.find("\\boxed")
    while i >= 0:
        j = i + len("\\boxed")
        while j < len(text) and text[j] == " ":
            j += 1
        if j < len(text) and text[j] == "{":
            out.append(j)
        i = text.find("\\boxed", i + 1)
    return out


def passes(row):
    return bool(row.get("correct")) and not row.get("cut")


def cp_lower(x, n, conf=0.90):
    """One-sided Clopper-Pearson lower bound of a binomial rate (x of n) at confidence conf."""
    import math  # noqa: PLC0415
    if x <= 0 or n <= 0:
        return 0.0
    if x >= n:
        return (1 - conf) ** (1 / n)

    def tail(p):  # P(X >= x | n, p)
        lp, lq = math.log(p), math.log1p(-p)
        s = [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * lp + (n - j) * lq for j in range(x, n + 1)]
        m = max(s)
        return math.exp(m) * sum(math.exp(v - m) for v in s)
    lo, hi = 1e-12, x / n
    for _ in range(100):
        mid = (lo + hi) / 2
        if tail(mid) > 1 - conf:
            hi = mid
        else:
            lo = mid
    return lo


def cp_interval(x, n, conf=0.90):
    """Two-sided Clopper-Pearson interval (lower, upper) of a binomial rate x of n at confidence conf."""
    if n <= 0:
        return (0.0, 1.0)
    a = (1 + conf) / 2
    return (cp_lower(x, n, a), 1.0 - cp_lower(n - x, n, a))


def load_gates(here=None):
    return json.load(open(Path(here or Path(__file__).resolve().parent) / "gates.json"))
