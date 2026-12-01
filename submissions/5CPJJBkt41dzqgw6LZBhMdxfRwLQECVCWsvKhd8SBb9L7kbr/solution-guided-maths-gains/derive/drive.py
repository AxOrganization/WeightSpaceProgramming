"""One supervisor for the whole run. Start it ONCE in the sandbox, from the task's work directory, detached:

    setsid nohup python3 submission/derive/drive.py --upload > drive.log 2>&1 < /dev/null &

It starts derive/run.py again, each time as a new process, while run.py asks for it (exit code 3: a job's time is
over), until run.py ends (exit code 0) or the time is over. Nothing of the method changes: the steps, their order and
their time guards are run.py's. This file adds only that the run goes on when nobody is there to start the next job.

What it keeps to:
- one supervisor at a time (a lock in the work directory); run.py has a lock of its own, so a run.py started by hand
  beside it does not overlap (it leaves at once, exit code 4, and the supervisor then waits for the other to end);
- no start without a finite deadline in the future (/etc/axonry-deadline, else task.json -> run.deadline);
- only exit code 3 is answered with a new job. Any other failure is left as it is, with its log, and the supervisor
  ends: nothing is tried again on top of what a failed job left;
- it ends when less than MIN_LEFT minutes are left, when run.py has ended, when `drive.stop` appears in the work
  directory, when a TERM or INT signal arrives, when QUICK jobs in a row each asked for the next one within a minute
  without anything having changed, or when nothing has changed for STALL minutes;
- every end goes through one place: the processes this supervisor's jobs started (run.py, what it started, and the
  detached fit: they carry this supervisor's mark in their environment; they are noted about once a minute while a
  job runs) are ended, and the number still there is written, or "unknown" when one of them could not be shown to
  be gone. Processes of a run.py started by hand carry no such mark and are never touched.
It never uploads, packages or checks anything itself and never writes a file of the case."""
import fcntl
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

# the paths below, and the deadline in deadline(), are read as derive/run.py reads them (lines of 0009611954-0015);
# everything else in this file is ours
D = Path(__file__).resolve().parent
WORK = Path(os.environ.get("WSP_WORK", "/workspace/work/wsp"))
CASES = Path(os.environ.get("WSP_CASES", "/workspace/work/cases"))
TASK = Path("task.json")
MIN_LEFT, STALL, QUICK, POLL = 6, 90, 5, 15          # minutes, minutes, jobs, seconds
STOP = Path("drive.stop")
MARK = f"AX_DRIVE={os.getpid()}.{int(time.time())}"   # in the environment of everything this supervisor starts
SIGNALLED = []


def deadline():
    """The run's deadline as a unix time, or None: without a finite deadline in the future nothing is started."""
    try:
        p = Path("/etc/axonry-deadline")
        dl = float(p.read_text().strip()) if p.exists() else float(json.loads(TASK.read_text())["run"]["deadline"])
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return dl if math.isfinite(dl) and dl > time.time() else None


def say(msg):
    print(f"[drive {time.strftime('%H:%M:%S', time.gmtime())}] {msg}", flush=True)


def note(line):
    """One dated line at the end of PROGRESS.md (its first line, the public status, stays run.py's)."""
    try:
        with open("PROGRESS.md", "a") as f:
            f.write(f"- {time.strftime('%H:%M', time.gmtime())}Z supervisor: {line}\n")
    except OSError:
        pass


def newest():
    """The latest change time of the files the steps write (not the locks, not this supervisor's own logs): progress."""
    t = 0.0
    for root in (WORK, CASES):
        for dp, _, fs in os.walk(root):
            if "/models/" in dp + "/" or "/hf/" in dp + "/":
                continue
            for f in fs:
                if f.endswith(".lock"):
                    continue
                try:
                    t = max(t, os.stat(os.path.join(dp, f)).st_mtime)
                except OSError:
                    pass
    return t


KNOWN = {}                                             # pid -> start time (None: not read), of the marked processes seen so far


def look(pid):
    """("LIVE", start time) for a running process, ("GONE", None) when it does not exist any more or has ended and
    only waits to be collected (state Z or X), ("UNKNOWN", None) when its state could not be read."""
    try:
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        return ("GONE", None) if f[0] in "ZX" else ("LIVE", f[19])
    except (FileNotFoundError, ProcessLookupError):
        return "GONE", None
    except (OSError, IndexError):
        return "UNKNOWN", None


def owned():
    """The running processes that carry this supervisor's mark, or None when that could not be established: the
    process table was not readable, or a process seen with the mark before could not be shown to be gone (its
    environment cannot be read any more and it is still running under the same start time, or its state cannot be
    read at all). A process whose mark is read is running, whatever its state file says."""
    me, out, blind = os.getpid(), [], False
    try:
        pids = [int(p) for p in os.listdir("/proc") if p.isdigit()]
    except OSError:
        return None
    for pid in pids:
        if pid <= 1 or pid == me:
            continue
        try:
            env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        except FileNotFoundError:
            continue                                    # gone meanwhile
        except OSError:                                 # ended and not yet collected, or not readable
            if pid in KNOWN:
                state, t = look(pid)
                if state == "UNKNOWN" or (state == "LIVE" and (KNOWN[pid] is None or t == KNOWN[pid])):
                    blind = True                        # seen as ours before, and not shown to be gone now
            continue                                    # never seen with the mark: not ours
        if MARK.encode() in env:
            out.append(pid)
            state, t = look(pid)
            KNOWN[pid] = t if state == "LIVE" else KNOWN.get(pid)
    return None if blind else out


def cleanup():
    """Ends what this supervisor's jobs started. -> the number of marked processes still there (None: unknown)."""
    for sig, wait in ((signal.SIGTERM, 5), (signal.SIGKILL, 3)):
        pids = owned()
        if pids is None:
            return None
        if not pids:
            return 0
        for p in pids:
            try:
                os.kill(p, sig)
            except OSError:
                pass
        time.sleep(wait)
    pids = owned()
    return None if pids is None else len(pids)


def main():
    upload = "--upload" in sys.argv[1:]
    WORK.mkdir(parents=True, exist_ok=True)
    lock = open(WORK / "drive.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        say("another supervisor holds the lock: this one leaves")
        return 5
    dl = deadline()
    if dl is None:
        say("no finite deadline in the future (/etc/axonry-deadline, task.json run.deadline): not started")
        return 6
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda n, f: SIGNALLED.append(n))
    left = lambda: (dl - time.time()) / 60  # noqa: E731
    say(f"started (pid {os.getpid()}), {left():.0f} min left, upload {'on' if upload else 'off'}")
    note(f"started, {left():.0f} min left")
    env = dict(os.environ, **dict([MARK.split("=", 1)]))
    code, why = 0, "run.py has ended"
    n, quick, last_seen, last_change = 0, 0, newest(), time.time()
    try:
        while True:
            if SIGNALLED:
                code, why = 0, f"signal {SIGNALLED[0]}"; break
            if STOP.exists():
                code, why = 0, "drive.stop"; break
            if left() < MIN_LEFT:
                code, why = 0, f"{left():.0f} min left: no new job"; break
            n += 1
            t_job, job_moved = time.time(), False
            proc = subprocess.Popen([sys.executable, str(D / "run.py")] + (["--upload"] if upload else []), env=env,
                                    stdout=open(f"drive.job{n}.log", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            say(f"job {n}: pid {proc.pid}, {left():.0f} min left")
            stopped, seen_at = None, 0.0
            while proc.poll() is None:
                time.sleep(POLL)
                if time.time() - seen_at >= 4 * POLL:   # the marked processes are noted while they run, not only at the end
                    owned()
                    seen_at = time.time()
                t = newest()
                if t > last_seen:
                    last_seen, last_change, job_moved = t, time.time(), True
                if SIGNALLED:
                    stopped = f"signal {SIGNALLED[0]}"
                elif STOP.exists():
                    stopped = "drive.stop"
                elif time.time() >= dl:
                    stopped = "the deadline has passed"
                elif time.time() - last_change > STALL * 60:
                    stopped = f"nothing has changed for {STALL} min"
                if stopped:
                    break
            if stopped:
                code, why = (7 if "nothing has changed" in stopped else 0), stopped; break
            rc = proc.returncode
            try:
                tail = Path(f"drive.job{n}.log").read_text(errors="replace").strip().splitlines()[-1][:200]
            except (OSError, IndexError):
                tail = ""
            say(f"job {n}: exit code {rc}: {tail}")
            t = newest()
            if t > last_seen:
                last_seen, last_change, job_moved = t, time.time(), True
            if rc == 0:
                break
            if rc == 3:
                quick = quick + 1 if (time.time() - t_job < 60 and not job_moved) else 0
                if quick >= QUICK:
                    code, why = 7, f"{quick} jobs in a row asked for the next one at once and nothing changed"; break
                continue
            if rc == 4:                                 # a run.py started by hand holds run.py's lock: wait, do not count it as ours
                if time.time() - last_change > STALL * 60:
                    code, why = 7, "run.py's lock was held by another run and nothing changed"; break
                time.sleep(60)
                continue
            code, why = 8, f"job {n} failed with exit code {rc}: left as it is (see drive.job{n}.log)"; break
    except Exception as e:  # noqa: BLE001 - the end below is the same for every way out
        code, why = 9, f"supervisor error {e!r}"[:200]
    still = cleanup()
    say(f"leaving: {why}; processes of this supervisor's jobs still there: {'unknown' if still is None else still}")
    note(f"left: {why}; its processes still there: {'unknown' if still is None else still}")
    return code if still == 0 else (code or 10)


if __name__ == "__main__":
    sys.exit(main())
