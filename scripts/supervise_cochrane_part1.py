"""Run Part 1 with four workers and step down on memory-related stops."""

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / ".cache/study_matcher/runs/cochrane-mesh-full-c2-c7-v1-part-1"
MEMORY_PAUSES = (
    "VM available memory below ",
    "Process RSS exceeds ",
    "Sustained memory pressure exceeds ",
)


def oom_kill_count():
    try:
        for line in Path("/proc/vmstat").read_text().splitlines():
            if line.startswith("oom_kill "):
                return int(line.split()[1])
    except (OSError, ValueError):
        return None
    return None


def fallback_reason(returncode, state, *, oom_before, oom_after, intentional_stop):
    if intentional_stop or state.get("status") == "completed":
        return None
    reason = state.get("pause_reason", "")
    if returncode == 0 and state.get("status") == "paused" and reason.startswith(MEMORY_PAUSES):
        return reason
    if (returncode == -signal.SIGKILL and oom_before is not None
            and oom_after is not None and oom_after > oom_before):
        return "Inference subprocess was killed while the VM recorded an OOM kill"
    return None


def supervise(launch, outcome, record, *, oom_count=oom_kill_count):
    for workers in (4, 3, 2):
        oom_before = oom_count()
        record("started", workers=workers)
        returncode = launch(workers)
        state, intentional_stop = outcome()
        reason = fallback_reason(returncode, state, oom_before=oom_before,
                                 oom_after=oom_count(), intentional_stop=intentional_stop)
        record("exited", workers=workers, returncode=returncode, status=state.get("status"),
               completed_cases=state.get("completed_cases"), pause_reason=state.get("pause_reason"),
               error_type=state.get("error_type"))
        if workers > 2 and reason:
            record("fallback", from_workers=workers, to_workers=workers - 1, reason=reason)
            continue
        return returncode


def main():
    child = None
    stopped = False

    def forward(signum, _frame):
        nonlocal stopped
        stopped = True
        if child is not None and child.poll() is None:
            child.send_signal(signum)

    def launch(workers):
        nonlocal child
        if stopped:
            return 130
        child = subprocess.Popen([
            sys.executable, "-u", str(ROOT / "scripts/run_cochrane_full_evaluation.py"),
            "--part", "1", "--execute", "--workers", str(workers), "--resume-targeted-audit-upgrade",
        ], cwd=ROOT, start_new_session=True)
        try:
            if stopped:
                child.terminate()
            return child.wait()
        finally:
            child = None

    def outcome():
        state = json.loads((RUN / "state.json").read_text())
        return state, stopped or (RUN / "PAUSE").exists()

    def record(event, **details):
        row = {"event": event, "utc": datetime.now(timezone.utc).isoformat(), **details}
        with (RUN / "worker_supervisor.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        print(json.dumps(row), flush=True)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, forward)
    with (RUN / "worker_supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        returncode = supervise(launch, outcome, record)
    return 128 - returncode if returncode < 0 else returncode


if __name__ == "__main__":
    sys.exit(main())
