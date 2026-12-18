"""Log baseline worker memory and restart at lower concurrency on VM memory pressure."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import sys
import time

from study_matcher.io import write_json
from supervise_cochrane_part1 import oom_kill_count

RUNNER = Path(__file__).with_name("run_cochrane_bm25_pubmedbert.py")


def proc_memory(pid):
    fields = {}
    for line in (Path("/proc") / str(pid) / "smaps_rollup").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in {"Rss", "Pss"}:
            fields[key.lower() + "_mib"] = round(int(value.split()[0]) / 1024, 2)
    return fields


def process_group_memory(leader):
    processes = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        pid = int(proc.name)
        try:
            # After the closing parenthesis, the fields start with state, ppid and pgrp.
            group = int((proc / "stat").read_text().rsplit(")", 1)[1].split()[2])
            if group != leader:
                continue
            role = "runner" if pid == leader else (
                "worker" if b"spawn_main" in (proc / "cmdline").read_bytes() else "helper"
            )
            processes.append(dict(pid=pid, role=role, **proc_memory(pid)))
        except (OSError, ValueError, IndexError):
            # A subprocess can exit between the directory scan and the reads.
            continue
    return processes


def vm_memory():
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in {"MemAvailable", "SwapTotal", "SwapFree"}:
            info[key] = int(value.split()[0]) / 1024
    return info["MemAvailable"], info["SwapTotal"] - info["SwapFree"]


def completed_queries(directory):
    database = directory / "results.sqlite3"
    if not database.is_file():
        return 0
    try:
        with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.1) as db:
            return db.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0]
    except sqlite3.Error:
        return None


def worker_levels(requested):
    return [requested, *(count for count in (8, 6, 4, 3, 2, 1) if count < requested)]


def stop_group(child):
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()


def supervise(args, runner_args):
    requested_stop = False

    def request_stop(_signum, _frame):
        nonlocal requested_stop
        requested_stop = True

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, request_stop)

    def state(status, workers, **fields):
        record = dict(utc=datetime.now(timezone.utc).isoformat(), status=status, workers=workers, **fields)
        write_json(args.output / "supervisor-state.json", record)
        print(json.dumps(record), flush=True)

    for workers in worker_levels(args.workers):
        if requested_stop or (args.output / "PAUSE").exists():
            state("paused", workers, reason="Manual pause")
            return 75
        available, _ = vm_memory()
        if available < args.min_available_mib or shutil.disk_usage(args.output).free < args.min_free_gib * 1024**3:
            state("paused", workers, reason="Insufficient VM memory or disk before launch",
                  available_mib=available)
            return 75
        oom_before = oom_kill_count()
        command = [sys.executable, "-u", str(RUNNER), "--output", str(args.output), "--workers", str(workers),
                   *runner_args]
        low_samples = 0
        worker_peaks = {}
        runner_peak = float(0)
        reason = None
        child = subprocess.Popen(command, start_new_session=True)
        started = time.monotonic()
        try:
            state("running", workers, pid=child.pid, completed_queries=completed_queries(args.output))
            with (args.output / "resources.jsonl").open("a") as log:
                while child.poll() is None:
                    available, swap = vm_memory()
                    disk_gib = shutil.disk_usage(args.output).free / 1024**3
                    processes = process_group_memory(child.pid)
                    runner_peak = max(runner_peak, *(p.get("pss_mib", 0) for p in processes if p["role"] == "runner"), 0)
                    for proc in processes:
                        if proc["role"] == "worker":
                            worker_peaks[proc["pid"]] = max(worker_peaks.get(proc["pid"], 0), proc.get("pss_mib", 0))
                    log.write(json.dumps(dict(
                        utc=datetime.now(timezone.utc).isoformat(), workers=workers, available_mib=available,
                        swap_mib=swap, disk_free_gib=round(disk_gib, 3), processes=processes,
                        completed_queries=completed_queries(args.output),
                    )) + "\n")
                    log.flush()
                    low_samples = low_samples + 1 if available < args.min_available_mib else 0
                    if requested_stop or (args.output / "PAUSE").exists():
                        reason = "Manual pause"
                    elif disk_gib < args.min_free_gib:
                        reason = "Free disk below threshold"
                    elif low_samples >= 2 or available < args.min_available_mib / 2:
                        reason = "VM available memory below threshold"
                    if reason is not None:
                        stop_group(child)
                        break
                    try:
                        child.wait(timeout=args.interval)
                    except subprocess.TimeoutExpired:
                        pass
        finally:
            stop_group(child)
        oom_after = oom_kill_count()
        if (reason is None and child.returncode != 0 and oom_before is not None
                and oom_after is not None and oom_after > oom_before):
            reason = "VM recorded an OOM kill during the run"
        memory_stop = reason in {"VM available memory below threshold", "VM recorded an OOM kill during the run"}
        state(
            "completed" if child.returncode == 0 else "reducing_workers" if memory_stop and workers > 1
            else "paused" if reason else "failed",
            workers, returncode=child.returncode, reason=reason,
            elapsed_s=round(time.monotonic() - started, 2), completed_queries=completed_queries(args.output),
            worker_peak_pss_mib=worker_peaks, runner_peak_pss_mib=runner_peak,
        )
        if memory_stop and workers > 1:
            time.sleep(args.interval)
            continue
        return 75 if reason else child.returncode
    return 75


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 11), required=True)
    parser.add_argument("--min-available-mib", type=float, default=600)
    parser.add_argument("--min-free-gib", type=float, default=20)
    parser.add_argument("--interval", type=float, default=2)
    parser.add_argument("runner_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    runner_args = args.runner_args[1:] if args.runner_args[:1] == ["--"] else args.runner_args
    if not runner_args or min(args.min_available_mib, args.min_free_gib, args.interval) <= 0:
        parser.error("Provide positive resource thresholds and runner arguments after --")
    if any(field.split("=", 1)[0] in {"--output", "--workers"} for field in runner_args):
        parser.error("Worker count and output directory belong to the supervisor")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.exit(supervise(args, runner_args))


if __name__ == "__main__":
    main()
