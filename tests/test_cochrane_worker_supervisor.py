import importlib.util
from pathlib import Path
import signal

import pytest


script = Path(__file__).resolve().parents[1] / "scripts/supervise_cochrane_part1.py"
spec = importlib.util.spec_from_file_location("cochrane_worker_supervisor_test", script)
supervisor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(supervisor)


@pytest.mark.parametrize(("code", "state", "oom_counts", "manual", "expected"), [
    (0, {"status": "paused", "pause_reason": "Process RSS exceeds 1536 MiB"}, (0, 0), False, [4, 3, 2]),
    (-signal.SIGKILL, {"status": "inference"}, (2, 3), False, [4, 3, 2]),
    (-signal.SIGKILL, {"status": "inference"}, (2, 2), False, [4]),
    (0, {"status": "paused", "pause_reason": "Free disk below 20 GiB"}, (0, 0), False, [4]),
    (0, {"status": "paused", "pause_reason": "Qdrant preflight timed out"}, (0, 0), False, [4]),
    (0, {"status": "paused", "pause_reason": "Process RSS exceeds 1536 MiB"}, (0, 0), True, [4]),
    (0, {"status": "completed"}, (0, 0), False, [4]),
])
def test_only_memory_stops_trigger_fallback(code, state, oom_counts, manual, expected):
    attempts, events = [], []
    readings = iter(oom_counts * 3)

    def launch(workers):
        attempts.append(workers)
        return code

    assert supervisor.supervise(
        launch, lambda: (state, manual), lambda event, **fields: events.append(event),
        oom_count=lambda: next(readings),
    ) == code
    assert attempts == expected
    assert events.count("fallback") == len(expected) - 1


def test_success_at_three_workers_prevents_second_fallback():
    attempts = []
    states = iter(({"status": "paused", "pause_reason": "VM available memory below 384 MiB"},
                   {"status": "completed"}))

    def launch(workers):
        attempts.append(workers)
        return 0

    assert supervisor.supervise(
        launch, lambda: (next(states), False), lambda *args, **kwargs: None, oom_count=lambda: 0,
    ) == 0
    assert attempts == [4, 3]
