"""Run the frozen Cochrane 2,000-query model swap with GPT-6 Luna."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import signal
import threading
import time
import tomllib

from index_cochrane_full import MemoryGuard, Paused
from pilot_cochrane_closed_model_cost import billing
from run_cochrane_full_evaluation import bounded_results
from thesis_ablation import CONFIG, ROOT, open_store
from study_matcher.agent import _SequentialToolCallChatOpenAI, run_query
from study_matcher.config import load_config
from study_matcher.execution_capture import CapturingHttpClient, finish_case, recording_case, replay_completed_case
from study_matcher.io import read_json, read_jsonl, sha256_file, sha256_text, write_json, write_jsonl
from study_matcher.metrics import evaluate_predictions
from study_matcher.paid_endpoint import OPENROUTER_BASE_URL, openrouter_key

MODEL = "openai/gpt-6-luna"
RUN = "cochrane-luna-model-swap-v1"
COHORT_SHA256 = "ee7af25bca70d7119ecb6672055efe91488d0aa3c36a19b4b22658a5b10665a5"
PILOT_USD = 15.40012875
TRANSIENT_PREFIX = ("APIConnectionError", "APITimeoutError", "InternalServerError", "RateLimitError")
FATAL_HTTP = {401, 402, 403}


class PilotTransport(CapturingHttpClient):
    """Match the worker-side read timeout used in the successful pilot."""
    def send(self, request, *args, **kwargs):
        timeout = request.extensions.setdefault("timeout", {})
        timeout["read"] = min(timeout.get("read") or 45, 45)
        return super().send(request, *args, **kwargs)


def inputs(config):
    sample = config.sample_dir / "ablation_sample_v1.json"
    if sha256_file(sample) != COHORT_SHA256:
        raise ValueError("Frozen cohort differs from the pilot")
    cohort = read_json(sample)
    roster = {r["query_id"]: r for r in cohort["queries"]}
    counts = Counter((r["expected_decision"], r["incoming_pdf"]) for r in roster.values())
    if len(roster) != 2000 or len(counts) != 4 or set(counts.values()) != {500}:
        raise ValueError("Expected 2,000 cases across four 500-case strata")
    for filename, digest in cohort["source_hashes"].items():
        if sha256_file(ROOT / filename) != digest:
            raise ValueError(f"Frozen cohort source changed: {filename}")
    full_path = config.sample_dir / "benchmark_queries.jsonl"
    selected = [q for q in read_jsonl(full_path) if q["query_id"] in roster]
    if [q["query_id"] for q in selected] != list(roster):
        raise ValueError("Frozen query order mismatch")
    prompts = {}
    raw = tomllib.loads(CONFIG.read_text())["full_evaluation"]
    for role in ("main", "comparison"):
        text = (CONFIG.parent / raw[f"{role}_prompt"]).read_text()
        if sha256_text(text) != raw[f"{role}_prompt_sha256"]:
            raise ValueError(f"Frozen {role} prompt differs")
        prompts[role] = text
    plan = {
        "cohort_sha256": COHORT_SHA256, "query_count": 2000,
        "query_file_sha256": sha256_file(full_path),
        "index_sha256": sha256_file(config.sample_dir / "index_manifest.json"),
        "config_sha256": config.config_hash, "implementation_sha256": sha256_file(Path(__file__)),
        "model": MODEL, "reasoning": {"enabled": False}, "temperature": config.agent.temperature,
        "prompts": {role: sha256_text(text) for role, text in prompts.items()},
        "retrieval_routes": list(config.retrieval.enabled_routes()),
        "comparison_enabled": config.agent.comparison_enabled,
        "full_text_enabled": config.evidence.full_text_enabled,
        "http_read_timeout_seconds": 45, "benchmark_cost_usd": PILOT_USD,
    }
    return selected, roster, prompts, plan


def usage_for_case(directory, case_root):
    totals = Counter()
    providers = Counter()
    fatal = set()
    for journal in sorted(case_root.glob("*/events.jsonl")):
        rows = billing(directory, journal.relative_to(directory))
        responses = sum(row["billed_usd"] is not None for row in rows)
        started = sum(event["event"] == "operation_started" and event.get("kind") == "http"
                      for event in read_jsonl(journal))
        totals["http_requests_started"] += started
        totals["billed_requests"] += responses
        totals["unpriced_requests"] += started - responses
        for row in rows:
            if row["status"] in FATAL_HTTP:
                fatal.add(row["status"])
            if row["billed_usd"] is None:
                continue
            totals["billed_usd"] += row["billed_usd"]
            totals["input_tokens"] += row["input"]
            totals["output_tokens"] += row["output"]
            totals["over_100000_input_requests"] += row["input"] > 100000
            totals["reasoning_tokens"] += row["reasoning"] or 0
            totals["cached_input_tokens"] += row["cache_read_tokens"] or 0
            totals["cache_write_tokens"] += row["cache_write_tokens"] or 0
            providers[row["provider"] or "unreported"] += 1
    return dict(totals), dict(providers), sorted(fatal)


def case_result(directory, fingerprint, query, store, config, model, prompts, *,
                recover_invalid_manager_call=False):
    query_id = query["query_id"]
    identity = {"run_id": directory.name, "query_id": query_id, "plan": fingerprint}
    case_root = directory / "raw_capture/cases" / sha256_text(query_id)
    archived = case_root.glob("*/retryable-complete.json")
    already_retried = any(archived)
    result = replay_completed_case(directory, identity)
    if result is None:
        profile = store.publications[query["query_publication_id"]]
        for attempt in range(1 if already_retried else 2):
            with recording_case(directory, identity) as capture:
                result = finish_case(capture, run_query(
                    config, profile, store.studies, store.publications, store,
                    model=model, manager_prompt=prompts["main"], comparison_prompt=prompts["comparison"],
                    recover_invalid_manager_call=recover_invalid_manager_call,
                ))
            error = str(result.get("error") or "")
            if attempt or already_retried or not error.startswith(TRANSIENT_PREFIX):
                break
            original = capture.directory / "completed.json"
            original.rename(capture.directory / "retryable-complete.json")
    usage, providers, fatal = usage_for_case(directory, case_root)
    return {
        "query_id": query_id, "status": result["status"], "decision": result["decision"],
        "tool_usage": result["tool_usage"], "latency_seconds": result["latency_seconds"],
        "transport_failure": str(result.get("error") or "").startswith(TRANSIENT_PREFIX),
        "usage": usage, "providers": providers, "fatal_http_status": fatal,
    }


def run(config, selected, roster, prompts, plan, workers):
    directory = config.runs_dir / RUN
    directory.mkdir(exist_ok=True)
    state_path = directory / "state.json"
    with (directory / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = directory / "plan.json"
        if plan_path.exists() and read_json(plan_path) != plan:
            raise ValueError("Cannot resume the Luna arm with changed inputs")
        write_json(plan_path, plan)
        fingerprint = sha256_file(plan_path)
        previous = read_json(state_path) if state_path.exists() else {}
        if previous.get("status") == "completed":
            print(f"{RUN} already complete", flush=True)
            return
        stop = threading.Event()
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, lambda *_: stop.set())
        guard = MemoryGuard(directory, stop, rss_limit_mib=1536)
        state = dict(status="inference", query_count=len(selected), completed_cases=0, workers=workers)
        write_json(state_path, state)
        started = time.monotonic()
        try:
            guard.start()
            store = open_store(config)
            model = _SequentialToolCallChatOpenAI(
                model=MODEL, base_url=OPENROUTER_BASE_URL, api_key=openrouter_key(),
                timeout=config.agent.timeout_seconds, max_retries=config.agent.max_retries,
                temperature=config.agent.temperature, use_responses_api=False,
                http_client=PilotTransport(), extra_body={"reasoning": {"enabled": False}},
            )
            totals, counts, providers = Counter(), Counter(), Counter()
            strata = {}
            outputs = {}
            order = sorted(selected, key=lambda q: sha256_text(q["query_id"] + RUN))
            consecutive_transport = 0

            def execute(q):
                return case_result(directory, fingerprint, q, store, config, model, prompts)

            for q, result in bounded_results(order, execute, workers, guard.check):
                outputs[q["query_id"]] = result
                totals.update(result["usage"])
                providers.update(result["providers"])
                counts[result["status"]] += 1
                entry = roster[q["query_id"]]
                group = (entry["expected_decision"], entry["incoming_pdf"])
                stats = strata.setdefault(group, Counter())
                stats.update(cases=1, usd=result["usage"].get("billed_usd", 0))
                projected = 500 * sum(v["usd"] / v["cases"] for v in strata.values()) if len(strata) == 4 else None
                state.update(completed_cases=len(outputs), statuses=dict(counts), usage=dict(totals),
                             providers=dict(providers), projected_2000_usd=projected)
                write_json(state_path, state)
                if len(outputs) % 25 == 0 or len(outputs) <= workers:
                    print(json.dumps(state), flush=True)
                if result["fatal_http_status"]:
                    raise Paused(f"Provider returned HTTP {result['fatal_http_status']}; inspect before sending more requests.")
                if totals["reasoning_tokens"]:
                    raise Paused("Provider reported reasoning tokens in the reasoning-disabled arm.")
                consecutive_transport = consecutive_transport + 1 if result["transport_failure"] else 0
                if consecutive_transport >= workers:
                    raise Paused("A batch failed with persistent transport errors; receipts are preserved.")
            ordered = [outputs[q["query_id"]] for q in selected]
            write_jsonl(directory / "case_results.jsonl", ordered)
            write_json(directory / "metrics.json", evaluate_predictions(selected, ordered))
            state["status"] = "completed"
        except Paused as exc:
            state.update(status="paused", pause_reason=str(exc))
            print(f"{RUN} paused: {exc}", flush=True)
        except BaseException as exc:
            state.update(status="failed", error_type=type(exc).__name__)
            raise
        finally:
            state["active_seconds"] = previous.get("active_seconds", 0) + time.monotonic() - started
            guard.close()
            write_json(state_path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    config = load_config(CONFIG)
    selected, roster, prompts, plan = inputs(config)
    print(json.dumps(plan, indent=2), flush=True)
    if args.execute:
        run(config, selected, roster, prompts, plan, args.workers)


if __name__ == "__main__":
    main()
