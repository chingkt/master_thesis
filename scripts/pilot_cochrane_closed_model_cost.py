"""Measure OpenRouter billing on a fixed ten-query slice of the Cochrane ablation cohort."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import tomllib

from thesis_ablation import CONFIG, open_store
from study_matcher.agent import _SequentialToolCallChatOpenAI, run_query
from study_matcher.config import load_config
from study_matcher.execution_capture import CapturingHttpClient, finish_case, read_blob, recording_case, replay_completed_case
from study_matcher.io import read_json, read_jsonl, sha256_file, sha256_text, write_json
from study_matcher.paid_endpoint import OPENROUTER_BASE_URL, openrouter_key

MODELS = ("anthropic/claude-haiku-5.5", "openai/gpt-6-luna")
HAIKU_CACHE_OPTIONS = {
    "cache_control": {"type": "ephemeral"},
    "provider": {"only": ["claude-on-aws"], "allow_fallbacks": False},
}


def billing(directory, journal):
    rows = []
    for event in read_jsonl(directory / journal):
        if event["event"] != "operation_response" or event.get("kind") != "http":
            continue
        response = read_blob(directory / "raw_capture", event["response"])["body"]
        usage = response.get("usage")
        if not usage or usage.get("cost") is None:
            rows.append({"billed_usd": None, "status": event["status_code"]})
            continue
        prompt_details = usage.get("prompt_tokens_details") or {}
        rows.append({
            "billed_usd": usage["cost"], "status": event["status_code"],
            "provider": response.get("provider"), "input": usage["prompt_tokens"],
            "output": usage["completion_tokens"],
            "reasoning": usage.get("completion_tokens_details", {}).get("reasoning_tokens"),
            "cache_read_tokens": prompt_details.get("cached_tokens"),
            "cache_write_tokens": prompt_details.get("cache_write_tokens"),
        })
    return rows


def main(*, haiku_cache=False):
    config = load_config(CONFIG)
    folder = config.paths.work_dir / "closed-model-cost-pilot-v1"
    plan = read_json(folder / "plan.json")
    if plan["model_ids"] != list(MODELS) or plan["reasoning_enabled"] is not False:
        raise ValueError("Unexpected cost-pilot models or reasoning")
    cohort_path = config.sample_dir / "ablation_sample_v1.json"
    if plan["cohort_sha256"] != sha256_file(cohort_path):
        raise ValueError("Cost pilot comes from a different cohort")
    roster = {r["query_id"]: r for r in read_json(cohort_path)["queries"]}
    groups = {}
    for group in plan["strata"]:
        stratum = (group["class"], group["incoming_pdf"])
        for query_id in group["query_ids"]:
            row = roster[query_id]
            if stratum != (row["expected_decision"], row["incoming_pdf"]) or query_id in groups:
                raise ValueError("Unmatched or repeated pilot ID")
            groups[query_id] = stratum
    if len(groups) != 10 or len(set(groups.values())) != 4:
        raise ValueError("The pilot is exactly ten queries across four strata")
    queries = {q["query_id"]: q for q in read_jsonl(config.sample_dir / "benchmark_queries.jsonl")
               if q["query_id"] in groups}
    raw = tomllib.loads(CONFIG.read_text())["full_evaluation"]
    prompts = {}
    for role in ("main", "comparison"):
        text = (CONFIG.parent / raw[f"{role}_prompt"]).read_text()
        if sha256_text(text) != raw[f"{role}_prompt_sha256"]:
            raise ValueError("Frozen prompt mismatch")
        prompts[role] = text
    store = open_store(config)
    identity = {"pilot_plan_sha256": sha256_file(folder / "plan.json"), "config_sha256": config.config_hash,
                "implementation_sha256": sha256_file(Path(__file__))}
    request_options = {"reasoning": {"enabled": False}}
    if haiku_cache:
        request_options.update(HAIKU_CACHE_OPTIONS)
        identity["request_options"] = request_options
    for model_id in MODELS[:1] if haiku_cache else MODELS:
        name = model_id.split("/")[1]
        directory = folder / (f"{name}-cache" if haiku_cache else name)
        directory.mkdir(exist_ok=True)
        with (directory / "execution.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            model = _SequentialToolCallChatOpenAI(
                model=model_id, base_url=OPENROUTER_BASE_URL, api_key=openrouter_key(),
                timeout=config.agent.timeout_seconds, max_retries=config.agent.max_retries,
                temperature=config.agent.temperature, use_responses_api=False, http_client=CapturingHttpClient(),
                extra_body=request_options,
            )
            costs = []
            for query_id, stratum in groups.items():
                key = {**identity, "model": model_id, "query_id": query_id}
                result = replay_completed_case(directory, key)
                if result is None:
                    profile = store.publications[queries[query_id]["query_publication_id"]]
                    with recording_case(directory, key) as capture:
                        result = finish_case(capture, run_query(
                            config, profile, store.studies, store.publications, store, model=model,
                            manager_prompt=prompts["main"], comparison_prompt=prompts["comparison"],
                        ))
                rows = billing(directory, result["measurement"]["event_journal"])
                known_cost = sum(row["billed_usd"] or 0 for row in rows)
                costs.append({"query_id": query_id, "stratum": stratum, "status": result["status"],
                              "known_billed_usd": known_cost, "requests": rows})
                write_json(directory / "pilot-billing.json", costs)
                print(f"{model_id} {len(costs)}/10 {result['status']} {known_cost:.5f} USD", flush=True)
                if any((row.get("reasoning") or 0) > 0 for row in rows):
                    raise ValueError("Provider reported reasoning tokens in the disabled-reasoning pilot")
                if result["status"] != "completed" and not any(row["status"] == 200 for row in rows):
                    raise ValueError("Model transport failed before the workflow completed a request")
            billing_complete = all(item["status"] == "completed" and item["requests"] and all(row["billed_usd"] is not None
                                   for row in item["requests"]) for item in costs)
            if billing_complete:
                projection = 500 * sum(
                    sum(i["known_billed_usd"] for i in costs if i["stratum"] == stratum)
                    / sum(i["stratum"] == stratum for i in costs) for stratum in set(groups.values())
                )
                summary = {"model": model_id, "projected_2000_usd": projection}
                if haiku_cache:
                    requests = [row for item in costs for row in item["requests"]]
                    for field in ("cache_read_tokens", "cache_write_tokens"):
                        values = [row[field] for row in requests if row[field] is not None]
                        summary[field] = sum(values) if values else None
                        summary[f"{field}_reported_requests"] = len(values)
                write_json(directory / "pilot-summary.json", summary)
                print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--haiku-cache", action="store_true", help="Run the same Haiku cases with prompt caching enabled")
    main(haiku_cache=parser.parse_args().haiku_cache)
