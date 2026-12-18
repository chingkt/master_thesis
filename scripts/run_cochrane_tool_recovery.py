"""Rerun the archived manager fallback cases with strict schemas and one repair."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path

from run_cochrane_luna_model_swap import (
    PilotTransport, RUN, case_result, inputs, openrouter_key, OPENROUTER_BASE_URL, MODEL,
)
from thesis_ablation import CONFIG, ROOT, open_store
from study_matcher.agent import _SequentialToolCallChatOpenAI, create_chat_model
from study_matcher.config import load_config
from study_matcher.execution_capture import read_blob
from study_matcher.io import read_json, read_jsonl, sha256_file, sha256_text, write_json, write_jsonl


def affected(runs, queries, arm):
    originals = [runs / RUN] if arm == "luna" else sorted(runs.glob("*full-c2-c7-v1-part-*"))
    cases = []
    for query in queries:
        key = sha256_text(query["query_id"])
        receipts = [f for path in originals for f in (path / "raw_capture/cases" / key).glob("*/completed.json")]
        if len(receipts) != 1:
            raise ValueError(f"Expected one archived receipt for {arm}: {query['query_id']}")
        receipt = receipts[0]
        record = read_blob(receipt.parents[3], read_json(receipt)["result"])
        if any(event["event_type"] == "structured_output_retry" for event in record["provenance"]["events"]):
            cases.append(query)
    if len(cases) != {"luna": 320, "gemma": 16}[arm]:
        raise ValueError(f"Unexpected affected set for {arm}")
    return cases


def request_diagnostics(directory, query_id):
    root = directory / "raw_capture"
    observations = Counter()
    for path in (root / "cases" / sha256_text(query_id)).glob("*/events.jsonl"):
        for event in read_jsonl(path):
            if event.get("kind") != "http":
                continue
            if "request" in event:
                body = read_blob(root, event["request"])["body"]
                tools = body.get("tools") or []
                if tools:
                    observations["tool_requests"] += 1
                    observations["non_strict_tool_requests"] += not all(
                        tool["function"].get("strict") is True for tool in tools
                    )
            if "response" in event and event.get("status_code") == 200:
                body = read_blob(root, event["response"])["body"]
                for choice in body.get("choices") or []:
                    for call in (choice.get("message") or {}).get("tool_calls") or []:
                        try:
                            json.loads(call["function"]["arguments"])
                        except (TypeError, ValueError):
                            observations["malformed_calls"] += 1
    return dict(observations)


def run(arm, config, cases, prompts, plan, args):
    directory = config.runs_dir / f"cochrane-tool-recovery-{arm}-v1"
    directory.mkdir(exist_ok=True)
    with (directory / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = directory / "plan.json"
        if path.exists() and read_json(path) != plan:
            raise ValueError("Recovery run plan changed")
        write_json(path, plan)
        fingerprint = sha256_file(path)
        results_path = directory / "case_results.jsonl"
        results = list(read_jsonl(results_path)) if results_path.exists() else []
        if [r["query_id"] for r in results] != [q["query_id"] for q in cases[:len(results)]]:
            raise ValueError("Unexpected checkpoint case order")
        spent = sum(r["usage"].get("billed_usd", 0) for r in results)
        if arm == "luna":
            model = _SequentialToolCallChatOpenAI(
                model=MODEL, base_url=OPENROUTER_BASE_URL, api_key=openrouter_key(),
                timeout=config.agent.timeout_seconds, max_retries=config.agent.max_retries,
                temperature=config.agent.temperature, use_responses_api=False,
                http_client=PilotTransport(), extra_body={"reasoning": {"enabled": False}},
                strict_tool_calls=True,
            )
        else:
            model = create_chat_model(config)
            model.strict_tool_calls = True
        store = open_store(config)
        for query in cases[len(results):]:
            if (args.smoke and results) or spent >= args.max_usd:
                break
            result = case_result(directory, fingerprint, query, store, config, model, prompts,
                                 recover_invalid_manager_call=True)
            result["wire"] = request_diagnostics(directory, query["query_id"])
            results.append(result)
            write_jsonl(results_path, results)
            spent += result["usage"].get("billed_usd", 0)
            print(json.dumps({"arm": arm, "completed": len(results), "total": len(cases),
                              "billed_usd": spent, "last_status": result["status"],
                              "wire": result["wire"]}), flush=True)
            if result["wire"].get("non_strict_tool_requests") or result["fatal_http_status"]:
                raise RuntimeError("Tool request configuration or provider authentication failed")
            if len(results) == 1 and (result["status"] != "completed" or
                                      not result["wire"].get("tool_requests")):
                raise RuntimeError("Strict tool smoke test did not complete")
        write_json(directory / "state.json", {"completed": len(results), "total": len(cases),
                                             "billed_usd": spent})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("gemma", "luna"))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-usd", type=float, default=5.42)
    args = parser.parse_args()
    config = load_config(CONFIG)
    queries, _, prompts, original = inputs(config)
    cases = affected(config.runs_dir, queries, args.arm)
    plan = {"arm": args.arm, "model": MODEL if args.arm == "luna" else config.agent.model,
            "original_inputs": original, "strict": True, "manager_repair_limit": 1,
            "query_ids": [q["query_id"] for q in cases],
            "agent_sha256": sha256_file(ROOT / "src/study_matcher/agent.py"),
            "runner_sha256": sha256_file(Path(__file__))}
    print(json.dumps({**plan, "query_ids": len(cases)}), flush=True)
    if args.execute:
        run(args.arm, config, cases, prompts, plan, args)


if __name__ == "__main__":
    main()
