"""Matched Cochrane arm preparation and receipt-based resumable execution."""
import fcntl
import json
import signal
import subprocess
import sys
import threading
import time
import tomllib
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path

from study_matcher.agent import effective_comparison_prompt, effective_manager_prompt, run_query
from study_matcher.config import load_config
from study_matcher.disk_backed_corpus import DiskStudyVectorStore
from study_matcher.execution_capture import finish_case, recording_case, replay_completed_case
from study_matcher.io import read_json, sha256_file, sha256_text, write_json, write_jsonl
from study_matcher.metrics import evaluate_predictions
from prepare_cochrane_disk_runtime import StoredOnly
from index_cochrane_full import MemoryGuard, Paused
from run_cochrane_full_evaluation import bounded_results
from supervise_cochrane_part1 import supervise

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/matcher.cochrane-full.toml"
ARM_ORDER = "CDAB"


def variant(config, arm):
    if arm == "F":
        return replace(config, retrieval=replace(config.retrieval, lexical_enabled=False))
    if arm in ("G", "H"):
        no_vector = variant(config, "E")
        return replace(no_vector, retrieval=replace(no_vector.retrieval,
            identifier_enabled=False, lexical_enabled=arm == "G"))
    if arm in ("A", "E"):
        return replace(config, retrieval=replace(config.retrieval,
            dense_enabled=config.retrieval.dense_enabled and arm == "A", participants_enabled=False,
            intervention_enabled=False, condition_enabled=False, outcome_enabled=False))
    if arm == "B":
        return replace(config, retrieval=replace(config.retrieval, dense_enabled=False))
    if arm in ("C", "D"):
        return replace(config, evidence=replace(config.evidence, full_text_enabled=False),
                       agent=replace(config.agent, comparison_enabled=arm == "C"))
    raise ValueError("Unknown ablation arm")


def open_store(config):
    index = read_json(config.sample_dir / "index_manifest.json")
    db = config.paths.work_dir / "cochrane_runtime_preflight/corpus.sqlite3"
    if not db.is_file():
        raise ValueError("Prepared Cochrane corpus required")
    store = DiskStudyVectorStore(config, db, embedding_client=StoredOnly())
    info = store.client.get_collection(store.collection_name)
    if info.points_count != 100892 or (info.config.metadata or {}).get("streaming_job_fingerprint") != index["job_fingerprint"]:
        raise ValueError("Wrong retrieval collection")
    return store


def launch(args):
    config = variant(load_config(CONFIG), args.arm)
    raw = tomllib.loads(CONFIG.read_text())["full_evaluation"]
    prompts = {}
    for role in ("main", "comparison"):
        prompt = (CONFIG.parent / raw[role+"_prompt"]).read_text()
        if sha256_text(prompt) != raw[role+"_prompt_sha256"]:
            raise ValueError("Frozen prompt mismatch")
        prompts[role] = prompt
    prompts["main"] = effective_manager_prompt(config, prompts["main"])
    prompts["comparison"] = effective_comparison_prompt(config, prompts["comparison"])
    source = config.sample_dir / "ablation_sample_v1.json"
    cohort = read_json(source)
    cases = cohort["queries"]
    ids = {q["query_id"] for q in cases}
    strata = Counter((q["expected_decision"], q["incoming_pdf"]) for q in cases)
    if len(ids) != 2000 or len(strata) != 4 or set(strata.values()) != {500}:
        raise ValueError("Frozen ablation cohort mismatch")
    plan = dict(arm=args.arm, reference_config=sha256_file(CONFIG), cohort=sha256_file(source),
                routes=list(config.retrieval.enabled_routes()), comparison=config.agent.comparison_enabled,
                pdf=config.evidence.full_text_enabled, model=config.agent.model,
                prompts={role:sha256_text(p) for role,p in prompts.items()},
                implementation=sha256_file(Path(__file__)))
    fixed_candidates = None
    if args.arm == "H":
        from run_thesis_comparisons import records
        baseline = ROOT / "thesis/evidence/cochrane-rq2-ablation-v1/rq1/predictions.jsonl.gz"
        fixed_candidates = {
            row["query_id"]: tuple(hit[0] for _, hit in sorted(
                row["ranks"].items(), key=lambda item: int(item[0])))[:10]
            for row in records(baseline) if row["query_id"] in ids
        }
        if fixed_candidates.keys() != ids:
            raise ValueError("Missing frozen baseline rankings")
        if any(len(ranks) != len(set(ranks)) for ranks in fixed_candidates.values()):
            raise ValueError("Duplicate study in frozen baseline ranking")
        plan["rankings"] = sha256_file(baseline)
        plan["verifier_implementation"] = sha256_file(ROOT / "src/study_matcher/agent.py")
        plan["verifier_protocol"] = "fixed-ranks-no-scores-v1"
    print(json.dumps(plan, indent=2))
    if not args.execute:
        return
    directory = config.runs_dir / ("thesis-ablation-v1-"+args.arm)
    directory.mkdir(exist_ok=True)
    with (directory/"execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan["index"] = sha256_file(config.sample_dir/"index_manifest.json")
        plan["queries"] = sha256_file(config.sample_dir/"benchmark_queries.jsonl")
        for filename, digest in cohort["source_hashes"].items():
            if sha256_file(ROOT / filename) != digest:
                raise ValueError(f"Frozen cohort source changed: {filename}")
        path = directory/"plan.json"
        if path.exists() and read_json(path) != plan:
            raise ValueError("Resume identity changed")
        write_json(path, plan)
        queries = [json.loads(line) for line in (config.sample_dir/"benchmark_queries.jsonl").read_text().splitlines()]
        selected = [q for q in queries if q["query_id"] in ids]
        if [q["query_id"] for q in selected] != [q["query_id"] for q in cases]:
            raise ValueError("Cohort or order mismatch")
        execute_arm(directory, sha256_file(path), selected, config, prompts, args.workers, fixed_candidates)


def execute_arm(directory, fingerprint, selected, config, prompts, workers, fixed_candidates=None):
    state_path = directory / "state.json"
    previous = read_json(state_path) if state_path.exists() else {}
    if previous.get("status") == "completed":
        print(f"{directory.name} already complete", flush=True)
        return
    (directory / "PAUSE").unlink(missing_ok=True)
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
        execute = partial(run_case, directory, fingerprint, store=store, config=config,
                          prompts=prompts, report_fresh=True, fixed_candidates=fixed_candidates)
        outputs = {}
        for q, (result, fresh) in bounded_results(selected, execute, workers, guard.check):
            outputs[q["query_id"]] = result
            state["completed_cases"] = len(outputs)
            write_json(state_path, state)
            print(f"{directory.name} {len(outputs)}/{len(selected)} {q['query_id']} {result['status']}", flush=True)
            if str(result.get("error", "")).startswith(
                ("APIConnectionError", "AuthenticationError", "RateLimitError", "InternalServerError")
            ) and fresh:
                raise Paused("Model transport failed; recorded attempt retained.")
        ordered = [outputs[q["query_id"]] for q in selected]
        write_jsonl(directory / "case_results.jsonl", ordered)
        write_json(directory / "metrics.json", evaluate_predictions(selected, ordered))
        state["status"] = "completed"
    except Paused as exc:
        state.update(status="paused", pause_reason=str(exc))
        print(f"{directory.name}: {exc}", flush=True)
    except BaseException as exc:
        state.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        state["active_seconds"] = previous.get("active_seconds", 0) + time.monotonic() - started
        guard.close()
        write_json(state_path, state)


def launch_suite(args):
    config = load_config(CONFIG)
    with (config.runs_dir / "thesis-ablation-v1-suite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for arm in getattr(args, "arms", ARM_ORDER):
            directory = config.runs_dir / f"thesis-ablation-v1-{arm}"
            state_path = directory / "state.json"

            def outcome():
                state = read_json(state_path) if state_path.exists() else {}
                return state, (directory / "PAUSE").exists()

            def run_workers(workers):
                return subprocess.call([
                    sys.executable, "-u", str(ROOT / "scripts/run_thesis_comparisons.py"),
                    "ablate", "--arm", arm, "--workers", str(workers), "--execute",
                ], cwd=ROOT)

            def record(event, **details):
                print(json.dumps(dict(arm=arm, event=event, **details)), flush=True)

            code = supervise(run_workers, outcome, record)
            state, _ = outcome()
            if code or state.get("status") != "completed":
                raise SystemExit(f"Arm {arm} stopped with state {state.get('status')}: "
                                 f"{state.get('pause_reason') or state.get('error_type') or code}")


def run_case(directory, fingerprint, q, store, config, prompts, *, report_fresh=False, fixed_candidates=None):
    identity = dict(run_id=directory.name, query_id=q["query_id"], plan=fingerprint)
    result = replay_completed_case(directory, identity)
    fresh = result is None
    if fresh:
        with recording_case(directory, identity) as cap:
            result = finish_case(cap, run_query(config, store.publications[q["query_publication_id"]],
                store.studies, store.publications, store, manager_prompt=prompts["main"],
                comparison_prompt=prompts["comparison"],
                **({"fixed_candidate_ids": fixed_candidates[q["query_id"]]} if fixed_candidates is not None else {})))
    row = {"query_id":q["query_id"], **{k:result[k] for k in
        ("decision","status","error","tool_usage","latency_seconds","token_usage","measurement")}}
    return (row, fresh) if report_fresh else row
