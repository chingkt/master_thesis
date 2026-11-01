"""Training-only repeated ablation of identifier repair and manager-direct comparison.

Uses an existing vector collection read-only; embedding calls are prohibited.
Run with --execute after inspecting the saved plan. An interrupted run can resume.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
import statistics

from .agent import effective_manager_prompt, run_query
from .config import load_config
from .dataset import refresh_publication_identifiers
from .failure_analysis import audit_index, audit_retrieval, classify_case
from .io import read_json, read_jsonl, sha256_file, sha256_text, write_json
from .prompt_optimization import _namespace
from .retrieval import PublicationEvidenceIndex
from .vector_store import StudyVectorStore


class NoNewEmbeddings:
    def embed_documents(self, texts):
        raise RuntimeError("This diagnostic forbids new embedding requests; prepare the vector cache first")

    def embed_query(self, text):
        raise RuntimeError("This diagnostic forbids new embedding requests")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="matcher.alessandro-hard-gepa.toml", help="Original prepared dataset and vector collection")
    parser.add_argument("--reference-run", default="alessandro-hard-mix-1k-dual-replay-v4")
    parser.add_argument("--seed-prompt", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.repeats < 2 or args.workers < 1:
        parser.error("Use at least two repeats and one worker")
    config = load_config(args.config)
    root = config.optimization_dataset_dir / "train"
    queries = {q["query_id"]: q for q in read_jsonl(root / "benchmark_queries.jsonl")}
    old = {p["publication_id"]: p for p in read_jsonl(root / "publication_profiles.jsonl")}
    fixed = {pid: refresh_publication_identifiers(p) for pid, p in old.items()}
    studies = {s["study_id"]: s for s in read_jsonl(root / "study_profiles.jsonl")}
    fixed_studies = {sid: {**s, "trial_registration_ids": sorted(set(s.get("trial_registration_ids") or []) | {i for pid in s["publication_ids"] for i in fixed[pid]["registration_ids"]})} for sid, s in studies.items()}
    assert all(old[p]["embedding_text_sha256"] == fixed[p]["embedding_text_sha256"] for p in old)
    prior = config.optimization_runs_dir / args.reference_run
    seed_hash = read_json(prior / "provenance_manifest.json")["seed_candidate_sha256"]
    prior_scores = defaultdict(list)
    for row in read_jsonl(prior / "metric_evaluations.jsonl"):
        if row["split"] == "train" and row["candidate_sha256"] == seed_hash:
            prior_scores[row["query_id"]].append(row["score"])
    selected = {}
    for d in read_jsonl(prior / "proposal_decisions.jsonl"):
        for example in (d.get("replay") or {}).get("regressed_ids", []):
            qid = example.removeprefix("train:")
            if qid in queries:
                selected[qid] = "replay_veto"
    indexes = [PublicationEvidenceIndex(ps, ss) for ps, ss in [(old, studies), (fixed, fixed_studies)]]
    gains = []
    for qid, q in sorted(queries.items()):
        if q["expected_decision"] != "match_existing":
            continue
        reached = [q["expected_study_id"] in {h["study_id"] for h in index.identifier_search(ps[q["query_publication_id"]])} for index, ps in zip(indexes, [old, fixed])]
        if reached == [False, True] and qid not in selected:
            gains.append(qid)
    for qid in sorted(gains, key=lambda q: (not any(s < 1 for s in prior_scores[q]), sha256_text(q)))[:9]:
        selected[qid] = "identifier_gain"
    for decision in ["create_new", "match_existing"]:
        controls = [q for q, scores in prior_scores.items() if scores and all(s == 1 for s in scores) and q not in selected and queries[q]["expected_decision"] == decision]
        for qid in sorted(controls, key=sha256_text)[:3]:
            selected[qid] = "previous_success_control"
    prompt = args.seed_prompt.read_text()
    out = config.paths.work_dir / "development_checks" / args.run_id
    plan = {
        "interpretation": "Selected training stress panel, not a generalization estimate or confirmatory statistical test. Repeats share a study and are not independent samples.",
        "queries": selected, "repeats": args.repeats,
        "arms": ["original_identifiers_dual", "fixed_identifiers_dual", "fixed_identifiers_manager_only"],
        "prompt_sha256": sha256_text(prompt), "reference_run": args.reference_run,
        "inputs": {f: sha256_file(root / f) for f in ["benchmark_queries.jsonl", "publication_profiles.jsonl", "study_profiles.jsonl"]},
        "runtime_source_sha256": {p.name: sha256_file(p) for p in Path(__file__).parent.glob("*.py")},
        "config_hash": config.config_hash,
        "metric_calls": len(selected) * args.repeats * 3,
        "new_embedding_calls_allowed": False,
    }
    if (out / "plan.json").exists() and read_json(out / "plan.json") != plan:
        raise ValueError("Existing diagnostic plan differs; use a fresh run ID")
    write_json(out / "plan.json", plan)
    print(f"Panel: {len(selected)} training studies; {plan['metric_calls']} calls; artifacts: {out}", flush=True)
    if not args.execute:
        return 0
    arms = {}
    for name in plan["arms"]:
        repaired = name != "original_identifiers_dual"
        c = replace(config, agent=replace(config.agent, comparison_enabled=not name.endswith("manager_only")))
        ps, ss = (fixed, fixed_studies) if repaired else (old, studies)
        store = StudyVectorStore(c, embedding_client=NoNewEmbeddings(), collection_namespace=_namespace(config, "train"))
        store.configure_profiles(ps, ss)
        arm_queries = [queries[q] for q in selected]
        audits = {r["query_id"]: r for r in audit_retrieval(arm_queries, ps, store, audit_top_k=100)}
        index = {r["query_id"]: r for r in audit_index(arm_queries, ss, ps, store)}
        arms[name] = c, ps, ss, store, audits, index
        write_json(out / f"{name}_audits.json", {"retrieval": audits, "index": index})
        write_json(out / f"{name}_prompt.json", {"manager": effective_manager_prompt(c, prompt), "comparison_enabled": c.agent.comparison_enabled})

    def evaluate(job):
        name, repeat, qid = job
        path = out / "cases" / f"{name}-{repeat}-{sha256_text(qid)[:16]}.json"
        if path.exists():
            return read_json(path)
        c, ps, ss, store, audits, index = arms[name]
        q = queries[qid]
        result = run_query(c, ps[q["query_publication_id"]], ss, ps, store, manager_prompt=prompt)
        diagnosis = classify_case(q, result, result, index[qid], audits[qid], agent_max_search_depth=c.agent.max_search_depth, manual_review_all_failures=False)
        score = 1 if diagnosis["outcome"] == "correct" else 0 if diagnosis["outcome"] == "missed_existing_study" else -1
        record = {"arm": name, "repeat": repeat, "query_id": qid, "group": selected[qid], "score": score, "diagnosis": diagnosis, "result": result}
        write_json(path, record)
        return record

    # Interleave arms to reduce confounding by time-varying service behavior.
    jobs = [(name, repeat, qid) for repeat in range(args.repeats) for qid in selected for name in arms]
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate, job) for job in jobs]
        for future in as_completed(futures):
            records.append(future.result())
            print(f"Completed {len(records)}/{len(jobs)}", flush=True)
    summary = {"interpretation": plan["interpretation"], "arms": {}, "per_study": {}}
    for name in arms:
        rows = [r for r in records if r["arm"] == name]
        by_query = {q: [r for r in rows if r["query_id"] == q] for q in selected}
        summary["arms"][name] = {"calls": len(rows), "mean_utility": statistics.mean(r["score"] for r in rows), "accuracy": statistics.mean(r["score"] == 1 for r in rows), "outcomes": dict(Counter(r["diagnosis"]["outcome"] for r in rows)), "variable_studies": sum(len({r['score'] for r in rs}) > 1 for rs in by_query.values()), "total_tokens": sum(r["result"]["token_usage"]["total_tokens"] for r in rows), "mean_latency_seconds": statistics.mean(r["result"]["latency_seconds"] for r in rows)}
        summary["per_study"][name] = {q: {"scores": [r["score"] for r in sorted(rs, key=lambda r: r["repeat"])], "group": selected[q]} for q, rs in by_query.items()}
    write_json(out / "summary.json", summary)
    print(summary["arms"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
