"""Replay the non-agentic BM25 + PubMedBERT results and pair them with the agent."""
import argparse
from collections import Counter
from pathlib import Path

from report_cochrane_semantic_comparison import paired_accuracy
from run_cochrane_bm25_pubmedbert import evaluate
from run_thesis_comparisons import indexed, records
from study_matcher.io import read_json, sha256_file, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agent_dir", type=Path)
    parser.add_argument("evidence_dir", type=Path)
    args = parser.parse_args()
    full = args.evidence_dir / "cochrane-full-v1"
    plan = read_json(full / "plan.json")
    metrics = read_json(full / "metrics.json")
    state = read_json(full / "supervisor-state.json")
    threshold_path = args.evidence_dir / "calibration-v1/thresholds.json"
    thresholds = read_json(threshold_path)["thresholds"]
    if thresholds != metrics["thresholds"] or sha256_file(threshold_path) != plan["threshold_sha256"]:
        raise ValueError("Calibration receipt differs from the evaluation plan")
    agent = indexed(records(args.agent_dir / "case_metrics.jsonl.gz"))
    baseline = indexed(records(full / "outcomes.jsonl.gz"))
    if (agent.keys() != baseline.keys() or state["status"] != "completed"
            or len(agent) != state["completed_queries"] or len(agent) != plan["query_count"]):
        raise ValueError("Completed baseline must cover the same queries as the agent")
    queries = list(agent.values())
    results = {}
    for config, threshold in thresholds.items():
        scores = [baseline[query_id]["scores"][config] for query_id in agent]
        assignment = evaluate(queries, scores, threshold)
        ranks = [score["target_rank"] for score in scores if score["target_rank"] is not None]
        hits_at = {str(k): sum(rank <= k for rank in ranks) for k in (1, 5, 10)}
        retrieval = metrics["retrieval"][config]
        if (assignment != metrics["assignment"][config] or hits_at != retrieval["hits_at"]
                or len(ranks) != retrieval["candidate_pool_hits"]):
            raise ValueError(f"{config} scores do not reproduce the finalized metrics")
        changes = Counter()
        for query, score in zip(queries, scores, strict=True):
            linked = score["top_score"] is not None and score["top_score"] >= threshold
            study = score["top_study_id"] if linked else None
            correct = study == query["expected_study_id"]
            changes[int(query["outcome"] == "correct") - int(correct)] += 1
        results[config] = dict(assignment=assignment, retrieval=retrieval,
                               paired_agent_minus_baseline=paired_accuracy(changes))
    write_json(args.evidence_dir / "paired-comparison.json", results)


if __name__ == "__main__":
    main()
