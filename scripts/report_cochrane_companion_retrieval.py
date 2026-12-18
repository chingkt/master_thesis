"""Report frozen retrieval and exact linkage by visible companion type and count."""
import json
from collections import Counter, defaultdict

from report_cochrane_subgroups import AGENT, BASELINE, OUTPUT
from run_thesis_comparisons import indexed, records

AUDIT = AGENT.with_name("diagnostic_cases.jsonl.gz")
RETRIEVAL = BASELINE.with_name("agentic_retrieval.jsonl.gz")


def analyze(cases, predictions, diagnostics, traces, threshold):
    if not cases.keys() == predictions.keys() == diagnostics.keys() == traces.keys():
        raise ValueError("Frozen artifacts have different query sets")
    groups = defaultdict(lambda: defaultdict(Counter))
    for query_id, case in cases.items():
        target = case["expected_study_id"]
        if not target:
            continue
        diagnosis, trace = diagnostics[query_id], traces[query_id]
        if diagnosis["expected_study_id"] != target or trace["query_publication_id"] != case["query_publication_id"]:
            raise ValueError(f"Frozen artifacts disagree for {query_id}")
        evidence = diagnosis["evidence"]
        companions = set(evidence["target_indexed_companion_ids"])
        prefixes = {pid.split(":", 1)[0] for pid in companions}
        companion_type = {
            frozenset({"pmid"}): "PubMed only",
            frozenset({"who_trialsearch"}): "Registry only",
            frozenset({"pmid", "who_trialsearch"}): "PubMed and registry",
        }.get(frozenset(prefixes))
        if companion_type is None:
            raise ValueError(f"Unexpected indexed companion types for {query_id}: {prefixes}")
        count = "3+" if len(companions) >= 3 else str(len(companions))
        position = trace["target_disclosure_position"]
        prediction = predictions[query_id]
        ranks = [int(rank) for rank, hit in prediction["ranks"].items() if hit[0] == target]
        baseline_rank = min(ranks, default=float("inf"))
        decision = prediction.get("decision") or {}
        baseline_exact = (prediction["status"] == "completed" and decision.get("decision") == "match_existing"
                          and decision.get("matched_study_id") == target)
        if baseline_exact and baseline_rank != 1:
            raise ValueError(f"Exact baseline link does not match the first-ranked study for {query_id}")
        if baseline_rank == 1 and baseline_exact != (prediction["ranks"]["1"][1] >= threshold):
            raise ValueError(f"First-ranked baseline result does not follow the threshold for {query_id}")
        outcomes = dict(
            queries=1, agent_exact=case["outcome"] == "correct", baseline_exact=baseline_exact,
            agent_first=position == 1, baseline_first=baseline_rank == 1,
            agent_top_5=position is not None and position <= 5, baseline_top_5=baseline_rank <= 5,
            agent_top_10=position is not None and position <= 10, baseline_top_10=baseline_rank <= 10,
        )
        for dimension, subgroup in (("Overall", "All existing queries"), ("Companion type", companion_type),
                                    ("Companion count", count), (companion_type, count)):
            groups[dimension][subgroup].update(outcomes)
    return {dimension: {subgroup: dict(row) for subgroup, row in rows.items()}
            for dimension, rows in groups.items()}


def report(groups):
    lines = [
        "# Retrieval and exact linkage by visible companion evidence", "",
        "The denominator for each row includes all existing-study queries in that group. "
        "Companions are the indexed records remaining after masking the incoming PubMed article. "
        "Agent retrieval ranks come from the order in which distinct candidate studies first appeared "
        "in the agent's saved search responses. Baseline ranks come from the frozen cosine search, "
        "before applying the similarity threshold. This comparison is descriptive.", "",
        "| Group | Queries | Agent first | Baseline first | Agent top 10 | Baseline top 10 | Agent exact | Baseline exact |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dimension in ("Overall", "Companion type", "Companion count", "PubMed only", "Registry only",
                      "PubMed and registry"):
        for group, row in sorted(groups[dimension].items()):
            n = row["queries"]
            columns = ("agent_first", "baseline_first", "agent_top_10", "baseline_top_10", "agent_exact",
                       "baseline_exact")
            values = [f"{row[key]:,} ({row[key]/n:.2%})" for key in columns]
            label = f"{dimension}, {group}" if dimension != "Overall" else group
            lines.append("| " + " | ".join([label, f"{n:,}", *values]) + " |")
    lines += ["", "Reproduce with .venv/bin/python scripts/report_cochrane_companion_retrieval.py. "
              "The script uses archived artifacts and makes no model calls.", ""]
    return "\n".join(lines)


def main():
    threshold = json.loads(BASELINE.with_name("plan.json").read_text())["threshold"]
    groups = analyze(*(indexed(records(path)) for path in (AGENT, BASELINE, AUDIT, RETRIEVAL)),
                     threshold=threshold)
    paired = AGENT.parent.with_name("cochrane-mesh-full-c2-c7-v1-semantic-comparison") / "metrics.json"
    frozen = json.loads(paired.read_text())
    overall = groups["Overall"]["All existing queries"]
    expected = {"queries": frozen["existing_queries"], "agent_exact": 6100,
                "baseline_exact": frozen["baseline_metrics"]["true_positive"]}
    for k, suffix in (("1", "first"), ("5", "top_5"), ("10", "top_10")):
        expected[f"agent_{suffix}"] = frozen["retrieval_hits"][k]["agent"]
        expected[f"baseline_{suffix}"] = frozen["retrieval_hits"][k]["semantic"]
    if overall != expected:
        raise ValueError("Companion retrieval analysis does not reproduce the frozen paired totals")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "companion-retrieval.json").write_text(json.dumps(groups, indent=2, sort_keys=True) + "\n")
    (OUTPUT / "companion-retrieval.md").write_text(report(groups))


if __name__ == "__main__":
    main()
