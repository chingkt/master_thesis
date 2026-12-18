"""Report paired exact linkage and retrieval coverage for the full Cochrane run."""
import argparse
from pathlib import Path

import numpy as np

from run_thesis_comparisons import indexed, records
from study_matcher.io import read_json, write_json, write_text


def analyze(agent, baseline, traces):
    if not agent or agent.keys() != baseline.keys() or agent.keys() != traces.keys():
        raise ValueError("Agent, baseline and trace query sets differ")
    n = len(agent)
    changes = {-1: 0, 0: 0, 1: 0}
    agent_correct = baseline_correct = existing = 0
    retrieval = {k: {"agent": 0, "semantic": 0} for k in (1, 5, 10)}
    for key, case in agent.items():
        prediction = baseline[key]
        trace = traces[key]
        if trace["query_publication_id"] != case["query_publication_id"]:
            raise ValueError(f"Trace and reference publication differ for {key}")
        target = case["expected_study_id"]
        wanted = case["expected_decision"]
        decision = prediction.get("decision") or {}
        correct = (prediction["status"] == "completed" and decision.get("decision") == wanted
                   and decision.get("matched_study_id") == target)
        observed = case["outcome"] == "correct"
        agent_correct += observed
        baseline_correct += correct
        changes[int(observed) - int(correct)] += 1
        if wanted == "match_existing":
            existing += 1
            position = trace["target_disclosure_position"]
            ranks = prediction.get("ranks") or {}
            for k, counts in retrieval.items():
                counts["agent"] += position is not None and position <= k
                counts["semantic"] += any(int(rank) <= k and hit[0] == target for rank, hit in ranks.items())
    return dict(queries=n, agent_correct=agent_correct, baseline_correct=baseline_correct,
                agent_accuracy=agent_correct/n, baseline_accuracy=baseline_correct/n,
                **paired_accuracy(changes), existing_queries=existing, retrieval_hits=retrieval)


def paired_accuracy(changes):
    # Sampling the three paired outcome differences is equivalent to resampling the study IDs.
    n = sum(changes.values())
    rng = np.random.default_rng(20261125)
    samples = rng.multinomial(n, [changes[d]/n for d in (-1, 0, 1)], size=10000)
    interval = np.percentile((samples[:, 2] - samples[:, 0]) / n, [2.5, 97.5]).tolist()
    return dict(fixed=changes[1], regressed=changes[-1], difference=(changes[1]-changes[-1])/n,
                paired_study_bootstrap_95=interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agent_dir", type=Path)
    parser.add_argument("baseline_dir", type=Path)
    parser.add_argument("extracted", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    agent = indexed(records(args.agent_dir / "case_metrics.jsonl.gz"))
    baseline = indexed(records(args.baseline_dir / "predictions.jsonl"))
    traces = indexed(records(args.extracted))
    result = analyze(agent, baseline, traces)
    if result["queries"] != 32403 or result["existing_queries"] != 7771:
        raise ValueError("Expected the frozen full Cochrane cohort")
    metrics = read_json(args.baseline_dir / "metrics.json")
    if result["baseline_accuracy"] != metrics["exact_outcome_accuracy"]:
        raise ValueError("Baseline scoring mismatch")
    result["threshold"] = read_json(args.baseline_dir / "plan.json")["threshold"]
    result["baseline_metrics"] = metrics
    low, high = result["paired_study_bootstrap_95"]
    lines = [
        "# Paired Cochrane semantic baseline",
        "",
        f"Both systems were scored on all {result['queries']:,} frozen Cochrane queries. "
        f"The semantic baseline links the top study at cosine similarity ≥ {result['threshold']} "
        "and otherwise creates a new study after a successful search. The threshold was selected on Alessandro.",
        "",
        "| Exact assignment measure | Result |",
        "|---|---:|",
        f"| Frozen agent | {result['agent_correct']:,} ({result['agent_accuracy']:.2%}) |",
        f"| Semantic baseline | {result['baseline_correct']:,} ({result['baseline_accuracy']:.2%}) |",
        f"| Agent minus baseline | {100*result['difference']:+.2f} pp |",
        f"| Paired 95% study-bootstrap interval | {100*low:+.2f} to {100*high:+.2f} pp |",
        f"| Baseline errors fixed by the agent | {result['fixed']:,} |",
        f"| Baseline successes lost by the agent | {result['regressed']:,} |",
        "",
        "The interval describes sensitivity to study composition. Execution failures remain in the denominator.",
        "",
        f"## Reference study found among the first candidates ({result['existing_queries']:,} existing queries)",
        "",
        "| Depth | Agent disclosure | Semantic baseline |",
        "|---|---:|---:|",
    ]
    n = result["existing_queries"]
    for k, row in result["retrieval_hits"].items():
        lines.append(f"| {k} | {row['agent']:,} ({row['agent']/n:.2%}) | {row['semantic']:,} ({row['semantic']/n:.2%}) |")
    lines += ["", "Agentic retrieval uses the first appearance of each study in the agent’s saved search responses."]
    write_json(args.output / "metrics.json", result)
    write_text(args.output / "report.md", "\n".join(lines)+"\n")
    print(args.output / "report.md")


if __name__ == "__main__":
    main()
