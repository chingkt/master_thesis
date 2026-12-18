"""Score finished Cochrane follow-up arms from finalized VM receipts."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from report_cochrane_ablation import (
    BOOTSTRAP_SEED, POPULATIONS, capture, effects, linkage_metrics, load_cohort, read_cases, stratum,
)
from run_thesis_comparisons import ROOT
from study_matcher.failure_analysis import _outcome, normalize_trace
from study_matcher.io import sha256_file

EVIDENCE = ROOT / "thesis/evidence/cochrane-rq2-ablation-v1"
FULL = ROOT / "thesis/cochrane-mesh-full-c2-c7-v1-combined/case_metrics.jsonl.gz"
BASELINE = EVIDENCE / "rq1/predictions.jsonl.gz"
ARMS = {
    "F": ("Complete agent", FULL),
    "G": ("No-vector agent", EVIDENCE / "thesis-ablation-v1-E/case_results.jsonl"),
    "H": ("Frozen cosine rule", BASELINE),
}


def case_results_path(directory):
    plain = directory / "case_results.jsonl"
    return plain if plain.exists() else plain.with_suffix(".jsonl.gz")


def score(arm, directory, cohort, include_disclosure=False):
    name, reference_path = ARMS[arm]
    cases = cohort["queries"]
    ids = {row["query_id"] for row in cases}
    state = json.loads((directory / "state.json").read_text())
    plan = json.loads((directory / "plan.json").read_text())
    if (state["status"], state["completed_cases"], plan["arm"], plan["cohort"]) != (
        "completed", len(ids), arm, sha256_file(EVIDENCE / "ablation_sample_v1.json")
    ):
        raise ValueError(f"{arm} does not have a finalized matched-sample receipt")
    if arm == "H" and plan["rankings"] != sha256_file(BASELINE):
        raise ValueError("Fixed candidates do not match the baseline archive")
    reference = read_cases(reference_path, ids)
    after = read_cases(case_results_path(directory), ids)
    groups = {key: [] for key in POPULATIONS}
    by_availability = {key: [] for key in POPULATIONS if key[0] == "match_existing"}
    route_counts = Counter()
    reference_disclosure = {}
    if include_disclosure and arm == "F":
        diagnostics = read_cases(FULL.with_name("diagnostic_cases.jsonl.gz"), ids)
        reference_disclosure = {key: row["evidence"]["target_disclosed"] for key, row in diagnostics.items()}
    if include_disclosure and arm == "G":
        path = EVIDENCE / "trace-projections/thesis-ablation-v1-E-trace-projection.json"
        reference_disclosure = {key: row["target_disclosed"] for key, row in json.loads(path.read_text())["rows"].items()}
    fingerprint = sha256_file(directory / "plan.json")
    for row in cases:
        key = row["query_id"]
        before, reduced = reference[key], after[key]
        target = row["source_study_id"] if row["expected_decision"] == "match_existing" else None
        expected = dict(expected_decision=row["expected_decision"], expected_study_id=target)
        pair = tuple({"outcome": _outcome(expected, result)} for result in (before, reduced))
        if target and reference_disclosure:
            trace = capture(directory, fingerprint, key)
            fields = ("status", "decision", "tool_usage")
            if trace is None or any(trace[field] != reduced[field] for field in fields):
                raise ValueError(f"{arm} trace does not match the finalized result for {key}")
            pair[0]["disclosed"] = reference_disclosure[key]
            pair[1]["disclosed"] = normalize_trace(trace, expected_study_id=target)["target_disclosed"]
        groups[stratum(row)].append(pair)
        route_counts.update(reduced["tool_usage"]["search_route_calls"])
        if arm == "H":
            candidates = {hit[0] for hit in before["ranks"].values()}
            picked = (reduced.get("decision") or {}).get("matched_study_id")
            if picked is not None and picked not in candidates:
                raise ValueError(f"Fixed-candidate verifier selected a study outside its list at {key}")
            if target and target in candidates:
                by_availability[stratum(row)].append(pair)
    if {route for route, count in route_counts.items() if count} - set(plan["routes"]):
        raise ValueError(f"{arm} called a disabled route")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    subsets = {"overall": list(groups.items())}
    subsets.update({decision: [(key, pairs) for key, pairs in groups.items() if key[0] == decision]
                    for decision in ("match_existing", "create_new")})
    report = {
        "reference": name,
        "effects": {name: effects(group, rng) for name, group in subsets.items()},
        "exact_linkage": {"reference": linkage_metrics(subsets["overall"], 0),
                          "arm": linkage_metrics(subsets["overall"], 1)},
        "completed_decisions": sum(row["status"] == "completed" for row in after.values()),
        "route_calls": dict(route_counts),
    }
    if reference_disclosure:
        report["target_disclosure"] = effects(subsets["match_existing"], rng, field="disclosed", success=True)
    if arm == "H":
        weighted = [Counter(), Counter()]
        for key, pairs in by_availability.items():
            weight = POPULATIONS[key] / len(groups[key])
            for pair in pairs:
                for counts, outcome in zip(weighted, pair, strict=True):
                    counts[outcome["outcome"]] += weight
        report["exact_linkage_when_target_in_fixed_list"] = {
            label: counts["correct"] / counts.total() for label, counts in zip(("reference", "arm"), weighted)
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--arms", choices=list(ARMS), nargs="+", required=True)
    parser.add_argument("--with-disclosure", action="store_true", help="Read archived F/G per-query traces")
    args = parser.parse_args()
    cohort = load_cohort(EVIDENCE / "ablation_sample_v1.json")
    output = {arm: score(arm, args.runs / f"thesis-ablation-v1-{arm}", cohort, args.with_disclosure) for arm in args.arms}
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
