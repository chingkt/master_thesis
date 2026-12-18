"""Reconcile Luna billing and score the paired 2,000-query comparison with Gemma."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from report_cochrane_ablation import BOOTSTRAP_SEED, POPULATIONS, effects, linkage_metrics, load_cohort, read_cases, stratum
from report_cochrane_followups import EVIDENCE, FULL, case_results_path
from study_matcher.failure_analysis import _outcome
from study_matcher.io import read_json, sha256_file

USD_PER_EUR = 1.0846


def report(directory):
    cohort_path = EVIDENCE / "ablation_sample_v1.json"
    cohort = load_cohort(cohort_path)
    cases = cohort["queries"]
    plan = read_json(directory / "plan.json")
    state = read_json(directory / "state.json")
    if (plan["cohort_sha256"] != sha256_file(cohort_path)
            or plan["model"] != "openai/gpt-6-luna"
            or plan["reasoning"] != {"enabled": False}
            or state["status"] != "completed"
            or state["completed_cases"] != len(cases)):
        raise ValueError("Expected finalized receipts for the matched reasoning-disabled Luna arm")
    ids = {row["query_id"] for row in cases}
    gemma = read_cases(FULL, ids)
    luna = read_cases(case_results_path(directory), ids)
    groups = {key: [] for key in POPULATIONS}
    usage = Counter()
    providers = Counter()
    for row in cases:
        key = row["query_id"]
        target = row["source_study_id"] if row["expected_decision"] == "match_existing" else None
        expected = dict(expected_decision=row["expected_decision"], expected_study_id=target)
        groups[stratum(row)].append(tuple({"outcome": _outcome(expected, result)}
                                         for result in (gemma[key], luna[key])))
        usage.update(luna[key]["usage"])
        providers.update(luna[key]["providers"])
    if abs(usage["billed_usd"] - state["usage"]["billed_usd"]) > 1e-8 or providers != state["providers"]:
        raise ValueError("Billed usage does not reconcile with the finalized VM state")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    subsets = {"overall": list(groups.items())}
    subsets.update({decision: [(key, pairs) for key, pairs in groups.items() if key[0] == decision]
                    for decision in ("match_existing", "create_new")})
    return {
        "cases": len(cases),
        "version": plan["model"],
        "billed_usd": usage["billed_usd"],
        "estimated_eur_at_pilot_rate": usage["billed_usd"] / USD_PER_EUR,
        "pilot_estimate_usd": plan["benchmark_cost_usd"],
        "difference_from_pilot_usd": usage["billed_usd"] - plan["benchmark_cost_usd"],
        "usage": dict(usage),
        "providers": dict(providers),
        "completed_decisions": sum(row["status"] == "completed" for row in luna.values()),
        "exact_linkage": {"gemma": linkage_metrics(subsets["overall"], 0),
                          "luna": linkage_metrics(subsets["overall"], 1)},
        "paired_accuracy_effects": {name: effects(group, rng) for name, group in subsets.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    print(json.dumps(report(parser.parse_args().receipts), indent=2))
