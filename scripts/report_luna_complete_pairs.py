"""Reproduce the thesis model comparison from archived decisions, without API calls."""
from collections import Counter
import json

import numpy as np

from report_cochrane_ablation import (
    BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, POPULATIONS, effects, linkage_metrics,
    load_cohort, read_cases, stratum,
)
from report_cochrane_followups import EVIDENCE, FULL
from study_matcher.failure_analysis import _outcome
from study_matcher.io import read_json


def paired_linkage_intervals(groups, rng):
    """Bootstrap weighted linkage-score differences, keeping predictions paired."""
    weighted_counts = np.zeros((BOOTSTRAP_REPLICATES, 2, 3))
    for key, pairs in groups:
        joint_outcomes = Counter(tuple(row["outcome"] for row in pair) for pair in pairs)
        draws = rng.multinomial(
            len(pairs), np.array(list(joint_outcomes.values())) / len(pairs),
            size=BOOTSTRAP_REPLICATES,
        )
        weight = POPULATIONS[key] / len(pairs)
        existing = key[0] == "match_existing"
        for column, pair in enumerate(joint_outcomes):
            for side, outcome in enumerate(pair):
                correct = outcome == "correct"
                if existing and correct:
                    weighted_counts[:, side, 0] += weight * draws[:, column]
                if (existing and outcome == "wrong_study_assignment") or (not existing and not correct):
                    weighted_counts[:, side, 1] += weight * draws[:, column]
                if existing and not correct:
                    weighted_counts[:, side, 2] += weight * draws[:, column]

    tp, fp, fn = weighted_counts.transpose(2, 0, 1)
    scores = {
        "linkage_precision": tp / (tp + fp),
        "linkage_recall": tp / (tp + fn),
        "linkage_f1": 2 * tp / (2 * tp + fp + fn),
    }
    return {
        metric: np.percentile(100 * (values[:, 0] - values[:, 1]), [2.5, 97.5]).tolist()
        for metric, values in scores.items()
    }


def report():
    sample = load_cohort(EVIDENCE / "ablation_sample_v1.json")["queries"]
    ids = {q["query_id"] for q in sample}
    gemma = read_cases(FULL, ids)
    luna = read_cases(EVIDENCE.parent / "cochrane-luna-model-swap-v1/case_results.jsonl", ids)
    folder = EVIDENCE.parent / "cochrane-luna-tool-recovery-v1"
    planned = set(read_json(folder / "plan.json")["query_ids"])
    if len(planned) != 320 or not planned <= ids:
        raise ValueError("Unexpected rerun cohort")
    rerun = read_cases(folder / "case_results.jsonl", planned)
    wire = Counter()
    for row in rerun.values():
        wire.update(row["wire"])
    if wire["tool_requests"] != 5750 or wire["non_strict_tool_requests"] or wire["malformed_calls"]:
        raise ValueError("Check rerun tool failures")
    luna.update(rerun)
    groups = {key: [] for key in POPULATIONS}
    excluded = Counter()
    retained = Counter()
    for q in sample:
        i = q["query_id"]
        target = dict(expected_decision=q["expected_decision"], expected_study_id=q["source_study_id"])
        pair = tuple({"outcome": _outcome(target, model[i])} for model in (gemma, luna))
        failed = [name for name, result in zip(("gemma", "luna"), pair)
                  if result["outcome"] == "execution_failure"]
        if failed:
            excluded["+".join(failed)] += 1
            continue
        retained["rerun" if i in planned else "original"] += 1
        groups[stratum(q)].append(pair)
    paired = list(groups.items())
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    result = {"rerun_diagnostics": wire, "excluded": excluded, "retained_luna": retained,
              "strata": {str(k): len(v) for k, v in paired},
              "gemma_minus_luna": effects(paired, rng),
              "correct_new": effects([(k, v) for k,v in paired if k[0] == "create_new"], rng)}
    for side, model in enumerate(("gemma", "luna")):
        result[model] = linkage_metrics(paired, side)
        result[model]["raw_counts"] = Counter(p[side]["outcome"] for _, rows in paired for p in rows)
    result["paired_linkage_differences"] = {
        metric: {
            "gemma_minus_luna_percentage_points": 100 * (result["gemma"][metric] - result["luna"][metric]),
            "interval_95_percentage_points": interval,
        }
        for metric, interval in paired_linkage_intervals(paired, rng).items()
    }
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
