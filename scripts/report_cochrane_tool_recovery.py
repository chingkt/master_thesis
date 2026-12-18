"""Recompute paired outcomes after the targeted strict-tool reruns."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from report_cochrane_ablation import BOOTSTRAP_SEED, POPULATIONS, effects, linkage_metrics, read_cases, stratum
from report_cochrane_followups import EVIDENCE, FULL
from study_matcher.failure_analysis import _outcome
from study_matcher.io import read_json


def report(recovery_root):
    cohort = read_json(EVIDENCE / "ablation_sample_v1.json")["queries"]
    ids = {row["query_id"] for row in cohort}
    originals = {
        "gemma": read_cases(FULL, ids),
        "luna": read_cases(EVIDENCE.parent / "cochrane-luna-model-swap-v1/case_results.jsonl", ids),
    }
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    summary = {}
    revised = {}
    for arm, original in originals.items():
        folder = recovery_root / f"cochrane-tool-recovery-{arm}-v1"
        planned = set(read_json(folder / "plan.json")["query_ids"])
        rerun = read_cases(folder / "case_results.jsonl")
        if not planned <= ids or rerun.keys() != planned:
            raise ValueError(f"{arm} targeted rerun is incomplete or does not match the cohort")
        summary[arm] = {"affected_size": len(planned), "all_cases": len(ids),
                        "billed_usd": sum(row["usage"].get("billed_usd", 0) for row in rerun.values()),
                        "malformed_calls": sum(row["wire"].get("malformed_calls", 0) for row in rerun.values())}
        groups = {key: [] for key in POPULATIONS}
        split = {True: Counter(), False: Counter()}
        revised[arm] = {}
        for case in cohort:
            key = case["query_id"]
            expected = {"expected_decision": case["expected_decision"], "expected_study_id": case["source_study_id"]}
            before = _outcome(expected, original[key])
            after = _outcome(expected, rerun.get(key, original[key]))
            revised[arm][key] = after
            groups[stratum(case)].append(({"outcome": before}, {"outcome": after}))
            split[key in planned][f"{before} -> {after}"] += 1
        summary[arm].update(affected_outcomes=dict(split[True]), remaining_outcomes=dict(split[False]),
                            weighted_accuracy=effects(list(groups.items()), rng),
                            original_linkage=linkage_metrics(list(groups.items()), 0),
                            targeted_rerun_linkage=linkage_metrics(list(groups.items()), 1))
    groups = {key: [] for key in POPULATIONS}
    for case in cohort:
        key = case["query_id"]
        groups[stratum(case)].append(tuple({"outcome": revised[arm][key]} for arm in ("gemma", "luna")))
    summary["paired_revised_accuracy"] = effects(list(groups.items()), rng)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recovery_root", type=Path)
    print(json.dumps(report(parser.parse_args().recovery_root), indent=2))
