"""Estimate paired exact-link F1 differences on the frozen Cochrane ablation sample."""
import argparse
import json
from pathlib import Path

import numpy as np

from report_cochrane_ablation import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, POPULATIONS, load_cohort, read_cases, stratum
from report_cochrane_followups import EVIDENCE, FULL, case_results_path
from study_matcher.failure_analysis import _outcome
from study_matcher.io import sha256_file


def confusion(query, prediction):
    outcome = _outcome(query, prediction)
    existing = query["expected_decision"] == "match_existing"
    return (
        existing and outcome == "correct",
        outcome == "wrong_study_assignment" or (not existing and outcome != "correct"),
        existing and outcome != "correct",
    )


def f1(counts):
    tp, fp, fn = np.moveaxis(counts, -1, 0)
    return 2 * tp / (2 * tp + fp + fn)


def compare(queries, reference, reduced):
    groups = {key: [] for key in POPULATIONS}
    for row in queries:
        query_id = row["query_id"]
        expected = {
            "expected_decision": row["expected_decision"],
            "expected_study_id": row["source_study_id"] if row["expected_decision"] == "match_existing" else None,
        }
        pair = confusion(expected, reference[query_id]) + confusion(expected, reduced[query_id])
        groups[stratum(row)].append(pair)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    point = np.zeros(6)
    draws = np.zeros((BOOTSTRAP_REPLICATES, 6))
    for key, pairs in groups.items():
        patterns, counts = np.unique(pairs, axis=0, return_counts=True)
        weight = POPULATIONS[key] / len(pairs)
        sampled_counts = rng.multinomial(len(pairs), counts / len(pairs), size=BOOTSTRAP_REPLICATES)
        point += (counts @ patterns) * weight
        draws += (sampled_counts @ patterns) * weight
    reference_f1, reduced_f1 = f1(point[:3]), f1(point[3:])
    difference_draws = 100 * (f1(draws[:, :3]) - f1(draws[:, 3:]))
    return dict(reference_f1=float(reference_f1), reduced_f1=float(reduced_f1),
                reference_minus_reduced_pp=float(100 * (reference_f1 - reduced_f1)),
                paired_interval_95_pp=np.quantile(difference_draws, [.025, .975]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bm25-run", type=Path, required=True, help="Directory holding the finalized arm F receipts")
    parser.add_argument("--keyword-run", type=Path, help="Directory holding the finalized arm G receipts")
    args = parser.parse_args()
    cohort_path = EVIDENCE / "ablation_sample_v1.json"
    queries = load_cohort(cohort_path)["queries"]
    query_ids = {row["query_id"] for row in queries}
    paths = {"full": FULL}
    followups = {"F": args.bm25_run}
    if args.keyword_run:
        followups["G"] = args.keyword_run
    for arm in "CDABE" + "".join(followups):
        directory = followups.get(arm, EVIDENCE / f"thesis-ablation-v1-{arm}")
        state = json.loads((directory / "state.json").read_text())
        plan = json.loads((directory / "plan.json").read_text())
        if (state["status"], state["completed_cases"], plan["arm"], plan["cohort"]) != (
            "completed", len(query_ids), arm, sha256_file(cohort_path)
        ):
            raise ValueError(f"{arm} does not have a finalized matched-sample receipt")
        paths[arm] = case_results_path(directory)
    cases = {arm: read_cases(path, query_ids) for arm, path in paths.items()}
    output = dict(cohort_sha256=sha256_file(cohort_path), bootstrap_replicates=BOOTSTRAP_REPLICATES,
                  bootstrap_seed=BOOTSTRAP_SEED, input_sha256={key: sha256_file(path) for key, path in paths.items()})
    output["arms"] = {}
    for arm in cases:
        if arm == "full":
            continue
        reference = {"D": "C", "G": "E"}.get(arm, "full")
        output["arms"][arm] = dict(reference=reference, **compare(queries, cases[reference], cases[arm]))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
