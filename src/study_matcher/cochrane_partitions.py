"""Combine two completed Cochrane partitions using compact, verified case records."""

from collections import Counter, defaultdict
from datetime import datetime
import gzip
from heapq import merge
from itertools import zip_longest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .cochrane_full_run import MetricTotals, write_presentable_report
from .failure_analysis import _outcome
from .io import canonical_json, read_json, sha256_file, sha256_text, write_json


FULL_RUN_ID = "cochrane-mesh-full-c2-c7-v1"
PARTITION_SEED = "cochrane-full-two-part-v1"
MERGE_FILES = ("plan.json", "metrics.json", "case_metrics.jsonl.gz", "diagnostic_cases.jsonl.gz")


def cohort_fingerprint(ids):
    return sha256_text(canonical_json(sorted(ids)))


def seal_merge_inputs(directory):
    write_json(directory / "merge_receipt.json", {
        "schema": "cochrane-partition-merge-inputs-v1",
        "sha256": {name: sha256_file(directory / name) for name in MERGE_FILES},
    })


def load_partition(directory):
    receipt = read_json(directory / "merge_receipt.json")
    if receipt["schema"] != "cochrane-partition-merge-inputs-v1" or set(receipt["sha256"]) != set(MERGE_FILES):
        raise ValueError(f"Incomplete merge receipt in {directory}")
    for name, digest in receipt["sha256"].items():
        if sha256_file(directory / name) != digest:
            raise ValueError(f"Merge input checksum mismatch in {directory}: {name}")
    plan = read_json(directory / "plan.json")
    state = read_json(directory / "state.json")
    metrics = read_json(directory / "metrics.json")
    part = plan["partition"]["part"]
    count = plan["query_count"]
    if (
        state["status"] != "completed"
        or state["run_id"] != f"{FULL_RUN_ID}-part-{part}"
        or state["diagnosed_cases"] != count
        or state["completed_cases"] != count
        or metrics["cohort_count"] != count
        or metrics["partition"] != plan["partition"]
    ):
        raise ValueError(f"Partition is incomplete or its reports do not match in {directory}")
    return plan, state, metrics, receipt


def partition_rows(directory, expected_ids):
    paths = [directory / name for name in MERGE_FILES[2:]]
    with gzip.open(paths[0], "rt", encoding="utf-8") as cases, gzip.open(paths[1], "rt", encoding="utf-8") as diagnoses:
        for qid, case_line, diagnostic_line in zip_longest(sorted(expected_ids), cases, diagnoses):
            if None in (qid, case_line, diagnostic_line):
                raise ValueError(f"Missing or unexpected case records in {directory}")
            case = json.loads(case_line)
            diagnosis = json.loads(diagnostic_line)
            if case["query_id"] != qid or diagnosis["query_id"] != qid:
                raise ValueError(f"Case and diagnosis IDs diverged at {qid} in {directory}")
            if case["outcome"] != _outcome(case, case) or diagnosis["outcome"] != case["outcome"]:
                raise ValueError(f"Inconsistent outcome for {qid} in {directory}")
            yield qid, case, diagnosis


def aggregate_wire_usage(part_metrics):
    reports = [part["all_attempt_wire_usage"] for part in part_metrics]
    result = {key: sum(report[key] for report in reports) for key in (
        "wire_requests_started", "wire_responses", "responses_with_missing_usage",
        "requests_without_saved_response", "abandoned_capture_attempts",
    )}
    for key in ("status_counts", "known_token_totals"):
        counter = Counter()
        for report in reports:
            counter.update(report[key])
        result[key] = dict(counter)
    roles = defaultdict(Counter)
    for report in reports:
        for role, tokens in report["known_tokens_by_role"].items():
            roles[role].update(tokens)
    result["known_tokens_by_role"] = {role: dict(tokens) for role, tokens in roles.items()}
    result["usage_complete"] = all(report["usage_complete"] for report in reports)
    result["scope"] = "Physical model requests recorded across both partitions."
    return result


def merge_partitions(first, second, output, *, cohort_count=32403, bootstrap=10000):
    """Recompute full-cohort metrics without reading either partition archive."""
    directories = (Path(first), Path(second))
    output = Path(output)
    if output.resolve() in {directory.resolve() for directory in directories}:
        raise ValueError("Combined output must have its own directory")
    loaded = [load_partition(directory) for directory in directories]
    plans, states, part_metrics, receipts = zip(*loaded)
    protocol = lambda plan: {
        key: value for key, value in plan.items() if key not in {"query_ids", "query_count", "partition"}
    }
    if protocol(plans[0]) != protocol(plans[1]):
        raise ValueError("Partition frozen protocols differ")
    ids = [set(plan["query_ids"]) for plan in plans]
    fingerprint = cohort_fingerprint(ids[0] | ids[1])
    sizes = ((cohort_count + 1) // 2, cohort_count // 2)
    for part, plan, part_ids in zip((1, 2), plans, ids):
        if plan["partition"] != {
            "part": part, "seed": PARTITION_SEED, "cohort_count": cohort_count,
            "cohort_ids_sha256": fingerprint,
        } or len(plan["query_ids"]) != len(part_ids) or len(part_ids) != sizes[part - 1] or plan["query_count"] != len(part_ids):
            raise ValueError(f"Partition {part} does not match the frozen full cohort")
    if ids[0] & ids[1]:
        raise ValueError("Partition query IDs overlap")

    groups = defaultdict(MetricTotals)
    categories, failures, statuses, retrieval_statuses = Counter(), Counter(), Counter(), Counter()
    subtypes = defaultdict(Counter)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        records = merge(*(partition_rows(directory, part_ids) for directory, part_ids in zip(directories, ids)),
                        key=lambda record: record[0])
        studies = set()
        with gzip.open(stage / MERGE_FILES[2], "wt", encoding="utf-8") as cases, gzip.open(
            stage / MERGE_FILES[3], "wt", encoding="utf-8",
        ) as diagnoses:
            for _, case, diagnosis in records:
                study_id = case["source_study_id"]
                if study_id in studies:
                    raise ValueError(f"Duplicate source study {study_id}")
                studies.add(study_id)
                cases.write(canonical_json(case) + "\n")
                diagnoses.write(canonical_json(diagnosis) + "\n")
                status = diagnosis.get("status", "completed")
                statuses[status] += 1
                if "retrieval_audit_status" in diagnosis:
                    retrieval_statuses[diagnosis["retrieval_audit_status"]] += 1
                if diagnosis["outcome"] != "correct" and status != "unavailable_timeout":
                    category = diagnosis["primary_cause"]
                    failures[category] += 1
                    subtypes[category][diagnosis["subtype"]] += 1
                categories.update(case["category_ids"])
                names = [
                    "all", "label:" + case["expected_decision"],
                    f"query_pdf:{case['incoming_pdf_available']}",
                    f"prior_prepared:{case['prior_prepared_source']}",
                    *("category:" + category for category in case["category_ids"]),
                ]
                for name in names:
                    groups[name].add(case, case)

        active = sum(part["timing"]["cumulative_active_seconds"] for part in part_metrics)
        report = {
            "run_id": FULL_RUN_ID + "-combined",
            "cohort_count": cohort_count,
            "baseline_always_create_new_accuracy": groups["all"].counts["new_study_query_count"] / cohort_count,
            "groups": {name: group.summary(bootstrap=bootstrap) for name, group in sorted(groups.items())},
            "category_memberships": dict(categories),
            "failure_categories": dict(failures),
            "failure_subcategories": {category: dict(values) for category, values in subtypes.items()},
            "diagnostic_status_counts": dict(statuses),
            "retrieval_audit_status_counts": dict(retrieval_statuses),
            "retrieval_audit_policy": plans[0].get("retrieval_audit_policy"),
            "frozen_prompts": plans[0]["prompts"],
            "paid_model_cost_usd": sum(part["paid_model_cost_usd"] for part in part_metrics),
            "paid_embedding_calls": sum(part["paid_embedding_calls"] for part in part_metrics),
            "all_attempt_wire_usage": aggregate_wire_usage(part_metrics),
            "timing": {
                "cumulative_active_seconds": active,
                "history_complete": all(part["timing"]["history_complete"] for part in part_metrics),
                "parts": [part["timing"] for part in part_metrics],
            },
            "completed_partitions": [
                {"run_id": state["run_id"], "query_count": plan["query_count"],
                 "completed_utc": datetime.fromisoformat(state["completed_utc"]).isoformat(),
                 "input_sha256": receipt["sha256"]}
                for plan, state, receipt in zip(plans, states, receipts)
            ],
            "cohort_ids_sha256": fingerprint,
        }
        write_presentable_report(stage, report)
        write_json(stage / "metrics.json", report)
        for name in (*MERGE_FILES[2:], "report.md", "report.html", "metrics.json"):
            (stage / name).replace(output / name)
    return report
