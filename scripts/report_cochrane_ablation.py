"""Report frozen, matched Cochrane component ablations from saved artifacts."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from study_matcher.execution_capture import replay_completed_case
from study_matcher.failure_analysis import _outcome, normalize_trace
from study_matcher.io import canonical_json, read_json, sha256_file, sha256_text, write_json

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/study_matcher"
REFERENCE = ROOT / "thesis/cochrane-mesh-full-c2-c7-v1-combined"
CONTRASTS = {
    "C": ("full", "PDF access disabled"),
    "D": ("C", "Comparison subagent disabled with PDFs off"),
    "A": ("full", "Clinical-aspect searches disabled"),
    "B": ("full", "General semantic search disabled"),
    "E": ("full", "All five vector-search routes disabled (exploratory)"),
}
ORIGINAL_ARMS = "CDAB"
SEARCH_ARMS = "ABE"
POPULATIONS = {
    ("match_existing", True): 926,
    ("match_existing", False): 6845,
    ("create_new", True): 1970,
    ("create_new", False): 22662,
}
ALL_ROUTES = {"dense", "lexical", "identifier", "aspect_participants",
              "aspect_intervention", "aspect_condition", "aspect_outcome"}
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20261204


def read_cases(path, selected=None):
    opener = gzip.open if path.suffix == ".gz" else open
    rows = {}
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = row["query_id"]
            if selected is not None and key not in selected:
                continue
            if key in rows:
                raise ValueError(f"{path}: duplicate query {key}")
            rows[key] = row
    if selected is not None and rows.keys() != selected:
        raise ValueError(f"{path}: missing frozen queries")
    return rows


def stratum(row):
    return row["expected_decision"], row["incoming_pdf"]


def load_cohort(path):
    cohort = read_json(path)
    cases = cohort["queries"]
    expected = Counter({key: 500 for key in POPULATIONS})
    if (
        cohort["schema"] != "cochrane-matched-ablation-sample-v1"
        or cohort["query_count"] != 2000
        or cohort["full_reference_query_count"] != sum(POPULATIONS.values())
        or len({row["query_id"] for row in cases}) != 2000
        or len({row["source_study_id"] for row in cases}) != 2000
        or Counter(map(stratum, cases)) != expected
        or {stratum(row): row["population"] for row in cohort["strata"]} != POPULATIONS
        or any(row["population_weight"] != POPULATIONS[stratum(row)] / 500 for row in cases)
    ):
        raise ValueError("Frozen cohort does not match the prespecified four-stratum design")
    return cohort


def capture(directory, fingerprint, query_id):
    return replay_completed_case(
        directory, {"query_id": query_id, "run_id": directory.name, "plan": fingerprint},
    )


def pdf_evidence_count(result):
    return sum(
        event["details"].get("tool") == "read_full_text_evidence"
        and event["details"].get("result", {}).get("status") == "evidence_found"
        for event in result["provenance"]["events"]
        if event["event_type"] == "tool_execution"
    )


def replay_reference(directory, plan, frozen):
    return replay_completed_case(directory, {
        "run_id": directory.name,
        "query_id": frozen["query_id"],
        "query_publication_id": frozen["query_publication_id"],
        "config_hash": plan["config_hash"],
        "manager_sha256": plan["prompts"]["main"],
        "comparison_sha256": plan["prompts"]["comparison"],
    })


def result_signature(row):
    return sha256_text(canonical_json({field: row[field] for field in ("status", "decision", "tool_usage")}))


def project_run(directory, cohort, output, cohort_sha256):
    path = directory / "plan.json"
    plan = read_json(path)
    fingerprint = sha256_file(path)
    state = read_json(directory / "state.json")
    if state["status"] != "completed":
        raise ValueError(f"{directory.name}: projection requires a completed run")
    arm = plan.get("arm", "full")
    if arm not in ("full", "A", "B", "E"):
        raise ValueError("Trace projections support the full reference and arms A, B and E")
    if arm != "full" and plan["cohort"] != cohort_sha256:
        raise ValueError(f"{directory.name}: frozen cohort fingerprint differs")
    queries = cohort["queries"]
    if arm == "full":
        ids = set(plan["query_ids"])
        queries = [row for row in queries if row["query_id"] in ids]
    rows = {}
    for frozen in queries:
        key = frozen["query_id"]
        result = (replay_reference(directory, plan, frozen) if arm == "full"
                  else capture(directory, fingerprint, key))
        if result is None:
            raise ValueError(f"{directory.name}: missing capture for {key}")
        row = rows[key] = {"result_sha256": result_signature(result), "pdf_evidence_reads": pdf_evidence_count(result)}
        if arm in SEARCH_ARMS and frozen["expected_decision"] == "match_existing":
            row["target_disclosed"] = normalize_trace(
                result, expected_study_id=frozen["source_study_id"],
            )["target_disclosed"]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f"{directory.name}-trace-projection.json", {
        "schema": "cochrane-rq2-trace-projection-v1",
        "cohort_sha256": cohort_sha256,
        "plan_sha256": fingerprint,
        "source_plan_index_sha256": (
            next(digest for name, digest in plan["source_hashes"].items() if Path(name).name == "index_manifest.json")
            if arm == "full" else plan["index"]
        ),
        "source_plan_model": plan["task_model"]["model"] if arm == "full" else plan["model"],
        "arm": arm, "rows": rows,
    })


def load_projections(paths, cohort_sha256):
    evidence = {}
    for path in paths:
        projection = read_json(path)
        if (projection["schema"] != "cochrane-rq2-trace-projection-v1"
                or projection["cohort_sha256"] != cohort_sha256):
            raise ValueError(f"Trace projection does not match the cohort at {path}")
        rows = evidence.setdefault(projection["arm"], {})
        for key, row in projection["rows"].items():
            if key in rows:
                raise ValueError(f"Multiple trace projections for {path.name}, {key}")
            rows[key] = (projection, row)
    return evidence


def verify_projection(projected, row, plan=None):
    projection, evidence = projected
    if evidence["result_sha256"] != result_signature(row):
        raise ValueError(f"Projection differs from finalized output at {row['query_id']}")
    if plan is not None and projection["plan_sha256"] != plan:
        raise ValueError(f"Projection plan differs at {row['query_id']}")
    reads = evidence["pdf_evidence_reads"]
    if type(reads) is not int or not 0 <= reads <= row["tool_usage"]["full_text_calls"]:
        raise ValueError(f"Projected successful PDF reads exceed recorded attempts at {row['query_id']}")
    if "target_disclosed" in evidence and type(evidence["target_disclosed"]) is not bool:
        raise ValueError(f"Invalid target disclosure at {row['query_id']}")
    return evidence


def load_reference(directory, cohort, raw_dirs, projected):
    keys = {row["query_id"] for row in cohort["queries"]}
    cases = read_cases(directory / "case_metrics.jsonl.gz", keys)
    diagnostics = read_cases(directory / "diagnostic_cases.jsonl.gz", keys)
    raw_sources = {}
    for raw_dir in raw_dirs:
        path = raw_dir / "plan.json"
        plan = read_json(path)
        for key in keys.intersection(plan["query_ids"]):
            if key in raw_sources:
                raise ValueError(f"Multiple full reference partitions claim {key}")
            raw_sources[key] = raw_dir, plan
    for frozen in cohort["queries"]:
        key = frozen["query_id"]
        row = cases[key]
        diagnostic = diagnostics[key]
        if (row["source_study_id"] != frozen["source_study_id"]
                or row["query_publication_id"] != frozen["query_publication_id"]
                or row["expected_decision"] != frozen["expected_decision"]
                or row["incoming_pdf_available"] != frozen["incoming_pdf"]
                or diagnostic["expected_study_id"] != row["expected_study_id"]
                or diagnostic["outcome"] != _outcome(row, row)):
            raise ValueError(f"Full reference does not match the frozen cohort at {key}")
        row["target_disclosed"] = diagnostic["evidence"]["target_disclosed"]
        row["pdf_evidence_reads"] = 0 if row["tool_usage"]["full_text_calls"] == 0 else None
        if key in raw_sources and row["pdf_evidence_reads"] is None:
            raw_dir, plan = raw_sources[key]
            result = replay_reference(raw_dir, plan, frozen)
            if result is None or any(result[field] != row[field] for field in ("status", "decision", "tool_usage")):
                raise ValueError(f"Full reference capture does not match compact output at {key}")
            row["pdf_evidence_reads"] = pdf_evidence_count(result)
        if key in projected:
            row["pdf_evidence_reads"] = verify_projection(projected[key], row)["pdf_evidence_reads"]
        if frozen["expected_decision"] == "match_existing" and frozen["source_study_id"] != row["expected_study_id"]:
            raise ValueError(f"Frozen source study differs from full reference gold at {key}")
    return cases


def load_arm(directory, arm, cohort_path, cohort, reference, projected):
    state_path = directory / "state.json"
    if not state_path.exists():
        raise ValueError(f"Arm {arm}: no run state at {state_path}")
    state = read_json(state_path)
    if state["status"] != "completed" or state["completed_cases"] != len(reference):
        raise ValueError(f"Arm {arm}: {state['status']}, {state['completed_cases']}/{len(reference)} cases")
    plan_path = directory / "plan.json"
    plan = read_json(plan_path)
    fingerprint = sha256_file(plan_path)
    routes = {
        "A": {"dense", "lexical", "identifier"},
        "B": ALL_ROUTES - {"dense"},
        "C": ALL_ROUTES,
        "D": ALL_ROUTES,
        "E": {"lexical", "identifier"},
    }
    sources = {Path(key).name: digest for key, digest in cohort["source_hashes"].items()}
    if (plan["arm"] != arm or plan["cohort"] != sha256_file(cohort_path)
            or plan["queries"] != sources["benchmark_queries.jsonl"]
            or plan["index"] != sources["index_manifest.json"]
            or set(plan["routes"]) != routes[arm]
            or plan["comparison"] != (arm != "D") or plan["pdf"] != (arm in SEARCH_ARMS)):
        raise ValueError(f"Arm {arm}: run plan differs from frozen intervention")
    case_path = directory / "case_results.jsonl"
    if not case_path.is_file():
        case_path = case_path.with_suffix(".jsonl.gz")
    cases = read_cases(case_path)
    if list(cases) != [row["query_id"] for row in cohort["queries"]]:
        raise ValueError(f"Arm {arm}: outputs differ from frozen query IDs or order")
    for key, row in cases.items():
        if arm == "E":
            usage = row["tool_usage"]
            observed = usage["search_route_calls"]
            if (any(count for route, count in observed.items() if route not in routes[arm])
                    or sum(observed.values()) != usage["search_calls"]):
                raise ValueError(f"Arm E: search route audit failed at {key}")
        row["token_accounting"] = row["measurement"]["token_accounting"]
        row["target_disclosed"] = None
        row["pdf_evidence_reads"] = 0 if row["tool_usage"]["full_text_calls"] == 0 else None
        needs_disclosure = arm in SEARCH_ARMS and reference[key]["expected_decision"] == "match_existing"
        if key in projected:
            trace = verify_projection(projected[key], row, fingerprint)
            row["pdf_evidence_reads"] = trace["pdf_evidence_reads"]
            if needs_disclosure:
                row["target_disclosed"] = trace["target_disclosed"]
        elif needs_disclosure:
            result = capture(directory, fingerprint, key)
            if result is None or any(result[field] != row[field] for field in ("status", "decision", "tool_usage")):
                raise ValueError(f"Arm {arm}: capture does not match finalized output at {key}")
            row["target_disclosed"] = normalize_trace(
                result, expected_study_id=reference[key]["expected_study_id"],
            )["target_disclosed"]
    return cases, plan, {
        "plan": fingerprint,
        "state": sha256_file(state_path),
        "case_results": sha256_file(case_path),
    }


def means(groups, field, side):
    population = sum(POPULATIONS[key] for key, _ in groups)
    return sum(
        POPULATIONS[key] * sum(pair[side][field] for pair in pairs) / len(pairs)
        for key, pairs in groups
    ) / population


def measure(row, expected):
    tools = row["tool_usage"]
    accounting = row["token_accounting"]
    routes = tools.get("search_route_calls", {})
    return {
        "outcome": _outcome(expected, row),
        "complete": row["status"] == "completed",
        "target_disclosed": row["target_disclosed"],
        "logical_model_calls": sum(role["calls_observed"] for role in accounting["roles"].values()),
        "comparison_calls": tools["comparison_agent_calls"],
        "search_calls": tools["search_calls"],
        "route_calls": routes,
        "general_semantic_search_used": routes.get("dense", 0) > 0,
        "clinical_aspect_search_used": any(
            count > 0 for route, count in routes.items() if route.startswith("aspect_")
        ),
        "pdf_calls": tools["full_text_calls"],
        "known_tokens": row["token_usage"]["total_tokens"],
        "token_usage_complete": accounting["usage_complete"],
        "latency_seconds": row["latency_seconds"],
        "pdf_evidence_reads": row["pdf_evidence_reads"],
    }


def linkage_metrics(groups, side):
    confusion = Counter()
    for key, pairs in groups:
        counts = Counter(pair[side]["outcome"] for pair in pairs)
        weight = POPULATIONS[key] / len(pairs)
        if key[0] == "match_existing":
            confusion["true_positive"] += weight * counts["correct"]
            confusion["false_positive"] += weight * counts["wrong_study_assignment"]
            confusion["false_negative"] += weight * (len(pairs) - counts["correct"])
        else:
            confusion["true_negative"] += weight * counts["correct"]
            confusion["false_positive"] += weight * (len(pairs) - counts["correct"])

    true_positive = confusion["true_positive"]
    false_positive = confusion["false_positive"]
    false_negative = confusion["false_negative"]
    return {
        "weighted_linkage_confusion": dict(confusion),
        "linkage_precision": true_positive / (true_positive + false_positive)
        if true_positive else 0.0,
        "linkage_recall": true_positive / (true_positive + false_negative)
        if true_positive else 0.0,
        "linkage_f1": 2 * true_positive / (2 * true_positive + false_positive + false_negative)
        if true_positive else 0.0,
    }


def effects(groups, rng, *, field="outcome", success="correct"):
    """Multinomial counts exactly reproduce resampling paired scores within strata."""
    population = sum(POPULATIONS[key] for key, _ in groups)
    distribution = np.zeros(BOOTSTRAP_REPLICATES)
    fixes = regressions = 0
    reference_accuracy = variant_accuracy = 0.0
    for key, pairs in groups:
        changes = Counter()
        for reference, variant in pairs:
            before = reference[field] == success
            after = variant[field] == success
            changes[after - before] += 1
            reference_accuracy += before * POPULATIONS[key] / len(pairs) / population
            variant_accuracy += after * POPULATIONS[key] / len(pairs) / population
        counts = rng.multinomial(
            len(pairs), [changes[difference] / len(pairs) for difference in (-1, 0, 1)],
            size=BOOTSTRAP_REPLICATES,
        )
        distribution += (counts[:, 0] - counts[:, 2]) / len(pairs) * POPULATIONS[key] / population
        fixes += changes[1]
        regressions += changes[-1]
    return {
        "queries": sum(len(pairs) for _, pairs in groups),
        "population": population,
        "reference_accuracy": reference_accuracy,
        "arm_accuracy": variant_accuracy,
        "reference_minus_arm_percentage_points": 100 * (reference_accuracy - variant_accuracy),
        "interval_95_percentage_points": (100 * np.quantile(distribution, [0.025, 0.975])).tolist(),
        "fixes": fixes,
        "regressions": regressions,
    }


def compare(cohort, full, before, after, arm):
    grouped = {key: [] for key in POPULATIONS}
    for query in cohort["queries"]:
        key = query["query_id"]
        grouped[stratum(query)].append((measure(before[key], full[key]), measure(after[key], full[key])))
    overall = list(grouped.items())
    existing = [(key, pairs) for key, pairs in overall if key[0] == "match_existing"]
    new = [(key, pairs) for key, pairs in overall if key[0] == "create_new"]
    mapped = [(key, pairs) for key, pairs in overall if key[1]]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    subsets = {"overall": overall, "existing": existing, "new": new}
    if arm == "C":
        subsets["incoming_pdf"] = mapped
    results = {name: effects(groups, rng) for name, groups in subsets.items()}
    results["strata"] = [
        {"expected_decision": key[0], "incoming_pdf": key[1], **effects([(key, pairs)], rng)}
        for key, pairs in overall
    ]
    for side, label in enumerate(("reference", "arm")):
        measurements = [pair[side] for _, pairs in overall for pair in pairs]
        pdf_observed = [row["pdf_evidence_reads"] for row in measurements]
        resources = results[label] = {
            field: means(overall, field, side)
            for field in ("complete", "logical_model_calls", "comparison_calls", "search_calls",
                          "pdf_calls", "known_tokens", "token_usage_complete", "latency_seconds")
        }
        resources["case_outcomes"] = dict(Counter(row["outcome"] for row in measurements))
        resources.update(linkage_metrics(overall, side))
        resources["queries_using_general_semantic_search"] = sum(
            row["general_semantic_search_used"] for row in measurements
        )
        resources["queries_using_clinical_aspect_search"] = sum(
            row["clinical_aspect_search_used"] for row in measurements
        )
        resources["pdf_evidence_reads"] = sum(pdf_observed) if None not in pdf_observed else None
        resources["pdf_read_outcome_unavailable_queries"] = pdf_observed.count(None)
        resources["balanced_accuracy"] = (
            results["existing"][f"{label}_accuracy"] + results["new"][f"{label}_accuracy"]
        ) / 2
        if arm in SEARCH_ARMS:
            resources["target_disclosure_existing"] = means(existing, "target_disclosed", side)
    if arm == "E":
        results["target_disclosure"] = effects(existing, rng, field="target_disclosed", success=True)
        for side, label in enumerate(("reference", "arm")):
            calls = Counter()
            queries = Counter()
            for _, pairs in overall:
                for pair in pairs:
                    routes = pair[side]["route_calls"]
                    calls.update(routes)
                    queries.update(route for route, count in routes.items() if count)
            results[label]["search_route_calls_unweighted"] = {route: calls[route] for route in sorted(ALL_ROUTES)}
            results[label]["queries_using_search_route_unweighted"] = {
                route: queries[route] for route in sorted(ALL_ROUTES)
            }
    return results


def render(report):
    def percent(rate):
        return f"{100 * rate:.2f}%"

    def effect_row(name, item):
        low, high = item["interval_95_percentage_points"]
        return (
            f"| {name} | {item['queries']:,} | {item['population']:,} | "
            f"{percent(item['reference_accuracy'])} | {percent(item['arm_accuracy'])} | "
            f"{item['reference_minus_arm_percentage_points']:+.2f} [{low:+.2f}, {high:+.2f}] | "
            f"{item['fixes']} | {item['regressions']} |"
        )

    lines = [
        "# Matched Cochrane component ablations",
        "",
        "Each contrast uses the same 2,000 source studies. Rates use the frozen Cochrane "
        "stratum weights. Effects are the reference minus the arm in percentage points, "
        "so positive values favor the reference. Intervals use 10,000 paired within-stratum "
        "bootstrap replicates. Fixes and regressions count queries that become correct or "
        "incorrect, respectively, in the reduced arm. Those counts are unweighted. Incomplete "
        "cases remain in the denominator. Existing-study precision and F1 use weighted "
        "confusion counts. A wrong existing-study ID counts as both a false positive "
        "and a false negative. Incomplete existing-study queries count as false negatives, "
        "and incomplete new-study queries as false positives.",
    ]
    for arm, result in report["contrasts"].items():
        lines += [
            "",
            f"## {arm} vs {result['paired_reference']} · {result['intervention']}",
            "",
            "| Outcome | Paired queries | Population | Reference | Arm | Effect [95% CI] | Fixes | Regressions |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            effect_row("Exact assignment", result["overall"]),
            effect_row("Existing correct-study recall", result["existing"]),
            effect_row("Correct-new rate", result["new"]),
        ]
        if "incoming_pdf" in result:
            lines.append(effect_row("Incoming PDF mapped", result["incoming_pdf"]))
        if arm == "E":
            lines.append(effect_row("Target disclosed among all existing queries", result["target_disclosure"]))
        for item in result["strata"]:
            decision_class = "Existing" if item["expected_decision"] == "match_existing" else "New"
            pdf = "PDF mapped" if item["incoming_pdf"] else "no PDF mapped"
            lines.append(effect_row(f"{decision_class}, {pdf}", item))
        lines += ["", "| Measure | Reference | Arm |", "| --- | ---: | ---: |"]
        rows = [
            ("Balanced accuracy", "balanced_accuracy", percent),
            ("Existing-study precision", "linkage_precision", percent),
            ("Existing-study F1", "linkage_f1", percent),
            ("Completed", "complete", percent),
            ("Target disclosed among all existing queries", "target_disclosure_existing", percent),
            ("Logical model calls per query", "logical_model_calls", "{:.2f}".format),
            ("Comparison calls per query", "comparison_calls", "{:.2f}".format),
            ("Search calls per query", "search_calls", "{:.2f}".format),
            ("Queries using general semantic search (unweighted)",
             "queries_using_general_semantic_search", "{:,}".format),
            ("Queries using any clinical-aspect search (unweighted)",
             "queries_using_clinical_aspect_search", "{:,}".format),
            ("PDF calls per query", "pdf_calls", "{:.2f}".format),
            ("Known tokens per query", "known_tokens", "{:,.0f}".format),
            ("Queries with complete token usage", "token_usage_complete", percent),
            ("Mean seconds per query", "latency_seconds", "{:.2f}".format),
        ]
        for label, field, fmt in rows:
            if field in result["arm"] and (arm != "E" or field != "target_disclosure_existing"):
                lines.append(f"| {label} | {fmt(result['reference'][field])} | {fmt(result['arm'][field])} |")
        if arm in "CE":
            counts = []
            for side in ("reference", "arm"):
                resources = result[side]
                count = resources["pdf_evidence_reads"]
                missing = resources["pdf_read_outcome_unavailable_queries"]
                counts.append(str(count) if count is not None else f"Unavailable ({missing} queries lack raw outcomes)")
            lines.append(f"| PDF calls returning evidence (unweighted) | {counts[0]} | {counts[1]} |")
        for label, field in (
            ("Wrong study assignment", "wrong_study_assignment"),
            ("Missed existing study", "missed_existing_study"),
            ("False match on new study", "false_match"),
            ("Incomplete decision", "execution_failure"),
        ):
            left = result["reference"]["case_outcomes"].get(field, 0)
            right = result["arm"]["case_outcomes"].get(field, 0)
            lines.append(f"| {label} (unweighted) | {left} | {right} |")
        if arm == "E":
            lines += [
                "", "Arm E was designed after observing the four prespecified contrasts. "
                "The disclosed target can appear on any enabled route. In the disclosure row, "
                "the last two columns count targets newly disclosed and no longer disclosed in Arm E.",
                "", "| Search route | Reference calls | Arm calls | Reference queries | Arm queries |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
            for route in sorted(ALL_ROUTES):
                before, after = result["reference"], result["arm"]
                lines.append(
                    f"| `{route}` | {before['search_route_calls_unweighted'][route]:,} | "
                    f"{after['search_route_calls_unweighted'][route]:,} | "
                    f"{before['queries_using_search_route_unweighted'][route]:,} | "
                    f"{after['queries_using_search_route_unweighted'][route]:,} |"
                )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path,
                        default=CACHE / "samples/cochrane-mesh-full-v1/ablation_sample_v1.json")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--runs", type=Path, default=CACHE / "runs")
    parser.add_argument("--raw-reference", type=Path, action="append", default=[],
                        help="Directory of a full reference partition with raw capture. Repeat for both parts.")
    parser.add_argument("--trace-projection", type=Path, action="append", default=[],
                        help="Compact trace projection generated on the run host. Repeat as needed.")
    parser.add_argument("--project-run", type=Path,
                        help="Extract a compact trace projection from one completed raw run.")
    parser.add_argument("--arm", action="append", choices=CONTRASTS,
                        help="Report these completed contrasts. Default requires the four prespecified contrasts.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        cohort = load_cohort(args.cohort)
        cohort_sha256 = sha256_file(args.cohort)
        if args.project_run:
            project_run(args.project_run, cohort, args.output, cohort_sha256)
            return
        evidence = load_projections(args.trace_projection, cohort_sha256)
        requested = [arm for arm in CONTRASTS if arm in (args.arm or ORIGINAL_ARMS)]
        needed = set(requested)
        if "D" in requested:
            needed.add("C")
        full = load_reference(args.reference, cohort, args.raw_reference, evidence.get("full", {}))
        cases, plans, artifacts = {"full": full}, {}, {}
        for arm in CONTRASTS:
            if arm in needed:
                directory = args.runs / f"thesis-ablation-v1-{arm}"
                cases[arm], plans[arm], artifacts[arm] = load_arm(directory, arm, args.cohort, cohort, full, evidence.get(arm, {}))
        for field in ("reference_config", "index", "queries", "model"):
            if len({plan[field] for plan in plans.values()}) != 1:
                raise ValueError(f"Arms disagree on shared plan field {field}")
        for path in args.trace_projection:
            projection = read_json(path)
            run_plan = next(iter(plans.values()))
            if (projection["source_plan_index_sha256"] != run_plan["index"]
                    or projection["source_plan_model"] != run_plan["model"]):
                raise ValueError(f"Reference and arm index or model differ at {path}")
        report = {
            "cohort_sha256": cohort_sha256,
            "trace_projection_sha256": {path.name: sha256_file(path) for path in args.trace_projection},
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "effect_direction": "reference_minus_arm",
            "fixes_and_regressions_direction": "reference_to_reduced_arm",
            "reference_sha256": {
                name: sha256_file(args.reference / name)
                for name in ("case_metrics.jsonl.gz", "diagnostic_cases.jsonl.gz")
            },
            "arm_artifact_sha256": artifacts,
            "contrasts": {
                arm: {
                    "paired_reference": CONTRASTS[arm][0],
                    "intervention": CONTRASTS[arm][1],
                    **compare(cohort, full, cases[CONTRASTS[arm][0]], cases[arm], arm),
                }
                for arm in requested
            },
        }
        markdown = render(report)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"Report unavailable. {exc}\n")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "results.json", report)
    (args.output / "report.md").write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
