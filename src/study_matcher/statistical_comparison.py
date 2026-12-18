from __future__ import annotations

import math
import random
import subprocess
from difflib import unified_diff
from collections import Counter
from pathlib import Path
from typing import Any

from .config import MatcherConfig
from .io import read_json, read_jsonl, sha256_file, write_json, write_jsonl, write_text
from .metrics import evaluate_predictions
from .runner import resolve_run_dir


COMPARISON_SCHEMA_VERSION = "study-matcher-paired-comparison-v1"
REQUIRED_INPUTS = (
    "benchmark_queries.jsonl",
    "publication_profiles.jsonl",
    "study_profiles.jsonl",
    "index_manifest.json",
)
METRICS = (
    "existing_study_accuracy",
    "exact_outcome_accuracy",
    "precision",
    "new_study_accuracy",
    "completion_rate",
)


def _input_hashes(provenance: dict[str, Any]) -> dict[str, str]:
    values = provenance.get("input_sha256") or {}
    return {
        name: next(
            (str(digest) for path, digest in values.items() if Path(path).name == name),
            "",
        )
        for name in REQUIRED_INPUTS
    }


def _predictions(run_dir: Path, query_ids: set[str]) -> dict[str, dict[str, Any]]:
    rows = list(read_jsonl(run_dir / "predictions.jsonl"))
    by_id = {str(row["query_id"]): row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != query_ids:
        raise ValueError(f"Run has missing, extra, or duplicate predictions: {run_dir.name}")
    return by_id


def _decision_correct(gold: dict[str, Any], prediction: dict[str, Any]) -> bool:
    if prediction.get("status") != "completed":
        return False
    decision = prediction.get("decision") or {}
    if gold["expected_decision"] == "create_new":
        return decision.get("decision") == "create_new"
    return (
        decision.get("decision") == "match_existing"
        and decision.get("matched_study_id") == gold.get("expected_study_id")
    )


def _features(gold: dict[str, Any], prediction: dict[str, Any]) -> tuple[int, ...]:
    existing = gold["expected_decision"] == "match_existing"
    completed = prediction.get("status") == "completed"
    decision = prediction.get("decision") or {}
    predicted_existing = completed and decision.get("decision") == "match_existing"
    correct = _decision_correct(gold, prediction)
    if existing and correct:
        tp, fp, fn, tn = 1, 0, 0, 0
    elif existing and predicted_existing:
        tp, fp, fn, tn = 0, 1, 1, 0
    elif existing:
        tp, fp, fn, tn = 0, 0, 1, 0
    elif predicted_existing or not completed:
        tp, fp, fn, tn = 0, 1, 0, 0
    else:
        tp, fp, fn, tn = 0, 0, 0, 1
    return tp, fp, fn, tn, int(correct), int(completed), int(existing)


def _rates(features: list[tuple[int, ...]]) -> dict[str, float]:
    totals = [sum(row[index] for row in features) for index in range(7)]
    tp, fp, fn, tn, correct, completed, existing = totals
    n = len(features)
    return {
        "existing_study_accuracy": tp / existing if existing else math.nan,
        "exact_outcome_accuracy": correct / n if n else math.nan,
        "precision": tp / (tp + fp) if tp + fp else math.nan,
        "new_study_accuracy": tn / (n - existing) if n > existing else math.nan,
        "completion_rate": completed / n if n else math.nan,
    }


def _percentile(sorted_values: list[float], fraction: float) -> float:
    position = fraction * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (
        position - lower
    )


def _bootstrap_intervals(
    rows: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]],
    *,
    resamples: int,
    seed: str,
) -> dict[str, dict[str, float] | None]:
    if resamples < 100:
        raise ValueError("At least 100 bootstrap resamples are required")
    rng = random.Random(seed)
    groups = [
        [index for index, (gold, _, _) in enumerate(rows) if (gold["expected_decision"] == "match_existing") == existing]
        for existing in (True, False)
    ]
    baseline_features = [_features(gold, baseline) for gold, baseline, _ in rows]
    challenger_features = [_features(gold, challenger) for gold, _, challenger in rows]
    samples: dict[str, list[float]] = {metric: [] for metric in METRICS}
    for _ in range(resamples):
        indices = [rng.choice(group) for group in groups for _ in group]
        baseline_rates = _rates([baseline_features[index] for index in indices])
        challenger_rates = _rates([challenger_features[index] for index in indices])
        for metric in METRICS:
            difference = challenger_rates[metric] - baseline_rates[metric]
            if math.isfinite(difference):
                samples[metric].append(difference)
    return {
        metric: {
            "lower": _percentile(sorted(values), 0.025),
            "upper": _percentile(sorted(values), 0.975),
            "valid_resamples": len(values),
        }
        if values
        else None
        for metric, values in samples.items()
    }


def _mcnemar_exact(baseline_only: int, challenger_only: int) -> float:
    discordant = baseline_only + challenger_only
    if not discordant:
        return 1.0
    tail = sum(math.comb(discordant, count) for count in range(min(baseline_only, challenger_only) + 1))
    return min(1.0, 2 * tail / (1 << discordant))


def _diagnoses(run_dir: Path) -> dict[str, dict[str, Any]]:
    path = run_dir / "diagnostic_cases.jsonl"
    return {str(row["query_id"]): row for row in read_jsonl(path)} if path.is_file() else {}


def _git_commits(root: Path, baseline: str | None, challenger: str | None) -> list[str]:
    if not baseline or not challenger or baseline == challenger:
        return []
    try:
        ancestor = subprocess.run(
            ["git", "merge-base", "--is-ancestor", baseline, challenger],
            cwd=root, capture_output=True, check=False,
        )
        if ancestor.returncode != 0:
            return []
        result = subprocess.run(
            ["git", "log", "--format=%h %s", "--max-count=5", f"{baseline}..{challenger}"],
            cwd=root, capture_output=True, text=True, check=True,
        )
        return result.stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        return []


def _version_difference(
    baseline: dict[str, Any], challenger: dict[str, Any], root: Path,
) -> dict[str, Any]:
    old_git, new_git = baseline.get("git") or {}, challenger.get("git") or {}
    old_revision, new_revision = old_git.get("revision"), new_git.get("revision")
    commits = _git_commits(root, old_revision, new_revision)
    prompts = {}
    for name in sorted(set(baseline.get("prompts") or {}) | set(challenger.get("prompts") or {})):
        old = (baseline.get("prompts") or {}).get(name) or {}
        new = (challenger.get("prompts") or {}).get(name) or {}
        if old.get("sha256") == new.get("sha256"):
            continue
        edits = [line[:180] for line in unified_diff(
            str(old.get("text") or "").splitlines(),
            str(new.get("text") or "").splitlines(), n=0,
        ) if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))]
        prompts[name] = {"baseline_sha256": old.get("sha256"), "challenger_sha256": new.get("sha256"), "changed_lines": edits[:6]}
    settings = {}
    for section in ("models", "retrieval", "execution"):
        old = baseline.get(section) or {}
        new = challenger.get(section) or {}
        for group in sorted(set(old) | set(new)):
            old_values, new_values = old.get(group), new.get(group)
            if isinstance(old_values, dict) and isinstance(new_values, dict):
                for key in sorted(set(old_values) | set(new_values)):
                    if old_values.get(key) != new_values.get(key):
                        settings[f"{section}.{group}.{key}"] = {"baseline": old_values.get(key), "challenger": new_values.get(key)}
            elif old_values != new_values:
                settings[f"{section}.{group}"] = {"baseline": old_values, "challenger": new_values}
    old_sources, new_sources = baseline.get("source_sha256") or {}, challenger.get("source_sha256") or {}
    changed_files = sorted(name for name in set(old_sources) | set(new_sources) if old_sources.get(name) != new_sources.get(name))
    return {
        "baseline_revision": old_revision,
        "challenger_revision": new_revision,
        "baseline_worktree_dirty": old_git.get("worktree_dirty"),
        "challenger_worktree_dirty": new_git.get("worktree_dirty"),
        "intervening_commits_up_to_five": commits,
        "prompt_changes": prompts,
        "setting_changes": settings,
        "changed_source_files": changed_files,
    }


def _number(prediction: dict[str, Any], *path: str) -> float | None:
    if path and path[0]=='token_usage' and len(path)>1:
        accounting=(prediction.get('measurement') or {}).get('token_accounting') or {}
        roles=accounting.get('roles') or {}
        if roles and any(role['field_coverage'].get(path[-1],0)!=role['calls_observed'] for role in roles.values()):
            return None  # A lower bound is not a measured zero-token observation.
    value: Any = prediction
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
        return float(value)
    return None


def _efficiency(rows: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], *,
                resamples: int, seed: str) -> dict[str, Any]:
    fields = {
        "latency_seconds": ("latency_seconds",),
        "total_tokens": ("token_usage", "total_tokens"),
        "search_calls": ("tool_usage", "search_calls"),
    }
    result: dict[str, Any] = {}
    rng = random.Random(seed + ":efficiency")
    for name, path in fields.items():
        baseline = [_number(base, *path) for _, base, _ in rows]
        challenger = [_number(test, *path) for _, _, test in rows]
        paired = [(left, right) for left, right in zip(baseline, challenger) if left is not None and right is not None]
        def summary(values: list[float]) -> dict[str, float | int] | None:
            if not values:
                return None
            values.sort()
            return {"count": len(values), "median": _percentile(values, .5), "p95": _percentile(values, .95), "mean": sum(values) / len(values)}
        deltas = [right - left for left, right in paired]
        draws = sorted(sum(rng.choice(deltas) for _ in deltas) / len(deltas) for _ in range(resamples)) if deltas else []
        result[name] = {
            "baseline": summary([value for value in baseline if value is not None]),
            "challenger": summary([value for value in challenger if value is not None]),
            "paired_count": len(paired),
            "paired_mean_difference": sum(deltas) / len(deltas) if deltas else None,
            "paired_mean_difference_95_percent_interval": {"lower": _percentile(draws, .025), "upper": _percentile(draws, .975)} if draws else None,
        }
    return result


def _review_sensitivity(rows: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]],
                        profiles: dict[str, dict[str, Any]], *, resamples: int, seed: str) -> dict[str, Any]:
    clusters: dict[str, list[int]] = {}
    missing = multi = 0
    for index, (gold, _, _) in enumerate(rows):
        reviews = sorted({str(review.get("review_doi")) for review in profiles.get(str(gold.get("source_study_id")), {}).get("source_reviews", []) if review.get("review_doi")})
        if len(reviews) > 1:
            multi += 1
        if not reviews:
            missing += 1
        cluster = reviews[0] if reviews else f"unassigned:{gold['query_id']}"
        clusters.setdefault(cluster, []).append(index)
    if not clusters or missing == len(rows):
        return {"status": "unavailable", "reason": "No source-review DOI metadata"}
    rng = random.Random(seed + ":reviews")
    ids = list(clusters)
    baseline_features = [_features(g, b) for g, b, _ in rows]
    challenger_features = [_features(g, c) for g, _, c in rows]
    values: dict[str, list[float]] = {metric: [] for metric in METRICS}
    for _ in range(resamples):
        indices = [i for _ in ids for i in clusters[rng.choice(ids)]]
        base = _rates([baseline_features[i] for i in indices])
        test = _rates([challenger_features[i] for i in indices])
        for metric in METRICS:
            delta = test[metric] - base[metric]
            if math.isfinite(delta):
                values[metric].append(delta)
    return {
        "status": "available" if not missing else "partial_review_metadata",
        "method": "Paired review-cluster bootstrap; each multi-review study assigned to its lexicographically first review DOI; missing-review studies are singleton clusters.",
        "cluster_count": len(clusters), "missing_review_count": missing, "multi_review_count": multi,
        "intervals": {metric: {"lower": _percentile(sorted(draws), .025), "upper": _percentile(sorted(draws), .975), "valid_resamples": len(draws)} if draws else None for metric, draws in values.items()},
    }


def compare_runs(
    config: MatcherConfig,
    *,
    baseline_run: str,
    challenger_run: str,
    comparison_id: str,
    version_summary_file: Path,
    bootstrap_resamples: int = 10_000,
    seed: str = "study-matcher-paired-comparison-v1",
) -> dict[str, Any]:
    if baseline_run == challenger_run:
        raise ValueError("Baseline and challenger must be different runs")
    if not comparison_id or Path(comparison_id).name != comparison_id or comparison_id in {".", ".."}:
        raise ValueError("Comparison ID must be one directory name")
    baseline_dir = resolve_run_dir(config, baseline_run)
    challenger_dir = resolve_run_dir(config, challenger_run)
    baseline_manifest = read_json(baseline_dir / "run_manifest.json")
    challenger_manifest = read_json(challenger_dir / "run_manifest.json")
    version_summary = read_json(version_summary_file)
    if not isinstance(version_summary, dict):
        raise ValueError("Version summary artifact must be a JSON object")
    expected_summary_identity = {
        "baseline_run": baseline_dir.name,
        "challenger_run": challenger_dir.name,
        "baseline_config_hash": baseline_manifest.get("config_hash"),
        "challenger_config_hash": challenger_manifest.get("config_hash"),
    }
    if any(version_summary.get(key) != value for key, value in expected_summary_identity.items()):
        raise ValueError("Version summary artifact does not match these saved runs")
    summary_text = version_summary.get("summary")
    if not isinstance(summary_text, str) or not summary_text.strip():
        raise ValueError("Version summary artifact needs a nonempty summary")
    query_ids = {str(value) for value in baseline_manifest.get("query_ids") or []}
    if (
        not query_ids
        or len(query_ids) != len(baseline_manifest.get("query_ids") or [])
        or query_ids != {str(value) for value in challenger_manifest.get("query_ids") or []}
        or len(query_ids) != len(challenger_manifest.get("query_ids") or [])
    ):
        raise ValueError("Runs must contain exactly the same unique query IDs")
    provenance = [
        read_json(run_dir / "provenance_manifest.json")
        for run_dir in (baseline_dir, challenger_dir)
    ]
    hashes = [_input_hashes(item) for item in provenance]
    if any(not digest for digest in hashes[0].values()) or hashes[0] != hashes[1]:
        raise ValueError("Runs must have identical query, profile, and index input hashes")
    for name in REQUIRED_INPUTS:
        if sha256_file(config.sample_dir / name) != hashes[0][name]:
            raise ValueError(f"Current sample differs from archived runs: {name}")
    queries = [
        row for row in read_jsonl(config.sample_dir / "benchmark_queries.jsonl")
        if str(row["query_id"]) in query_ids
    ]
    if len(queries) != len(query_ids):
        raise ValueError("Current sample is missing comparison queries")
    baseline_predictions = _predictions(baseline_dir, query_ids)
    challenger_predictions = _predictions(challenger_dir, query_ids)
    baseline_diagnoses = _diagnoses(baseline_dir)
    challenger_diagnoses = _diagnoses(challenger_dir)
    ordered = [
        (query, baseline_predictions[str(query["query_id"])], challenger_predictions[str(query["query_id"])])
        for query in queries
    ]
    case_rows = []
    transitions: Counter[str] = Counter()
    transitions_by_class: dict[str, Counter[str]] = {
        "match_existing": Counter(),
        "create_new": Counter(),
    }
    for gold, baseline, challenger in ordered:
        baseline_correct = _decision_correct(gold, baseline)
        challenger_correct = _decision_correct(gold, challenger)
        transition = (
            "both_correct" if baseline_correct and challenger_correct else
            "baseline_only_correct" if baseline_correct else
            "challenger_only_correct" if challenger_correct else "both_wrong"
        )
        transitions[transition] += 1
        transitions_by_class[gold["expected_decision"]][transition] += 1
        query_id = str(gold["query_id"])
        case_rows.append({
            "query_id": query_id,
            "source_study_id": gold.get("source_study_id"),
            "expected_decision": gold["expected_decision"],
            "expected_study_id": gold.get("expected_study_id"),
            "baseline_status": baseline.get("status"),
            "baseline_decision": baseline.get("decision"),
            "baseline_correct": baseline_correct,
            "baseline_primary_cause": baseline_diagnoses.get(query_id, {}).get("primary_cause"),
            "baseline_latency_seconds": _number(baseline, "latency_seconds"),
            "baseline_total_tokens": _number(baseline, "token_usage", "total_tokens"),
            "baseline_search_calls": _number(baseline, "tool_usage", "search_calls"),
            "challenger_status": challenger.get("status"),
            "challenger_decision": challenger.get("decision"),
            "challenger_correct": challenger_correct,
            "challenger_primary_cause": challenger_diagnoses.get(query_id, {}).get("primary_cause"),
            "challenger_latency_seconds": _number(challenger, "latency_seconds"),
            "challenger_total_tokens": _number(challenger, "token_usage", "total_tokens"),
            "challenger_search_calls": _number(challenger, "tool_usage", "search_calls"),
            "transition": transition,
        })
    baseline_metrics = evaluate_predictions(queries, baseline_predictions.values())
    challenger_metrics = evaluate_predictions(queries, challenger_predictions.values())
    for metrics in (baseline_metrics, challenger_metrics):
        metrics["completion_rate"] = metrics["completed_prediction_count"] / len(queries)
        if metrics["true_positive"] + metrics["false_positive"] == 0:
            metrics["precision"] = None
    intervals = _bootstrap_intervals(ordered, resamples=bootstrap_resamples, seed=seed)
    efficiency = _efficiency(ordered, resamples=bootstrap_resamples, seed=seed)
    version_difference = _version_difference(provenance[0], provenance[1], config.config_path.parent)
    profiles = {str(row["study_id"]): row for row in read_jsonl(config.sample_dir / "study_profiles.jsonl")}
    review_sensitivity = _review_sensitivity(ordered, profiles, resamples=bootstrap_resamples, seed=seed)
    failure_causes = {
        "fixed_baseline_causes": dict(sorted(Counter(row["baseline_primary_cause"] or "unclassified" for row in case_rows if row["transition"] == "challenger_only_correct").items())),
        "new_challenger_causes": dict(sorted(Counter(row["challenger_primary_cause"] or "unclassified" for row in case_rows if row["transition"] == "baseline_only_correct").items())),
    }
    differences = {
        metric: challenger_metrics[metric] - baseline_metrics[metric]
        for metric in METRICS
        if baseline_metrics[metric] is not None and challenger_metrics[metric] is not None
    }
    output_dir = config.paths.work_dir / "comparisons" / comparison_id
    output_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "comparison_id": comparison_id,
        "baseline_run": baseline_dir.name,
        "challenger_run": challenger_dir.name,
        "query_count": len(queries),
        "input_sha256": hashes[0],
        "baseline_version": {"config_hash": baseline_manifest.get("config_hash"), "manager_prompt_sha256": baseline_manifest.get("manager_prompt_sha256"), "model": baseline_manifest.get("llm_model"), "git": provenance[0].get("git")},
        "challenger_version": {"config_hash": challenger_manifest.get("config_hash"), "manager_prompt_sha256": challenger_manifest.get("manager_prompt_sha256"), "model": challenger_manifest.get("llm_model"), "git": provenance[1].get("git")},
        "version_difference": version_difference,
        "version_summary": {**expected_summary_identity, "summary": summary_text.strip(), "source_file": str(version_summary_file), "source_sha256": sha256_file(version_summary_file)},
        "baseline_metrics": baseline_metrics,
        "challenger_metrics": challenger_metrics,
        "challenger_minus_baseline": differences,
        "paired_bootstrap_95_percent_intervals": intervals,
        "efficiency": efficiency,
        "review_cluster_sensitivity": review_sensitivity,
        "failure_cause_transitions": failure_causes,
        "bootstrap_resamples": bootstrap_resamples,
        "bootstrap_seed": seed,
        "transitions": dict(sorted(transitions.items())),
        "transitions_by_class": {
            label: dict(sorted(counts.items()))
            for label, counts in transitions_by_class.items()
        },
        "mcnemar_exact_two_sided_p": _mcnemar_exact(
            transitions["baseline_only_correct"], transitions["challenger_only_correct"]
        ),
        "interpretation": "Exploratory development comparison; not a causal attribution or final held-out test.",
    }
    write_json(output_dir / "summary.json", report)
    write_json(output_dir / "version_summary.json", version_summary)
    write_jsonl(output_dir / "cases.jsonl", case_rows)
    lines = [
        f"# Paired matcher comparison: {comparison_id}",
        "",
        f"Baseline: `{baseline_dir.name}`; challenger: `{challenger_dir.name}`; cases: {len(queries)}.",
        "",
        "## Reviewed version summary",
        "",
        summary_text.strip(),
        "",
        "## Version difference",
        "",
        f"Recorded revisions: `{str(version_difference['baseline_revision'])[:12]}` → `{str(version_difference['challenger_revision'])[:12]}`.",
    ]
    if version_difference["intervening_commits_up_to_five"]:
        lines.append("Intervening commit: " + "; ".join(version_difference["intervening_commits_up_to_five"]) + ".")
    if version_difference["prompt_changes"]:
        lines.append("Changed prompts: " + ", ".join(version_difference["prompt_changes"]) + ".")
        for name, change in version_difference["prompt_changes"].items():
            if change["changed_lines"]:
                lines.append(f"- {name} text: " + "; ".join(f"`{line}`" for line in change["changed_lines"]))
    else:
        lines.append("Recorded prompts unchanged.")
    if version_difference["setting_changes"]:
        changes = version_difference["setting_changes"]
        shown = list(changes.items())[:8]
        lines.append("Changed recorded settings: " + "; ".join(
            f"`{key}` {value['baseline']!r} → {value['challenger']!r}"
            for key, value in shown
        ) + (f"; and {len(changes) - len(shown)} more in summary.json" if len(changes) > len(shown) else "") + ".")
    if version_difference["changed_source_files"]:
        files = version_difference["changed_source_files"]
        lines.append(f"Recorded source hashes changed for {len(files)} files, including " + ", ".join(f"`{Path(name).name}`" for name in files[:6]) + (" and others." if len(files) > 6 else "."))
    if version_difference["baseline_worktree_dirty"] or version_difference["challenger_worktree_dirty"]:
        lines.append("Both runs recorded dirty worktrees. Commit subjects alone do not capture the exact running code; the archived source hashes and settings above are the available evidence.")
    lines.extend([
        "",
        "| Metric | Baseline | Challenger | Difference | 95% paired bootstrap interval |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for metric in METRICS:
        interval = intervals[metric]
        bounds = (
            f"[{interval['lower']:+.3f}, {interval['upper']:+.3f}]"
            if interval else "undefined"
        )
        baseline_value = baseline_metrics[metric]
        challenger_value = challenger_metrics[metric]
        baseline_text = f"{baseline_value:.3f}" if baseline_value is not None else "undefined"
        challenger_text = f"{challenger_value:.3f}" if challenger_value is not None else "undefined"
        difference_text = f"{differences[metric]:+.3f}" if metric in differences else "undefined"
        lines.append(
            f"| {metric} | {baseline_text} | {challenger_text} | "
            f"{difference_text} | {bounds} |"
        )
    lines.extend([
        "",
        "Paired transitions: " + ", ".join(f"{key}={value}" for key, value in sorted(transitions.items())) + ".",
        *[
            f"{label}: " + ", ".join(f"{key}={value}" for key, value in sorted(counts.items())) + "."
            for label, counts in transitions_by_class.items()
        ],
        f"Exact McNemar two-sided p-value for correctness: {report['mcnemar_exact_two_sided_p']:.4g}.",
        "",
        "## Efficiency (all attempts)",
        "",
        "| Measure | Baseline median / p95 | Challenger median / p95 | Paired mean difference [95% interval] | Paired cases |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for name, item in efficiency.items():
        def fmt_summary(summary: dict[str, Any] | None) -> str:
            return f"{summary['median']:.2f} / {summary['p95']:.2f}" if summary else "unavailable"
        ci = item["paired_mean_difference_95_percent_interval"]
        delta = f"{item['paired_mean_difference']:+.2f} [{ci['lower']:+.2f}, {ci['upper']:+.2f}]" if ci else "unavailable"
        lines.append(f"| {name} | {fmt_summary(item['baseline'])} | {fmt_summary(item['challenger'])} | {delta} | {item['paired_count']}/{len(queries)} |")
    lines.extend([
        "",
        "Latency, tokens, and search calls use saved per-case values; missing observations are excluded only from their efficiency comparison.",
        "",
        "## Failure analysis and review sensitivity",
        "",
        "Fixed baseline causes: " + ", ".join(f"{k}={v}" for k, v in failure_causes["fixed_baseline_causes"].items()) + ".",
        "New challenger causes: " + ", ".join(f"{k}={v}" for k, v in failure_causes["new_challenger_causes"].items()) + ".",
        "",
    ])
    if review_sensitivity["status"] != "unavailable":
        lines.append(f"Review-cluster sensitivity: {review_sensitivity['cluster_count']} clusters; {review_sensitivity['multi_review_count']} multi-review and {review_sensitivity['missing_review_count']} missing-review studies. {review_sensitivity['method']}")
        for metric in ("exact_outcome_accuracy", "existing_study_accuracy"):
            ci = review_sensitivity["intervals"][metric]
            lines.append(f"- {metric}: [{ci['lower']:+.3f}, {ci['upper']:+.3f}]" if ci else f"- {metric}: undefined")
    else:
        lines.append("Review-cluster sensitivity unavailable: no source-review DOI metadata.")
    lines.extend([
        "",
        "This is an exploratory development comparison. The two runs may differ in several components; the p-value does not account for repeated version selection.",
        "Repeated unchanged-version runs are still required to measure model variability; this paired report cannot estimate it.",
        "",
    ])
    write_text(output_dir / "report.md", "\n".join(lines))
    return {"comparison_dir": str(output_dir), **report}
