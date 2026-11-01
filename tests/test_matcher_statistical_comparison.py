from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from study_matcher.io import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from study_matcher.statistical_comparison import compare_runs


def _saved_pair(tmp_path: Path) -> SimpleNamespace:
    work = tmp_path / "work"
    sample = work / "samples" / "mvp"
    runs = work / "runs"
    queries = [
        {"query_id": "q1", "source_study_id": "s1", "expected_decision": "match_existing", "expected_study_id": "s1"},
        {"query_id": "q2", "source_study_id": "s2", "expected_decision": "match_existing", "expected_study_id": "s2"},
        {"query_id": "q3", "source_study_id": "s3", "expected_decision": "create_new", "expected_study_id": None},
        {"query_id": "q4", "source_study_id": "s4", "expected_decision": "create_new", "expected_study_id": None},
    ]
    write_jsonl(sample / "benchmark_queries.jsonl", queries)
    write_jsonl(sample / "publication_profiles.jsonl", [])
    write_jsonl(sample / "study_profiles.jsonl", [
        {"study_id": f"s{i}", "source_reviews": [{"review_doi": "review:a" if i < 3 else "review:b"}]}
        for i in range(1, 5)
    ])
    write_json(sample / "index_manifest.json", {"collection_name": "fixed"})
    hashes = {name: sha256_file(sample / name) for name in (
        "benchmark_queries.jsonl", "publication_profiles.jsonl",
        "study_profiles.jsonl", "index_manifest.json",
    )}

    def prediction(query_id: str, decision: str, study_id: str | None = None) -> dict:
        return {
            "query_id": query_id,
            "status": "completed",
            "decision": {"decision": decision, "matched_study_id": study_id},
        }

    baseline = [
        prediction("q1", "match_existing", "s1"),
        prediction("q2", "create_new"),
        prediction("q3", "create_new"),
        prediction("q4", "match_existing", "s4"),
    ]
    challenger = [
        prediction("q1", "match_existing", "s1"),
        prediction("q2", "match_existing", "s2"),
        prediction("q3", "match_existing", "s3"),
        prediction("q4", "create_new"),
    ]
    for name, rows in (("baseline", baseline), ("challenger", challenger)):
        for index, row in enumerate(rows, start=1):
            row["latency_seconds"] = float(index if name == "baseline" else index + 1)
            row["token_usage"] = {"total_tokens": 100 if name == "baseline" else 110}
            row["tool_usage"] = {"search_calls": index}
        run = runs / name
        write_jsonl(run / "predictions.jsonl", rows)
        write_json(run / "run_manifest.json", {
            "run_id": name,
            "query_ids": [row["query_id"] for row in queries],
            "config_hash": name,
            "manager_prompt_sha256": name,
            "llm_model": "fake-model",
        })
        write_json(run / "provenance_manifest.json", {
            "input_sha256": {f"sample/{key}": value for key, value in hashes.items()},
            "git": {"revision": name, "worktree_dirty": True},
            "prompts": {"manager": {"sha256": name, "text": f"Choose {name}"}},
            "models": {"manager": {"context_window_tokens": 100 if name == "baseline" else 200}},
            "source_sha256": {"agent.py": name},
        })
    summary_file = tmp_path / "version_summary.json"
    write_json(summary_file, {
        "baseline_run": "baseline", "challenger_run": "challenger",
        "baseline_config_hash": "baseline", "challenger_config_hash": "challenger",
        "summary": "The challenger changed the manager prompt and context window.",
    })
    return SimpleNamespace(config_path=tmp_path / "matcher.toml", paths=SimpleNamespace(work_dir=work), sample_dir=sample, runs_dir=runs, summary_file=summary_file)


def test_paired_comparison_writes_metrics_transitions_and_intervals(tmp_path: Path) -> None:
    config = _saved_pair(tmp_path)
    report = compare_runs(
        config,
        baseline_run="baseline",
        challenger_run="challenger",
        comparison_id="pilot",
        version_summary_file=config.summary_file,
        bootstrap_resamples=200,
    )
    assert report["baseline_metrics"]["exact_outcome_accuracy"] == 0.5
    assert report["challenger_metrics"]["exact_outcome_accuracy"] == 0.75
    assert report["challenger_minus_baseline"]["existing_study_accuracy"] == 0.5
    assert report["transitions"] == {
        "baseline_only_correct": 1,
        "both_correct": 1,
        "challenger_only_correct": 2,
    }
    assert report["mcnemar_exact_two_sided_p"] == 1.0
    assert report["paired_bootstrap_95_percent_intervals"]["exact_outcome_accuracy"] is not None
    assert report["efficiency"]["latency_seconds"]["paired_mean_difference"] == 1.0
    assert report["efficiency"]["total_tokens"]["paired_count"] == 4
    assert report["review_cluster_sensitivity"]["cluster_count"] == 2
    assert report["review_cluster_sensitivity"]["intervals"]["exact_outcome_accuracy"] is not None
    assert report["failure_cause_transitions"]["fixed_baseline_causes"] == {"unclassified": 2}
    assert "manager" in report["version_difference"]["prompt_changes"]
    assert report["version_difference"]["setting_changes"]["models.manager.context_window_tokens"] == {"baseline": 100, "challenger": 200}
    assert "Both runs recorded dirty worktrees" in (Path(report["comparison_dir"]) / "report.md").read_text()
    assert "The challenger changed the manager prompt" in (Path(report["comparison_dir"]) / "report.md").read_text()
    assert (Path(report["comparison_dir"]) / "version_summary.json").is_file()
    output = Path(report["comparison_dir"])
    assert read_json(output / "summary.json")["query_count"] == 4
    assert (output / "cases.jsonl").is_file()
    assert (output / "report.md").is_file()
    with pytest.raises(FileExistsError):
        compare_runs(
            config,
            baseline_run="baseline",
            challenger_run="challenger",
            comparison_id="pilot",
            version_summary_file=config.summary_file,
            bootstrap_resamples=200,
        )


def test_paired_comparison_rejects_different_index_snapshot(tmp_path: Path) -> None:
    config = _saved_pair(tmp_path)
    path = config.runs_dir / "challenger" / "provenance_manifest.json"
    provenance = read_json(path)
    provenance["input_sha256"]["sample/index_manifest.json"] = "different"
    write_json(path, provenance)
    with pytest.raises(ValueError, match="identical query, profile, and index"):
        compare_runs(
            config,
            baseline_run="baseline",
            challenger_run="challenger",
            comparison_id="bad",
            version_summary_file=config.summary_file,
            bootstrap_resamples=200,
        )


def test_paired_comparison_rejects_summary_for_other_runs(tmp_path: Path) -> None:
    config = _saved_pair(tmp_path)
    summary = read_json(config.summary_file)
    summary["challenger_run"] = "another-run"
    write_json(config.summary_file, summary)
    with pytest.raises(ValueError, match="does not match"):
        compare_runs(
            config, baseline_run="baseline", challenger_run="challenger",
            comparison_id="wrong-summary", version_summary_file=config.summary_file,
            bootstrap_resamples=200,
        )
    assert not (config.paths.work_dir / "comparisons" / "wrong-summary").exists()


def test_paired_comparison_reports_undefined_precision(tmp_path: Path) -> None:
    config = _saved_pair(tmp_path)
    for name in ("baseline", "challenger"):
        path = config.runs_dir / name / "predictions.jsonl"
        rows = list(read_jsonl(path))
        for row in rows:
            row["decision"] = {"decision": "create_new", "matched_study_id": None}
        write_jsonl(path, rows)
    report = compare_runs(
        config,
        baseline_run="baseline",
        challenger_run="challenger",
        comparison_id="undefined-precision",
        version_summary_file=config.summary_file,
        bootstrap_resamples=200,
    )
    assert report["baseline_metrics"]["precision"] is None
    assert "precision" not in report["challenger_minus_baseline"]
    assert "| precision | undefined | undefined | undefined | undefined |" in (
        Path(report["comparison_dir"]) / "report.md"
    ).read_text()
