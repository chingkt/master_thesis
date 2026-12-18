from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any
from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient

from study_matcher.agent import COMPARISON_PROMPT, MANAGER_PROMPT
from study_matcher.config import load_config
from study_matcher.io import read_json, read_jsonl, write_json, write_jsonl
from study_matcher.prompt_optimization import (
    PromptOptimizationEvaluator,
    _ExampleLoader,
    _balance_validation_examples,
    _reflection_lm_kwargs,
    _validation_class_metrics,
    evaluate_optimized_prompt,
    index_prompt_optimization,
    prepare_prompt_optimization,
    run_prompt_optimization,
    validate_manager_prompt,
)
from study_matcher.runner import run_sample
from study_matcher.vector_store import collection_name
from study_matcher.optimization_feedback import (
    evidence_feedback, failure_scope, load_reviewed_feedback, reflection_context,
)
from study_matcher.optimization_strategy import RecordedReflection, TrainingRegressionAcceptance
from study_matcher.optimization_candidate import candidate_hash, component_hashes, save_candidate


class FakeEmbeddings:
    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [digest[index] / 255 for index in range(3)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def test_gemma_reflection_uses_task_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(tmp_path)
    config = replace(
        config,
        agent=replace(config.agent, provider="openai_compatible", model="google/gemma-test", base_url="http://gemma.example/v1", api_key_env="TEST_GEMMA_KEY"),
        prompt_optimization=replace(config.prompt_optimization, reflection_model="openai/google/gemma-test"),
    )
    monkeypatch.setenv("TEST_GEMMA_KEY", "test-key")
    assert _reflection_lm_kwargs(config) == {"api_base": "http://gemma.example/v1", "api_key": "test-key"}
    other = replace(config, prompt_optimization=replace(config.prompt_optimization, reflection_model="openai/other"))
    assert _reflection_lm_kwargs(other) == {}


def _config(tmp_path: Path):
    path = tmp_path / "matcher.toml"
    path.write_text(
        """
[paths]
final_dir = "final"
work_dir = "work"

[sample]
name = "mvp"
seed = "fixed-test"
multi_studies = 2
singleton_studies = 1

[embedding]
provider = "fake"
model = "fake-model"
dimensions = 3

[qdrant]
url = "http://localhost:6333"
collection_prefix = "prompt_test"

[agent]
provider = "fake"
model = "fake-model"
max_steps = 12
default_top_k = 3
max_top_k = 5

[evidence]
full_text_enabled = false

[failure_analysis]
audit_top_k = 10
manual_review_all_failures = true

[prompt_optimization]
name = "test-prompt"
seed = "prompt-seed"
train_studies = 3
validation_studies = 2
validation_existing_fraction = 0.5
reflection_model = "fake/reflection"
max_metric_calls = 4
max_candidate_proposals = 2
max_workers = 1
reflection_minibatch_size = 1
skip_perfect_score = true
cache_evaluation = true
max_prompt_chars = 4000

[cost]
currency = "USD"
pricing_as_of = "2026-01-01"
llm_provider = "fake"
llm_model = "fake-model"
llm_input_usd_per_million = 1.0
llm_cached_input_usd_per_million = 0.1
llm_output_usd_per_million = 2.0
embedding_provider = "fake"
embedding_model = "fake-model"
embedding_input_usd_per_million = 0.02
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return load_config(path)


def _write_stage07_and_test_manifest(config) -> None:
    publications: list[dict[str, Any]] = []
    studies: list[dict[str, Any]] = []
    for index in range(8):
        publication_ids = [f"pmid:{index}01", f"pmid:{index}02"]
        studies.append(
            {
                "study_id": f"study:multi-{index}",
                "publication_ids": publication_ids,
                "category_ids": ["cancer" if index % 2 else "infections"],
            }
        )
        for offset, publication_id in enumerate(publication_ids):
            publications.append(
                {
                    "publication_id": publication_id,
                    "publication_type": "pubmed_article",
                    "pmid": publication_id.removeprefix("pmid:"),
                    "title": f"Trial {index} report {offset}",
                    "abstract": f"Population and treatment for trial {index}",
                    "year": 2000 + index + offset,
                }
            )
    for index in range(7):
        publication_id = f"pmid:9{index}0"
        studies.append(
            {
                "study_id": f"study:singleton-{index}",
                "publication_ids": [publication_id],
                "category_ids": ["mental"],
            }
        )
        publications.append(
            {
                "publication_id": publication_id,
                "publication_type": "pubmed_article",
                "pmid": publication_id.removeprefix("pmid:"),
                "title": f"Singleton trial {index}",
                "abstract": "A unique study publication",
                "year": 2010 + index,
            }
        )
    write_jsonl(config.paths.final_dir / "publications.jsonl", publications)
    write_jsonl(
        config.paths.final_dir / "selected_evaluation_dataset.jsonl", studies
    )
    write_json(
        config.sample_dir / "manifest.json",
        {
            "selected_study_ids": [
                "study:multi-0",
                "study:multi-1",
                "study:singleton-0",
            ]
        },
    )


def _fake_query_runner(
    config,
    query_profile,
    studies,
    publications,
    vector_store,
    **kwargs,
):
    source = next(
        row
        for row in studies.values()
        if query_profile["publication_id"] in row["publication_ids"]
    )
    existing = len(source["publication_ids"]) > 1
    decision = {
        "decision": "match_existing" if existing else "create_new",
        "matched_study_id": source["study_id"] if existing else None,
        "evidence_publication_ids": [query_profile["publication_id"]],
        "reason_codes": ["test"],
    }
    return {
        "status": "completed",
        "decision": decision,
        "error": None,
        "latency_seconds": 0.1,
        "tool_usage": {
            "search_calls": 1,
            "candidate_detail_calls": 1,
            "comparison_agent_calls": 1,
            "terminated_without_search": False,
        },
        "token_usage": {"input_tokens": 100, "output_tokens": 20},
        "search_results": [],
        "provenance": {"events": []},
    }


def _prepared_and_indexed(tmp_path: Path):
    config = _config(tmp_path)
    _write_stage07_and_test_manifest(config)
    prepare_prompt_optimization(config)
    client = QdrantClient(":memory:")
    index_prompt_optimization(
        config,
        embedding_client=FakeEmbeddings(),
        qdrant_client=client,
    )
    return config, client


def test_optimization_splits_are_deterministic_and_study_disjoint(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    _write_stage07_and_test_manifest(config)
    first = prepare_prompt_optimization(config)
    second = prepare_prompt_optimization(config)
    assert first["split_study_ids"] == second["split_study_ids"]
    train = set(first["split_study_ids"]["train"])
    validation = set(first["split_study_ids"]["validation"])
    test = {"study:multi-0", "study:multi-1", "study:singleton-0"}
    assert len(train) == 3
    assert len(validation) == 2
    assert first["split_summaries"]["validation"]["multi_publication_study_count"] == 1
    assert first["split_summaries"]["validation"]["singleton_study_count"] == 1
    assert not train & validation
    assert not test & (train | validation)


def test_sweep_failures_mix_with_successes_without_shrinking_search_corpus(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    _write_stage07_and_test_manifest(config)
    config = replace(
        config,
        prompt_optimization=replace(
            config.prompt_optimization,
            name="hard-mix",
            source_sample="sweep",
            source_run="sweep-run",
            train_studies=4,
            validation_studies=2,
        ),
    )
    source_dir = config.paths.work_dir / "samples" / "sweep"
    run_dir = config.runs_dir / "sweep-run"
    studies = []
    publications = []
    queries = []
    cases = []
    for existing in (True, False):
        for index in range(4):
            study_id = f"study:{'existing' if existing else 'new'}-{index}"
            publication_ids = [f"pmid:{study_id}:{number}" for number in range(2 if existing else 1)]
            studies.append({"study_id": study_id, "publication_ids": publication_ids})
            publications.extend(
                {"publication_id": publication_id, "title": study_id}
                for publication_id in publication_ids
            )
            query_id = f"query:{publication_ids[-1]}"
            queries.append({
                "query_id": query_id,
                "query_publication_id": publication_ids[-1],
                "source_study_id": study_id,
                "expected_study_id": study_id if existing else None,
                "expected_decision": "match_existing" if existing else "create_new",
                "study_publication_count": len(publication_ids),
                "query_year": 2000 + index,
                "category_ids": ["mental"],
            })
            cases.append({
                "query_id": query_id,
                "expected_decision": "match_existing" if existing else "create_new",
                "outcome": "missed_existing_study" if existing and index < 2
                else "false_match" if not existing and index < 2 else "correct",
            })
    write_json(source_dir / "manifest.json", {"selected_study_ids": [s["study_id"] for s in studies]})
    write_jsonl(source_dir / "study_profiles.jsonl", studies)
    write_jsonl(source_dir / "publication_profiles.jsonl", publications)
    write_jsonl(source_dir / "benchmark_queries.jsonl", queries)
    write_jsonl(run_dir / "diagnostic_cases.jsonl", cases)

    first = prepare_prompt_optimization(config)
    second = prepare_prompt_optimization(config)
    assert first == second
    assert first["source_failure_count"] == 4
    assert first["index_corpus_study_count"] == 8
    assert first["split_summaries"]["train"]["seed_outcomes"]["correct"] == 2
    assert len(first["split_study_ids"]["train"]) == 4
    assert len(first["split_study_ids"]["validation"]) == 2
    assert not set(first["split_study_ids"]["train"]) & set(
        first["split_study_ids"]["validation"]
    )
    for split, expected_queries in (("train", 4), ("validation", 2)):
        split_dir = config.optimization_dataset_dir / split
        assert len(list(read_jsonl(split_dir / "benchmark_queries.jsonl"))) == expected_queries
        assert len(list(read_jsonl(split_dir / "study_profiles.jsonl"))) == 8
    with (run_dir / "diagnostic_cases.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="Sweep source changed"):
        index_prompt_optimization(config, qdrant_client=QdrantClient(":memory:"))


def test_single_size_setting_scales_and_preserves_study_disjointness(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config.config_path.write_text(
        config.config_path.read_text(encoding="utf-8").replace(
            "train_studies = 3\nvalidation_studies = 2",
            "optimization_studies = 10\nvalidation_fraction = 0.2",
        ),
        encoding="utf-8",
    )
    config = load_config(config.config_path)
    assert config.prompt_optimization.total_studies == 10
    assert config.prompt_optimization.train_studies == 8
    assert config.prompt_optimization.validation_studies == 2
    _write_stage07_and_test_manifest(config)
    manifest = prepare_prompt_optimization(config)
    assert manifest["requested_optimization_study_count"] == 10
    assert len(manifest["split_study_ids"]["train"]) == 8
    assert len(manifest["split_study_ids"]["validation"]) == 2
    assert manifest["split_summaries"]["validation"]["multi_publication_study_count"] == 1
    assert not set(manifest["split_study_ids"]["train"]) & set(
        manifest["split_study_ids"]["validation"]
    )


def test_optimization_size_rejects_conflicting_and_empty_splits(tmp_path: Path) -> None:
    config = _config(tmp_path)
    original = config.config_path.read_text(encoding="utf-8")
    config.config_path.write_text(
        original.replace("validation_studies = 2", "optimization_studies = 10"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not both"):
        load_config(config.config_path)
    config.config_path.write_text(
        original.replace(
            "train_studies = 3\nvalidation_studies = 2",
            "optimization_studies = 2\nvalidation_fraction = 0.01",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="at least one study"):
        load_config(config.config_path)
    config.config_path.write_text(
        original.replace(
            "validation_existing_fraction = 0.5",
            "validation_existing_fraction = 0.01",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="validation_existing_fraction"):
        load_config(config.config_path)


def test_optimization_indexes_use_separate_collections(tmp_path: Path) -> None:
    config, _ = _prepared_and_indexed(tmp_path)
    summary = read_json(config.optimization_dataset_dir / "index_summary.json")
    train_name = summary["splits"]["train"]["collection_name"]
    validation_name = summary["splits"]["validation"]["collection_name"]
    assert train_name != validation_name
    assert train_name != collection_name(config)
    assert summary["splits"]["train"]["optimization_eligible_query_count"] == 3
    assert summary["splits"]["validation"]["optimization_eligible_query_count"] == 2
    assert summary["splits"]["validation"]["validation_class_balance"] == {
        "existing_before_balance": 1,
        "new_before_balance": 1,
        "existing_selected": 1,
        "new_selected": 1,
    }


def test_validation_remains_balanced_after_retrieval_exclusions() -> None:
    queries = {
        f"q{index}": {
            "expected_decision": "match_existing" if index < 2 else "create_new"
        }
        for index in range(6)
    }
    examples = [
        {
            "example_id": f"validation:q{index}",
            "query_id": f"q{index}",
            "optimization_eligible": True,
            "exclusion_reason": None,
        }
        for index in range(6)
    ]
    summary = _balance_validation_examples(
        examples, queries, existing_fraction=0.5, seed="fixed"
    )
    assert summary == {
        "existing_before_balance": 2,
        "new_before_balance": 4,
        "existing_selected": 2,
        "new_selected": 2,
    }
    assert sum(row["optimization_eligible"] for row in examples) == 4
    assert sum(
        row["exclusion_reason"] == "validation_class_balance_reserve"
        for row in examples
    ) == 2


def test_validation_summary_exposes_both_decision_types_and_false_matches() -> None:
    examples = [
        {"example_id": f"validation:q{index}", "query_id": f"q{index}"}
        for index in range(4)
    ]
    queries = {
        f"q{index}": {
            "expected_decision": "match_existing" if index < 2 else "create_new"
        }
        for index in range(4)
    }
    records = [
        {
            "candidate_sha256": "candidate",
            "split": "validation",
            "example_id": example["example_id"],
            "diagnosis": {"outcome": outcome},
        }
        for example, outcome in zip(
            examples,
            ("correct", "missed_existing_study", "correct", "false_match"),
        )
    ]
    metrics = _validation_class_metrics(
        records, candidate_sha256="candidate", examples=examples, queries=queries
    )
    assert metrics is not None
    assert metrics["existing_study_accuracy"] == 0.5
    assert metrics["new_study_accuracy"] == 0.5
    assert metrics["balanced_exact_accuracy"] == 0.5
    assert metrics["false_match_rate_among_new"] == 0.5
    assert _validation_class_metrics(
        records[:-1], candidate_sha256="candidate", examples=examples, queries=queries
    ) is None


def test_gepa_loader_ids_are_split_namespaced() -> None:
    train = _ExampleLoader([{"example_id": "train:query:1", "query_id": "query:1"}])
    validation = _ExampleLoader([
        {"example_id": "validation:query:1", "query_id": "query:1"}
    ])
    assert set(train.all_ids()).isdisjoint(validation.all_ids())
    assert train.fetch(train.all_ids())[0]["query_id"] == "query:1"
    assert validation.fetch(validation.all_ids())[0]["query_id"] == "query:1"
    with pytest.raises(ValueError, match="must be unique"):
        _ExampleLoader([
            {"example_id": "train:query:1"},
            {"example_id": "train:query:1"},
        ])


def test_index_rejects_prepared_sample_from_different_config(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _write_stage07_and_test_manifest(config)
    prepare_prompt_optimization(config)
    config.config_path.write_text(
        config.config_path.read_text(encoding="utf-8").replace(
            "train_studies = 3", "train_studies = 4"
        ),
        encoding="utf-8",
    )
    changed = load_config(config.config_path)
    with pytest.raises(ValueError, match="different config"):
        index_prompt_optimization(
            changed,
            embedding_client=FakeEmbeddings(),
            qdrant_client=QdrantClient(":memory:"),
        )


def test_optimization_rejects_index_for_reprepared_sample(tmp_path: Path) -> None:
    config, client = _prepared_and_indexed(tmp_path)
    manifest_path = config.optimization_dataset_dir / "manifest.json"
    manifest = read_json(manifest_path)
    manifest["seed"] = "different-sample"
    write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="re-prepare and re-index"):
        run_prompt_optimization(
            config,
            run_id="stale-index",
            optimizer=lambda **_: None,
            model=object(),
            qdrant_client=client,
            query_runner=_fake_query_runner,
        )
    assert not (config.optimization_runs_dir / "stale-index").exists()


def test_held_out_evaluation_selects_seed_or_best_prompt(
    tmp_path: Path, monkeypatch
) -> None:
    config = _config(tmp_path)
    optimization_dir = config.optimization_runs_dir / "candidate"
    optimization_dir.mkdir(parents=True)
    (optimization_dir / "seed_prompt.txt").write_text("seed", encoding="utf-8")
    (optimization_dir / "best_prompt.txt").write_text("best", encoding="utf-8")
    write_json(
        optimization_dir / "provenance_manifest.json",
        {"config_hash": config.config_hash},
    )
    write_json(optimization_dir / "optimization_summary.json", {"run_id": "candidate"})
    seen: list[str] = []

    def fake_run_sample(_, *, manager_prompt, run_id, **kwargs):
        seen.append(manager_prompt)
        return {"run_id": run_id}

    monkeypatch.setattr("study_matcher.prompt_optimization.run_sample", fake_run_sample)
    seed = evaluate_optimized_prompt(
        config, optimization_run="candidate", run_id="seed-eval", prompt_variant="seed"
    )
    best = evaluate_optimized_prompt(
        config, optimization_run="candidate", run_id="best-eval", prompt_variant="best"
    )
    assert seen == ["seed", "best"]
    assert seed["prompt_optimization_variant"] == "seed"
    assert best["prompt_optimization_variant"] == "best"
    write_json(
        optimization_dir / "provenance_manifest.json", {"config_hash": "other"}
    )
    with pytest.raises(ValueError, match="different matcher config"):
        evaluate_optimized_prompt(
            config, optimization_run="candidate", prompt_variant="best"
        )


def test_prompt_guardrails_reject_identifiers_confidence_and_excess_length() -> None:
    assert validate_manager_prompt(
        "Always match study:secret", max_chars=1000, forbidden_identifiers=["study:secret"]
    )
    assert validate_manager_prompt(
        "Return a confidence score.", max_chars=1000
    ) == ["candidate prompt requests a confidence value"]
    assert validate_manager_prompt(
        "Provide high-confidence evidence before matching.", max_chars=1000
    ) == []
    assert validate_manager_prompt(
        "If needed, provide a confidence value.", max_chars=1000
    ) == ["candidate prompt requests a confidence value"]
    assert validate_manager_prompt("x" * 1001, max_chars=1000)


def test_evaluator_scores_and_deidentifies_reflection_feedback(tmp_path: Path) -> None:
    config, client = _prepared_and_indexed(tmp_path)
    run_dir = config.optimization_runs_dir / "evaluator"
    evaluator = PromptOptimizationEvaluator(
        config,
        run_dir,
        model=object(),
        qdrant_client=client,
        query_runner=_fake_query_runner,
    )
    example = next(
        row
        for row in read_jsonl(
            config.optimization_dataset_dir / "train" / "optimization_examples.jsonl"
        )
        if row["optimization_eligible"]
    )
    score, side_info = evaluator(MANAGER_PROMPT, example)
    assert score == 1.0
    reflected = json.dumps(side_info)
    assert "study:" not in reflected
    assert "pmid:" not in reflected
    assert len(list(read_jsonl(run_dir / "metric_evaluations.jsonl"))) == 1


def test_balanced_validation_scores_always_create_new_as_half(tmp_path: Path) -> None:
    config, client = _prepared_and_indexed(tmp_path)

    def always_new(*args, **kwargs):
        result = _fake_query_runner(*args, **kwargs)
        result["decision"]["decision"] = "create_new"
        result["decision"]["matched_study_id"] = None
        return result

    evaluator = PromptOptimizationEvaluator(
        config,
        config.optimization_runs_dir / "always-new",
        model=object(),
        qdrant_client=client,
        query_runner=always_new,
    )
    examples = [
        row
        for row in read_jsonl(
            config.optimization_dataset_dir / "validation" / "optimization_examples.jsonl"
        )
        if row["optimization_eligible"]
    ]
    scores = [evaluator(MANAGER_PROMPT, example)[0] for example in examples]
    assert sorted(scores) == [0.0, 1.0]
    assert sum(scores) / len(scores) == 0.5


def test_fake_gepa_run_writes_prompt_lineage_provenance_and_cost(tmp_path: Path) -> None:
    config, client = _prepared_and_indexed(tmp_path)

    class FakeResult:
        best_candidate = MANAGER_PROMPT + "\nInspect plausible candidates before finalizing."
        val_aggregate_scores = [1.0]
        best_idx = 0
        num_candidates = 1
        total_metric_calls = 1

        def to_dict(self):
            return {
                "candidates": [{"candidate": self.best_candidate}],
                "parents": [[None]],
                "val_aggregate_scores": [1.0],
            }

    def fake_optimizer(*, evaluator, dataset, **kwargs):
        evaluator(MANAGER_PROMPT, dataset.fetch(dataset.all_ids()[:1])[0])
        return FakeResult()

    summary = run_prompt_optimization(
        config,
        run_id="offline-test",
        reflection_minibatch_size=32,
        optimizer=fake_optimizer,
        model=object(),
        qdrant_client=client,
        query_runner=_fake_query_runner,
    )
    run_dir = config.optimization_runs_dir / "offline-test"
    assert summary["candidate_count"] == 1
    assert summary["held_out_test_evaluated"] is False
    assert (run_dir / "best_prompt.txt").read_text(encoding="utf-8").endswith(
        "Inspect plausible candidates before finalizing."
    )
    assert read_json(run_dir / "gepa_result.json")["parents"] == [[None]]
    assert read_json(run_dir / "provenance_manifest.json")["engine"]["reflection_minibatch_size"] == 32
    assert read_json(run_dir / "cost_estimate.json")["task_model"]["llm"][
        "input_tokens"
    ] == 100


def test_manager_only_optimization_uses_saved_seed_and_rejects_disabled_component(tmp_path: Path) -> None:
    from study_matcher.agent import MANAGER_ONLY_CONTRACT
    config, client = _prepared_and_indexed(tmp_path)
    config = replace(config, agent=replace(config.agent, comparison_enabled=False))
    seed_path = tmp_path / "prior-winner.txt"
    seed_path.write_text(MANAGER_PROMPT + "\nInspect the plausible candidates.")
    expected = seed_path.read_text() + "\n\n" + MANAGER_ONLY_CONTRACT

    def optimizer(*, seed_candidate, evaluator, dataset, **kwargs):
        assert seed_candidate == expected
        evaluator(seed_candidate, dataset.fetch(dataset.all_ids()[:1])[0])
        return SimpleNamespace(best_candidate=seed_candidate, val_aggregate_scores=[1.0], best_idx=0,
                               total_metric_calls=1, num_candidates=1,
                               to_dict=lambda: {"candidates": [{"candidate": seed_candidate}], "parents": [[None]], "val_aggregate_scores": [1.0]})

    summary = run_prompt_optimization(config, run_id="direct-seed", seed_prompt_path=seed_path,
        optimizer=optimizer, model=object(), qdrant_client=client, query_runner=_fake_query_runner)
    run_dir = config.optimization_runs_dir / "direct-seed"
    assert (run_dir / "seed_prompt.txt").read_text() == expected
    assert summary["seed_prompt_sha256"] == hashlib.sha256(expected.encode()).hexdigest()
    assert read_json(run_dir / "provenance_manifest.json")["comparison_enabled"] is False
    with pytest.raises(ValueError, match="disabled"):
        run_prompt_optimization(config, components=("manager", "comparison"))


def test_rich_feedback_preserves_evidence_and_alias_identity(tmp_path: Path) -> None:
    publication = {"publication_id": "pmid:111", "title": "Query trial", "abstract": "Registry NCT12345678; cohort recruited in 2010"}
    query = {"query_publication_id": "pmid:111", "expected_study_id": "study:target", "expected_decision": "match_existing"}
    result = {"decision": {"decision": "create_new"}, "provenance": {"events": [{
        "event_type": "tool_execution", "details": {"tool": "compare_candidate_studies", "result": {
            "study_id": "study:target", "evidence": "NCT12345678 supports this link; cohort recruited in 2010",
        }},
    }]}}
    context = {"studies": {"study:target": {"publication_ids": ["pmid:111", "pmid:222"]}}, "publications": {"pmid:222": {"title": "Companion", "abstract": "NCT12345678 follow-up"}}}
    text = evidence_feedback(publication=publication, query=query, result=result,
        case={"evidence": {"target_rank": 4}}, context=context,
        forbidden_identifiers=["pmid:111", "pmid:222", "study:target", "NCT12345678"], max_chars=12000,
        reviewed_note={"label_status": "confirmed", "analysis": "Same cohort, follow-up report"})
    payload = json.loads(text)
    assert "cohort recruited in 2010" in text
    assert "Same cohort, follow-up report" in text
    assert "Companion" in text
    assert "NCT12345678" not in text and "pmid:" not in text and "study:target" not in text
    assert payload["expected"]["study_id"] == payload["comparison_evidence"][0]["result"]["study_id"]
    # The same registry value must retain the same alias in different publications.
    registry_alias = payload["query_publication"]["abstract"].split()[1].rstrip(";")
    assert registry_alias in payload["reference_companion_publications"][0]["abstract"]
    short = evidence_feedback(publication={**publication, "abstract": "long " * 5000}, query=query,
        result=result, case={}, context=context, forbidden_identifiers=["pmid:111", "study:target", "NCT12345678"],
        max_chars=2000, reviewed_note=None)
    assert len(short) <= 2000


def test_rich_feedback_is_training_only_and_persisted(tmp_path: Path) -> None:
    config, client = _prepared_and_indexed(tmp_path)
    evaluator = PromptOptimizationEvaluator(config, config.optimization_runs_dir / "rich", model=object(),
        qdrant_client=client, query_runner=_fake_query_runner)
    for split in ("train", "validation"):
        example = next(read_jsonl(config.optimization_dataset_dir / split / "optimization_examples.jsonl"))
        _, feedback = evaluator(MANAGER_PROMPT, example)
        assert ("task_visible" in feedback) == (split == "train")
    records = list(read_jsonl(evaluator.records_path))
    assert records[0]["reflection_feedback"]["task_visible"]
    assert read_json(evaluator.run_dir / records[0]["feedback_projection_receipt"])["verification"]["verified"]
    assert "evidence_excerpt" not in records[1]["reflection_feedback"]
    for record in records:
        trace = read_json(evaluator.records_path.parent / record["trace_path"])
        assert trace["result"]["decision"]
        assert trace["manager_prompt"] == MANAGER_PROMPT
    evaluator.config = replace(config, prompt_optimization=replace(config.prompt_optimization, feedback_mode="legacy_evidence"))
    legacy_example = next(read_jsonl(config.optimization_dataset_dir / "train" / "optimization_examples.jsonl"))
    _, legacy_feedback = evaluator(MANAGER_PROMPT, legacy_example)
    assert isinstance(legacy_feedback["evidence_excerpt"], str)
    evaluator.config = replace(config, prompt_optimization=replace(config.prompt_optimization, feedback_mode="summary"))
    train_example = next(read_jsonl(config.optimization_dataset_dir / "train" / "optimization_examples.jsonl"))
    _, summary_feedback = evaluator(MANAGER_PROMPT, train_example)
    assert "evidence_excerpt" not in summary_feedback


def test_reviewed_feedback_rejects_validation_unreviewed_and_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "notes.jsonl"
    row = {"query_id": "train-q", "review_status": "reviewed", "label_status": "uncertain", "analysis": "Possible reference error"}
    write_jsonl(path, [row])
    assert load_reviewed_feedback(path, {"train-q"})["train-q"]["label_status"] == "uncertain"
    with pytest.raises(ValueError, match="only to eligible training"):
        load_reviewed_feedback(path, {"other-q"})
    write_jsonl(path, [{**row, "review_status": "automatic"}])
    with pytest.raises(ValueError, match="review_status"):
        load_reviewed_feedback(path, {"train-q"})
    write_jsonl(path, [row, row])
    with pytest.raises(ValueError, match="Duplicate"):
        load_reviewed_feedback(path, {"train-q"})


def test_reflection_context_describes_real_limits_and_score(tmp_path: Path) -> None:
    config = _config(tmp_path)
    context = reflection_context(config)
    assert context["limits"]["manager_steps"] == 12
    assert context["limits"]["max_top_k"] == 5
    assert context["tools"]["search_arguments"] == ["rationale", "top_k", "page"]
    assert "NOT exact accuracy" in context["objective"]
    assert failure_scope({"primary_cause": "comparison_failure"})["layer"] == "comparison"
    paired_scope = failure_scope({"primary_cause": "comparison_failure"}, comparison_optimizable=True)
    assert "comparison-component proposal" in paired_scope["guidance"]
    assert "separate comparison experiment" not in paired_scope["guidance"]
    assert failure_scope({"primary_cause": "benchmark_or_data_failure"})["layer"] == "data_or_reference"
    assert validate_manager_prompt(MANAGER_PROMPT + " CASE_ID_7", max_chars=4000)


def test_recorded_reflection_separates_hypothesis_and_rejects_bad_output(tmp_path: Path) -> None:
    pytest.importorskip("gepa")
    candidate = {"current_candidate": MANAGER_PROMPT}
    feedback = {"current_candidate": [{"split": "train", "outcome": "missed_existing_study"}]}
    response = {"failure_pattern": "Rejected supported target", "proposed_change": "Check contradictions",
        "expected_effect": "Recover supported matches", "regression_risk": "False support", "preserve": "Inspect candidates",
        "prompt": MANAGER_PROMPT + "\nCheck explicit contradictions."}
    reflector = RecordedReflection(lambda prompt: json.dumps(response), reflection_context(_config(tmp_path)), tmp_path)
    proposal, _ = reflector.reflect(candidate, feedback, ["current_candidate"])
    assert proposal.new_texts["current_candidate"] == response["prompt"]
    record = next(read_jsonl(tmp_path / "proposal_hypotheses.jsonl"))
    assert record["hypothesis"]["regression_risk"] == "False support"
    assert "failure_pattern" not in proposal.new_texts["current_candidate"]
    reflector.lm = lambda prompt: "not JSON"
    bad, _ = reflector.reflect(candidate, feedback, ["current_candidate"])
    assert bad.new_texts == candidate
    assert list(read_jsonl(tmp_path / "proposal_hypotheses.jsonl"))[-1]["status"] == "invalid_reflection_output"
    with pytest.raises(ValueError, match="Validation/test"):
        reflector.reflect(candidate, {"current_candidate": [{"split": "validation"}]}, ["current_candidate"])


@pytest.mark.parametrize("paired", [False, True])
def test_replay_rejects_regression_and_charges_budget(tmp_path: Path, paired: bool) -> None:
    examples = [{"example_id": f"train:{i}", "query_id": str(i), "split": "train"} for i in range(5)]
    parent = {"manager": "unchanged", "comparison": "parent"} if paired else "parent"
    child = {"manager": "unchanged", "comparison": "child"} if paired else "child"
    calls = []
    def evaluate(prompt, example, *, evaluation_phase):
        calls.append((prompt, example["example_id"], evaluation_phase))
        return (0.0 if prompt == child and example["example_id"] == "train:0" else 1.0), {}
    gate = TrainingRegressionAcceptance(SimpleNamespace(evaluate=evaluate), examples, tmp_path,
        size=2, max_regressions=0, budget=100, validation_size=2, workers=2, seed="test")
    gate.fixes.add("train:0")
    gate.successes.add("train:1")
    state = SimpleNamespace(i=1, total_num_evals=10, program_candidates=[parent if paired else {"current_candidate": parent}])
    state.increment_evals = lambda n: setattr(state, "total_num_evals", state.total_num_evals + n)
    proposal = SimpleNamespace(subsample_indices=["train:2"], subsample_scores_before=[0.0],
        subsample_scores_after=[1.0], parent_program_ids=[0], candidate=child if paired else {"current_candidate": child})
    assert gate.should_accept(proposal, state) is False
    assert state.total_num_evals == 14
    assert len(calls) == 4
    assert {call[1] for call in calls} == {"train:0", "train:1"}
    decision = next(read_jsonl(tmp_path / "proposal_decisions.jsonl"))
    assert decision["replay"]["regressed_ids"] == ["train:0"]
    assert decision["reason"] == "replay_regression"
    assert decision["changed_components"] == (["comparison"] if paired else ["manager"])
    assert decision["candidate_sha256"] == candidate_hash(child)
    assert "train:2" not in gate.fixes
    # With equal replay outcomes the same minibatch improvement is accepted.
    gate.evaluator = SimpleNamespace(evaluate=lambda *args, **kwargs: (1.0, {}))
    assert gate.should_accept(proposal, state) is True
    assert "train:2" in gate.fixes
    gate.budget = 15
    assert gate.should_accept(proposal, state) is False
    assert len(calls) == 4  # no hidden calls after budget exhaustion
    proposal.subsample_indices = ["validation:2"]
    with pytest.raises(ValueError, match="Non-training"):
        gate.should_accept(proposal, state)


def test_replay_off_adds_no_calls_and_tracks_accepted_fixes(tmp_path: Path) -> None:
    examples = [{"example_id": "train:1", "split": "train"}]
    gate = TrainingRegressionAcceptance(None, examples, tmp_path, size=0, max_regressions=0,
        budget=10, validation_size=2, workers=1, seed="test")
    state = SimpleNamespace(i=0, program_candidates=[{"current_candidate": "parent"}])
    proposal = SimpleNamespace(subsample_indices=["train:1"], subsample_scores_before=[0.0],
        subsample_scores_after=[1.0], parent_program_ids=[0], candidate={"current_candidate": "child"})
    assert gate.should_accept(proposal, state)
    assert gate.fixes == {"train:1"}


@pytest.mark.parametrize("analysis_enabled", [False, True])
def test_real_gepa_with_fake_models_writes_auditable_proposals(tmp_path: Path, monkeypatch, analysis_enabled: bool) -> None:
    pytest.importorskip("gepa")
    config, client = _prepared_and_indexed(tmp_path)
    config = replace(config, prompt_optimization=replace(config.prompt_optimization,
        max_metric_calls=50, max_candidate_proposals=1, reflection_minibatch_size=3, skip_perfect_score=False))
    replacement = MANAGER_PROMPT + "\nCheck explicit contradictions before rejecting a supported match."
    class FakeLM:
        total_tokens_in = 12
        total_tokens_out = 10
        total_cost = 0.0
        def __init__(self, *args, **kwargs):
            pass
        def __call__(self, prompt):
            if isinstance(prompt, list) and prompt[0]["content"].startswith("You are a failure analyst"):
                return json.dumps({"action": "finish", "findings": [], "preserve": [],
                                   "uncertainties": ["No case artifacts inspected in this integration test."]})
            return json.dumps({"failure_pattern": "missed match", "proposed_change": "check evidence",
                "expected_effect": "recover matches", "regression_risk": "false support", "preserve": "inspection", "prompt": replacement})
    monkeypatch.setattr("gepa.lm.LM", FakeLM)
    def runner(*args, **kwargs):
        result = _fake_query_runner(*args, **kwargs)
        if kwargs["manager_prompt"] == MANAGER_PROMPT:
            result["decision"].update(decision="create_new", matched_study_id=None)
        return result
    summary = run_prompt_optimization(config, run_id="real-gepa-fake-model", model=object(), failure_analysis_enabled=analysis_enabled,
        qdrant_client=client, query_runner=runner)
    run_dir = config.optimization_runs_dir / "real-gepa-fake-model"
    assert summary["best_prompt_sha256"] == hashlib.sha256(replacement.encode()).hexdigest()
    assert summary["best_validation_class_metrics"]["exact_assignment_accuracy"] == 1.0
    assert next(read_jsonl(run_dir / "proposal_decisions.jsonl"))["accepted"] is True
    assert next(read_jsonl(run_dir / "proposal_hypotheses.jsonl"))["hypothesis"]["failure_pattern"]
    assert read_json(run_dir / "reflection_context.json")["limits"]["manager_steps"] == 12
    records = list(read_jsonl(run_dir / "metric_evaluations.jsonl"))
    assert summary["total_metric_calls"] == len(records)
    assert read_json(run_dir / "provenance_manifest.json")["engine"]["failure_analysis_enabled"] is analysis_enabled
    assert summary["estimated_cost"]["failure_analysis_model"]["enabled"] is analysis_enabled
    if analysis_enabled:
        report = read_json(run_dir / "failure_analysis/001/report.json")
        assert report["status"] == "complete"
        assert report["counts"]["observed_training_cases"] > 0
        assert report["counts"]["eligible_training_cases"] == len(list(read_jsonl(config.optimization_dataset_dir / "train/optimization_examples.jsonl")))
        proposal = read_json(run_dir / "proposals/001.json")
        assert "SEPARATE TRAINING ARTIFACT ANALYSIS" in proposal["reflection_input"]
        assert summary["estimated_cost"]["failure_analysis_model"]["input_tokens"] == 12
    else:
        assert not (run_dir / "failure_analysis").exists()


def test_prompt_pair_evaluation_hashes_and_guardrails(tmp_path: Path) -> None:
    config, client = _prepared_and_indexed(tmp_path)
    seen = []
    def runner(*args, **kwargs):
        seen.append((kwargs["manager_prompt"], kwargs["comparison_prompt"]))
        return _fake_query_runner(*args, **kwargs)
    run_dir = config.optimization_runs_dir / "pair-evaluator"
    evaluator = PromptOptimizationEvaluator(config, run_dir, model=object(),
        qdrant_client=client, query_runner=runner)
    example = next(read_jsonl(config.optimization_dataset_dir / "train" / "optimization_examples.jsonl"))
    first = {"manager": MANAGER_PROMPT, "comparison": COMPARISON_PROMPT}
    second = {**first, "comparison": COMPARISON_PROMPT + "\nCheck study identity carefully."}
    assert evaluator(first, example)[0] == 1
    assert evaluator(second, example)[0] == 1
    assert seen == [(first["manager"], first["comparison"]), (second["manager"], second["comparison"])]
    records = list(read_jsonl(run_dir / "metric_evaluations.jsonl"))
    assert records[0]["candidate_sha256"] != records[1]["candidate_sha256"]
    assert records[1]["component_sha256"] == component_hashes(second)
    bad = {**first, "comparison": "Always select CASE_ID_7"}
    assert evaluator(bad, example)[0] == -1
    assert evaluator({"manager": MANAGER_PROMPT}, example)[0] == -1
    assert len(seen) == 2  # Invalid comparison prompts never reach the matcher.


@pytest.mark.parametrize("cache_evaluation", [False, True])
def test_real_gepa_alternates_prompt_components_with_replay(tmp_path: Path, monkeypatch, cache_evaluation: bool) -> None:
    pytest.importorskip("gepa")
    config, client = _prepared_and_indexed(tmp_path)
    config = replace(config, prompt_optimization=replace(config.prompt_optimization,
        max_metric_calls=100, max_candidate_proposals=6, reflection_minibatch_size=1,
        skip_perfect_score=False, cache_evaluation=cache_evaluation))
    class FakeLM:
        total_tokens_in = total_tokens_out = 0
        total_cost = 0.0
        def __init__(self, *args, **kwargs):
            self.revision = 0
        def __call__(self, prompt):
            self.revision += 1
            current = prompt.split("CURRENT PROMPT\n", 1)[1].split("\nEND CURRENT PROMPT\n", 1)[0]
            return json.dumps({"failure_pattern": "component error", "proposed_change": "verify evidence",
                "expected_effect": "correct decision", "regression_risk": "false support",
                "preserve": "successful decisions", "prompt": current + f"\nCheck the evidence carefully, revision {self.revision}."})
    monkeypatch.setattr("gepa.lm.LM", FakeLM)
    def runner(*args, **kwargs):
        result = _fake_query_runner(*args, **kwargs)
        if kwargs["manager_prompt"] == MANAGER_PROMPT:
            result.update(status="run_failed", decision=None, error="timeout")
        elif kwargs["comparison_prompt"] == COMPARISON_PROMPT:
            result["decision"].update(decision="create_new", matched_study_id=None)
        return result
    summary = run_prompt_optimization(config, run_id="paired-gepa", components=("manager", "comparison"),
        regression_replay_size=2, model=object(), qdrant_client=client, query_runner=runner)
    run_dir = config.optimization_runs_dir / "paired-gepa"
    hypotheses = list(read_jsonl(run_dir / "proposal_hypotheses.jsonl"))
    assert {row["component"] for row in hypotheses} == {"manager", "comparison"}
    decisions = list(read_jsonl(run_dir / "proposal_decisions.jsonl"))
    assert all(len(row["changed_components"]) == 1 for row in decisions)
    assert summary["best_validation_class_metrics"]["exact_assignment_accuracy"] == 1.0
    assert summary["regression_replay_evaluation_count"] > 0
    records = list(read_jsonl(run_dir / "metric_evaluations.jsonl"))
    # GEPA's adapter may serve repeated training requests from its cache while
    # the engine still charges them to the budget. Replay always calls freshly.
    assert summary["total_metric_calls"] >= len(records)
    if not cache_evaluation:
        assert summary["total_metric_calls"] == len(records)
    assert summary["regression_replay_evaluation_count"] == sum(
        row["evaluation_phase"] == "regression_replay" for row in records)
    best = read_json(run_dir / "best_prompts.json")
    assert best["manager"] != MANAGER_PROMPT and best["comparison"] != COMPARISON_PROMPT
    assert summary["best_candidate_sha256"] == candidate_hash(best)
    provenance = read_json(run_dir / "provenance_manifest.json")
    assert provenance["engine"]["regression_replay_size"] == 2
    assert provenance["engine"]["module_selector"] == "round_robin"
    for path in (run_dir / "proposals").glob("*.json"):
        record = read_json(path)
        assert candidate_hash(record["candidate_prompts"]) == record["candidate_sha256"]
        if record["component"] == "comparison":
            assert "no search tools" in record["reflection_input"]
            assert "OTHER FIXED PROMPTS" in record["reflection_input"]


def test_held_out_uses_saved_prompt_pair_and_checks_integrity(tmp_path: Path, monkeypatch) -> None:
    config = _config(tmp_path)
    directory = config.optimization_runs_dir / "paired"
    directory.mkdir(parents=True)
    seed = {"manager": "seed manager", "comparison": "seed comparison"}
    best = {"manager": "best manager", "comparison": "best comparison"}
    for variant, prompts in [("seed", seed), ("best", best)]:
        save_candidate(directory, variant, prompts)
    write_json(directory / "provenance_manifest.json", {"config_hash": config.config_hash,
        "engine": {"components": ["manager", "comparison"]}})
    write_json(directory / "optimization_summary.json", {"seed_component_sha256": component_hashes(seed),
        "best_component_sha256": component_hashes(best)})
    seen = []
    def run(_, *, manager_prompt, comparison_prompt, run_id, **kwargs):
        seen.append({"manager": manager_prompt, "comparison": comparison_prompt})
        return {"run_id": run_id}
    monkeypatch.setattr("study_matcher.prompt_optimization.run_sample", run)
    for variant in ["seed", "best"]:
        evaluate_optimized_prompt(config, optimization_run="paired", prompt_variant=variant, run_id=variant)
    assert seen == [seed, best]
    write_json(directory / "best_prompts.json", {**best, "comparison": "changed"})
    with pytest.raises(ValueError, match="hashes"):
        evaluate_optimized_prompt(config, optimization_run="paired")
    (directory / "best_prompts.json").unlink()
    with pytest.raises(FileNotFoundError, match="pair"):
        evaluate_optimized_prompt(config, optimization_run="paired")


def test_matcher_evaluations_run_concurrently_but_write_in_query_order(
    tmp_path: Path, monkeypatch
) -> None:
    config = _config(tmp_path)
    config = replace(
        config,
        agent=replace(config.agent, evaluation_workers=2),
    )
    publications = [
        {
            "publication_id": publication_id,
            "publication_type": "pubmed_article",
            "embedding_text": publication_id,
            "embedding_eligible": True,
        }
        for publication_id in ("pmid:a", "pmid:b")
    ]
    studies = [
        {"study_id": "study:a", "publication_ids": ["pmid:a"]},
        {"study_id": "study:b", "publication_ids": ["pmid:b"]},
    ]
    queries = [
        {
            "query_id": "query:a",
            "query_publication_id": "pmid:a",
            "expected_decision": "create_new",
            "expected_study_id": None,
            "source_study_id": "study:a",
        },
        {
            "query_id": "query:b",
            "query_publication_id": "pmid:b",
            "expected_decision": "create_new",
            "expected_study_id": None,
            "source_study_id": "study:b",
        },
    ]
    write_jsonl(config.sample_dir / "publication_profiles.jsonl", publications)
    write_jsonl(config.sample_dir / "study_profiles.jsonl", studies)
    write_jsonl(config.sample_dir / "benchmark_queries.jsonl", queries)
    write_json(config.sample_dir / "manifest.json", {"selected_study_ids": []})

    class EmptyStore:
        def publication_payloads(self, publication_ids):
            return {
                "pmid:a": {"publication_id": "pmid:a", "study_id": "study:a"},
                "pmid:b": {"publication_id": "pmid:b", "study_id": "study:b"},
            }

        def search(self, query_publication, *, top_k):
            return []

    barrier = threading.Barrier(2)
    worker_threads: set[str] = set()

    def fake_run_query(config, query_profile, *args, **kwargs):
        worker_threads.add(threading.current_thread().name)
        barrier.wait(timeout=2)
        if query_profile["publication_id"] == "pmid:a":
            time.sleep(0.05)
        return {
            "status": "completed",
            "decision": {
                "decision": "create_new",
                "matched_study_id": None,
                "evidence_publication_ids": [query_profile["publication_id"]],
                "reason_codes": ["no_match"],
            },
            "error": None,
            "latency_seconds": 0.05,
            "tool_usage": {
                "search_calls": 0,
                "candidate_detail_calls": 0,
                "comparison_agent_calls": 0,
                "terminated_without_search": True,
            },
            "token_usage": {},
            "search_results": [],
            "provenance": {"events": []},
        }

    monkeypatch.setattr("study_matcher.runner.run_query", fake_run_query)
    manifest = run_sample(
        config,
        run_id="concurrent",
        resume=False,
        vector_store=EmptyStore(),
        model=object(),
    )
    persisted = list(
        read_jsonl(config.runs_dir / "concurrent" / "predictions.jsonl")
    )
    assert len(worker_threads) == 2
    assert [row["query_id"] for row in persisted] == ["query:a", "query:b"]
    assert manifest["evaluation_workers"] == 2


def test_first_proposal_replay_uses_balanced_training_controls_and_respects_budget(tmp_path):
    examples = [{"example_id": f"train:{i}", "split": "train", "expected_decision": "match_existing" if i % 2 else "create_new"} for i in range(10)]
    calls = []
    def evaluate(prompt, example, **kwargs):
        calls.append((prompt, example["example_id"]))
        return (1.0 if prompt == "parent" else 0.0), {}
    gate = TrainingRegressionAcceptance(SimpleNamespace(evaluate=evaluate), examples, tmp_path,
        size=4, max_regressions=0, budget=100, validation_size=2, workers=1, seed="balanced")
    state = SimpleNamespace(i=0, total_num_evals=4, program_candidates=[{"current_candidate": "parent"}])
    state.increment_evals = lambda n: setattr(state, "total_num_evals", state.total_num_evals + n)
    proposal = SimpleNamespace(subsample_indices=["train:0", "train:1"], subsample_scores_before=[0., 0.],
        subsample_scores_after=[1., 1.], parent_program_ids=[0], candidate={"current_candidate": "child"})
    assert not gate.should_accept(proposal, state)
    record = list(read_jsonl(tmp_path / "proposal_decisions.jsonl"))[-1]
    assert record["reason"] == "replay_regression"
    assert record["replay"]["expected_decision_counts"] == {"match_existing": 2, "create_new": 2}
    assert len(record["replay"]["fresh_control_ids"]) == 4
    assert not set(record["replay"]["example_ids"]) & {"train:0", "train:1"}
    assert len(calls) == 8 and state.total_num_evals == 12
    gate.budget = 13
    assert not gate.should_accept(proposal, state)
    assert len(calls) == 8


def test_enabled_replay_cannot_silently_pass_without_other_training_cases(tmp_path):
    examples = [{"example_id": "train:1", "split": "train"}]
    gate = TrainingRegressionAcceptance(None, examples, tmp_path, size=2, max_regressions=0,
        budget=10, validation_size=2, workers=1, seed="test")
    state = SimpleNamespace(i=0, total_num_evals=2, program_candidates=[{"current_candidate": "parent"}])
    proposal = SimpleNamespace(subsample_indices=["train:1"], subsample_scores_before=[0.],
        subsample_scores_after=[1.], parent_program_ids=[0], candidate={"current_candidate": "child"})
    assert not gate.should_accept(proposal, state)
    assert gate.last_reason == "replay_no_independent_training_cases"


def test_real_gepa_manager_preserves_frozen_comparison(tmp_path, monkeypatch):
    pytest.importorskip('gepa')
    config, client = _prepared_and_indexed(tmp_path)
    config = replace(config, prompt_optimization=replace(config.prompt_optimization,
        max_metric_calls=60, max_candidate_proposals=3, reflection_minibatch_size=1,
        skip_perfect_score=False))
    frozen = COMPARISON_PROMPT + '\nCheck identity using the supplied evidence.'
    path = tmp_path/'frozen.txt'
    path.write_text(frozen)
    class FakeLM:
        def __init__(self, *args, **kwargs): pass
        def __call__(self, request):
            current = request.split('CURRENT PROMPT\n',1)[1].split('\nEND CURRENT PROMPT\n',1)[0]
            return json.dumps(dict(failure_pattern='missed evidence', proposed_change='check evidence',
                expected_effect='correct decisions', regression_risk='false support', preserve='successes',
                prompt=current+'\nInspect the retrieved evidence carefully.'))
    monkeypatch.setattr('gepa.lm.LM',FakeLM)
    seen=[]
    def runner(*args, **kwargs):
        seen.append(kwargs['comparison_prompt'])
        result=_fake_query_runner(*args, **kwargs)
        if kwargs['manager_prompt']==MANAGER_PROMPT:
            result.update(status='run_failed',decision=None,error='timeout')
        return result
    summary=run_prompt_optimization(config,run_id='frozen-comparison',comparison_prompt_path=path,
        model=object(),qdrant_client=client,query_runner=runner)
    root=config.optimization_runs_dir/'frozen-comparison'
    assert seen and set(seen)=={frozen}
    assert read_json(root/'best_prompts.json')['comparison']==frozen

    provenance = read_json(root/'provenance_manifest.json')
    saved_format = provenance['engine']['feedback_format']
    provenance['engine']['feedback_format'] = 'legacy-bounded-v1'
    write_json(root/'provenance_manifest.json', provenance)
    with pytest.raises(ValueError, match='different feedback format'):
        run_prompt_optimization(config, run_id='frozen-comparison', comparison_prompt_path=path,
            model=object(), qdrant_client=client, query_runner=runner, resume=True)
    provenance['engine']['feedback_format'] = saved_format
    write_json(root/'provenance_manifest.json', provenance)
    assert {r['component'] for r in read_jsonl(root/'proposal_hypotheses.jsonl')}=={'manager'}
    assert summary['optimized_components']==['manager']
    resumed=run_prompt_optimization(config,run_id='frozen-comparison',comparison_prompt_path=path,
        model=object(),qdrant_client=client,query_runner=runner,resume=True)
    assert resumed['best_candidate_sha256']==summary['best_candidate_sha256']
    assert read_json(root/'best_prompts.json')['comparison']==frozen


def test_optimization_carries_blocked_embedding_client_into_every_split(tmp_path):
    config,client=_prepared_and_indexed(tmp_path)
    class Blocked:
        def embed_documents(self,texts):raise AssertionError('Paid embedding fallback reached')
        def embed_query(self,text):raise AssertionError('Paid embedding fallback reached')
    blocked=Blocked()
    def optimizer(*,seed_candidate,evaluator,**kwargs):
        assert all(context['store'].embedder is blocked for context in evaluator.contexts.values())
        return SimpleNamespace(best_candidate=seed_candidate,val_aggregate_scores=[1.0],best_idx=0,
            total_metric_calls=0,num_candidates=1,to_dict=lambda:{'candidates':[{'candidate':seed_candidate}],'parents':[[None]],'val_aggregate_scores':[1.0]})
    run_prompt_optimization(config,run_id='blocked-embeddings',optimizer=optimizer,model=object(),
        qdrant_client=client,query_runner=_fake_query_runner,embedding_client=blocked)


def test_safe_main_pause_resume_keeps_full_coverage_and_frozen_prompt(tmp_path,monkeypatch):
    config,client = _prepared_and_indexed(tmp_path)
    config = replace(config,prompt_optimization=replace(config.prompt_optimization,
        max_metric_calls=60,max_candidate_proposals=3,reflection_minibatch_size=1,
        skip_perfect_score=False,require_full_train_coverage=True))
    frozen = tmp_path / 'frozen.txt';frozen.write_text(COMPARISON_PROMPT)
    directory = config.optimization_runs_dir / 'safe-main'
    requested = []
    class FakeLM:
        def __init__(self,*a,**k):pass
        def __call__(self,request):
            if not requested:
                (directory / 'PAUSE').touch();requested.append(True)
            current = request.split('CURRENT PROMPT\n',1)[1].split('\nEND CURRENT PROMPT\n',1)[0]
            return json.dumps(dict(failure_pattern='inspect evidence',proposed_change='check uncertainty',
                expected_effect='better decisions',regression_risk='step budget',preserve='successes',
                prompt=current+'\nInspect uncertainty before deciding.'))
    monkeypatch.setattr('gepa.lm.LM',FakeLM)
    args = dict(run_id='safe-main',comparison_prompt_path=frozen,model=object(),qdrant_client=client,
                query_runner=_fake_query_runner,safe_pause=True)
    paused = run_prompt_optimization(config,**args)
    assert paused['status'] == 'paused' and paused['iterations_completed'] == 1
    assert read_json(directory / 'main_checkpoint.json')['format'] == 'main-agent-resume-v1'
    completed = run_prompt_optimization(config,**args,resume=True)
    assert completed['status'] == 'completed'
    assert completed['training_coverage']['evaluated_count'] == 3
    assert read_json(directory / 'best_prompts.json')['comparison'] == COMPARISON_PROMPT


@pytest.mark.parametrize('tiny_cap', [False, True])
def test_paid_main_reflector_uses_budgeted_transport_and_correct_provenance(tmp_path, monkeypatch, tiny_cap):
    from study_matcher.optimizer_budget import BudgetLedger, BudgetStop
    from study_matcher.optimizer_roles import BudgetedOpenAILM, RoleSettings
    pytest.importorskip('gepa')
    config, client = _prepared_and_indexed(tmp_path)
    config = replace(config, prompt_optimization=replace(config.prompt_optimization,
        max_metric_calls=60, max_candidate_proposals=2, reflection_minibatch_size=1,
        skip_perfect_score=False, failure_analysis_enabled=False,
        reflection_reasoning_effort='high', reflection_max_output_tokens=1024))
    allowance = .000001 if tiny_cap else 5
    ledger = BudgetLedger(tmp_path / 'spending.sqlite3', experiment_id='paid-main-test',
                          total_usd=allowance, alert_usd=min(4,allowance), arm_caps={'main_reflector': allowance})
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        current = kwargs['input'][0]['content'].split('CURRENT PROMPT\n', 1)[1].split('\nEND CURRENT PROMPT\n', 1)[0]
        output = json.dumps({k:'Inspect uncertainty' for k in
            ['failure_pattern','proposed_change','expected_effect','regression_risk','preserve']} |
            {'prompt': current + f'\nCheck evidence at inspection pass {len(calls)}.'})
        usage = {'input_tokens':1000, 'output_tokens':100,
                 'input_tokens_details':{'cached_tokens':0, 'cache_write_tokens':0},
                 'output_tokens_details':{'reasoning_tokens':50}}
        return SimpleNamespace(usage=SimpleNamespace(model_dump=lambda:usage),status='completed',
                               output_text=output,service_tier='default',id='test-response')
    lm = BudgetedOpenAILM(RoleSettings('openai','gpt-6-luna',max_output_tokens=1024),ledger=ledger,
        arm='main_reflector',role='reflection',client=SimpleNamespace(responses=SimpleNamespace(create=create)))
    def no_unbudgeted(*args, **kwargs):
        raise AssertionError('Unbudgeted reflection factory must not run')
    monkeypatch.setattr('study_matcher.comparison_analyst_model.create_reflection_lm',no_unbudgeted)
    def runner(*args, **kwargs):
        result = _fake_query_runner(*args, **kwargs)
        if kwargs['manager_prompt'] == MANAGER_PROMPT:
            result.update(status='run_failed',decision=None,error='timeout')
        return result
    frozen = tmp_path/'paid-fixed.txt';frozen.write_text(COMPARISON_PROMPT)
    if tiny_cap:
        with pytest.raises(BudgetStop):
            run_prompt_optimization(config,run_id='paid-main',comparison_prompt_path=frozen,
                model=object(),qdrant_client=client,query_runner=runner,reflection_lm=lm,safe_pause=True)
        assert calls == []
        assert ledger.snapshot()['accounted_usd'] == 0
        assert read_json(config.optimization_runs_dir/'paid-main/run_status.json')['status'] == 'failed'
        return
    summary = run_prompt_optimization(config,run_id='paid-main',comparison_prompt_path=frozen,
        model=object(),qdrant_client=client,query_runner=runner,reflection_lm=lm,safe_pause=True)
    assert calls and all(k['model']=='openai/gpt-6-luna' and k['reasoning']['effort']=='high' for k in calls)
    assert all(k['store'] is False for k in calls)
    directory = config.optimization_runs_dir/'paid-main'
    provenance = read_json(directory/'provenance_manifest.json')
    assert provenance['reflection_model']=='openai/gpt-6-luna'
    assert provenance['optimizer_roles']['reflection']['provider']=='openrouter'
    assert provenance['optimizer_roles']['reflection']['base_url']=='https://openrouter.ai/api/v1'
    assert provenance['optimizer_roles']['reflection']['budget_settings']['total']==5_000_000_000
    assert summary['estimated_cost']['reflection_model']['model']=='openai/gpt-6-luna'
    assert summary['estimated_cost']['reflection_model']['provider_reported_cost_usd']==ledger.snapshot()['accounted_usd']
    assert read_json(directory/'best_prompts.json')['comparison']==COMPARISON_PROMPT
