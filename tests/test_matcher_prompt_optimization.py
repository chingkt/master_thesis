from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from study_matcher.agent import MANAGER_PROMPT
from study_matcher.config import load_config
from study_matcher.io import read_json, read_jsonl, write_json, write_jsonl
from study_matcher.prompt_optimization import (
    PromptOptimizationEvaluator,
    index_prompt_optimization,
    prepare_prompt_optimization,
    run_prompt_optimization,
    validate_manager_prompt,
)
from study_matcher.runner import run_sample
from study_matcher.vector_store import collection_name


class FakeEmbeddings:
    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [digest[index] / 255 for index in range(3)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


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

[failure_analysis]
audit_top_k = 10
manual_review_all_failures = true

[prompt_optimization]
name = "test-prompt"
seed = "prompt-seed"
train_studies = 3
validation_studies = 2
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
        "new_study_suggestion": None
        if existing
        else {
            "suggested_label": "new study",
            "seed_publication_id": query_profile["publication_id"],
        },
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
    assert not train & validation
    assert not test & (train | validation)


def test_optimization_indexes_use_separate_collections(tmp_path: Path) -> None:
    config, _ = _prepared_and_indexed(tmp_path)
    summary = read_json(config.optimization_dataset_dir / "index_summary.json")
    train_name = summary["splits"]["train"]["collection_name"]
    validation_name = summary["splits"]["validation"]["collection_name"]
    assert train_name != validation_name
    assert train_name != collection_name(config)
    assert summary["splits"]["train"]["optimization_eligible_query_count"] == 3
    assert summary["splits"]["validation"]["optimization_eligible_query_count"] == 2


def test_prompt_guardrails_reject_identifiers_confidence_and_excess_length() -> None:
    assert validate_manager_prompt(
        "Always match study:secret", max_chars=1000, forbidden_identifiers=["study:secret"]
    )
    assert validate_manager_prompt(
        "Return a confidence score.", max_chars=1000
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
        evaluator(MANAGER_PROMPT, dataset[0])
        return FakeResult()

    summary = run_prompt_optimization(
        config,
        run_id="offline-test",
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
    assert read_json(run_dir / "cost_estimate.json")["task_model"]["llm"][
        "input_tokens"
    ] == 100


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
                "new_study_suggestion": {
                    "suggested_label": "new",
                    "seed_publication_id": query_profile["publication_id"],
                },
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
