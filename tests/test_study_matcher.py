from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from qdrant_client import QdrantClient, models

from study_matcher.agent import (
    _bounded_model_messages,
    _candidate_comparison_from_content,
    agent_publication,
    agent_study,
    create_chat_model,
    run_query,
)
from study_matcher.alessandro import load_alessandro_candidates
from study_matcher.aspects import ASPECT_VECTOR_NAMES, aspect_embedding_text
from study_matcher.config import load_config
from study_matcher.dataset import (
    build_alessandro_study_profile,
    build_study_profile,
    build_publication_profile,
    latest_pubmed_publication,
    prepare_mvp_dataset,
    proportional_stratified_sample,
)
from study_matcher.evidence import evidence_coverage_report, read_full_text_evidence
from study_matcher.cost import estimate_cost
from study_matcher.io import read_json, read_jsonl, write_json, write_jsonl
from study_matcher.metrics import evaluate_predictions
from study_matcher.retrieval import (
    PublicationEvidenceIndex,
    group_lexical_hits,
    merge_independent_rankings,
    normalize_doi,
    normalize_registration_id,
    rank_study_results,
)
from study_matcher.cli import _read_query_id_file, evaluate_run
from study_matcher.runner import inspect_query_trace, run_sample
from study_matcher.reports import render_rationale_report
from study_matcher.vector_store import StudyVectorStore, build_index, collection_name, estimate_embedding_tokens, point_id
from study_matcher.visualize import (
    build_case_inspection,
    render_metrics_dashboard,
    select_case_queries,
)
from study_matcher.who import parse_who_html, who_embedding_text


class FakeEmbeddings:
    def __init__(self, dimensions: int = 3) -> None:
        self.dimensions = dimensions

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [digest[index] / 255 for index in range(self.dimensions)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class CountingEmbeddings(FakeEmbeddings):
    def __init__(self, dimensions: int = 3) -> None:
        super().__init__(dimensions)
        self.texts: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.texts.extend(texts)
        return super().embed_documents(texts)


class ScriptedToolModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


class RecordingToolModel(ScriptedToolModel):
    bound_tool_names: list[str] = []
    bound_tool_descriptions: dict[str, str] = {}
    bound_tool_schemas: dict[str, dict] = {}

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        self.bound_tool_names = [str(tool.name) for tool in tools]
        self.bound_tool_descriptions = {
            str(tool.name): str(tool.description) for tool in tools
        }
        self.bound_tool_schemas = {
            str(tool.name): (
                tool.args_schema
                if isinstance(tool.args_schema, dict)
                else tool.args_schema.model_json_schema()
            )
            for tool in tools
            if getattr(tool, "args_schema", None) is not None
        }
        return self


class StubVectorStore:
    def publication_payloads(self, publication_ids):
        return {
            str(publication_id): {
                "publication_id": str(publication_id),
                "study_id": "study:singleton",
            }
            for publication_id in publication_ids
        }

    def search(self, query_publication, *, top_k):
        return [
            {
                "rank": 1,
                "study_id": "study:candidate",
                "score": 0.94,
                "publication_hits": [
                    {
                        "publication_id": "pmid:companion",
                        "publication_type": "pubmed_article",
                        "score": 0.94,
                    }
                ],
            }
        ]

    def search_lexical(self, query_publication, *, top_k):
        return self.search(query_publication, top_k=top_k)

    def search_identifiers(self, query_publication, *, top_k):
        return self.search(query_publication, top_k=top_k)


def _config(tmp_path: Path, *, multi: int = 2, singleton: int = 1):
    config_path = tmp_path / "matcher.toml"
    config_path.write_text(
        f"""
[paths]
final_dir = "final"
work_dir = "work"

[sample]
name = "mvp"
seed = "test-seed"
multi_studies = {multi}
singleton_studies = {singleton}

[embedding]
provider = "fake"
model = "fake-model"
dimensions = 3

[qdrant]
url = "http://localhost:6333"
collection_prefix = "test_matcher"

[agent]
provider = "fake"
model = "fake-model"
max_steps = 12
default_top_k = 10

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
    return load_config(config_path)


def _alessandro_config(
    tmp_path: Path, *, multi: int = 1, singleton: int = 1
):
    config_path = tmp_path / "matcher.alessandro.toml"
    config_path.write_text(
        f"""
[paths]
work_dir = "work"

[dataset]
name = "alessandro"
source = "alessandro_json"
input_path = "studies_dataset.json"
ambiguous_publication_policy = "exclude_affected_studies"

[sample]
name = "alessandro-mvp"
seed = "alessandro-test-seed"
multi_studies = {multi}
singleton_studies = {singleton}

[embedding]
provider = "fake"
model = "fake-model"
dimensions = 3

[qdrant]
url = "http://localhost:6333"
collection_prefix = "alessandro_test"

[agent]
provider = "fake"
model = "fake-model"
max_steps = 12
default_top_k = 10
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return load_config(config_path)


def _alessandro_source() -> list[dict]:
    def publication(report_id: int, year: int, title: str) -> dict:
        return {
            "report_id": report_id,
            "title": title,
            "abstract": f"Abstract for {title}",
            "authors": ["Example A"],
            "year": year,
            "journal": "Example Journal",
        }

    def study(name: str, publications: list[dict]) -> dict:
        return {
            "short_name": name,
            "characteristics": {
                "participants": "120 adults",
                "duration": "12 weeks",
                "interventions": ["Drug A", "Placebo"],
                "outcomes": ["Symptom score"],
                "conditions": ["A - Schizophrenia", "C - Acute"],
            },
            "publications": publications,
        }

    repeated = publication(4, 2004, "Repeated report")
    return [
        study(
            "Ambiguous A",
            [publication(1, 2001, "A first"), publication(2, 2002, "Shared")],
        ),
        study(
            "Ambiguous B",
            [publication(2, 2002, "Shared"), publication(3, 2003, "B second")],
        ),
        study("Deduplicated singleton", [repeated, dict(repeated)]),
        study(
            "Retained multi",
            [publication(5, 2005, "Earlier"), publication(6, 2006, "Latest")],
        ),
        study("Retained singleton", [publication(7, 2007, "Only")]),
    ]


def test_alessandro_adapter_excludes_ambiguous_studies_and_deduplicates(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "studies_dataset.json"
    write_json(source_path, _alessandro_source())
    result = load_alessandro_candidates(source_path)
    statistics = result["statistics"]
    assert statistics == {
        "raw_study_count": 5,
        "raw_publication_occurrence_count": 9,
        "raw_unique_report_id_count": 7,
        "within_study_duplicate_occurrence_count": 1,
        "ambiguous_report_id_count": 1,
        "studies_excluded_for_ambiguous_publications": 2,
        "retained_study_count": 3,
        "retained_publication_count": 4,
        "retained_study_publication_link_count": 4,
        "retained_multi_publication_study_count": 1,
        "retained_singleton_study_count": 2,
        "retained_title_and_abstract_count": 4,
        "retained_title_only_count": 0,
        "retained_abstract_only_count": 0,
        "retained_missing_year_count": 0,
    }
    assert result["ambiguity_audit"][0]["publication_id"] == (
        "bibliographic_report:2"
    )
    assert result["ambiguity_audit"][0]["distinct_study_count"] == 2
    assert {row["source_study"]["short_name"] for row in result["candidates"]} == {
        "Deduplicated singleton",
        "Retained multi",
        "Retained singleton",
    }
    multi = next(
        row
        for row in result["candidates"]
        if row["source_study"]["short_name"] == "Retained multi"
    )
    assert multi["query_publication_id"] == "bibliographic_report:6"
    assert multi["category_ids"] == ["alessandro_population:schizophrenia"]


def test_alessandro_study_profile_matches_agent_contract(tmp_path: Path) -> None:
    source_path = tmp_path / "studies_dataset.json"
    write_json(source_path, _alessandro_source())
    row = load_alessandro_candidates(source_path)["candidates"][0]
    profile = build_alessandro_study_profile(row)
    assert profile["source_dataset"] == "alessandro"
    assert profile["publication_count"] == len(profile["publication_ids"])
    assert profile["pubmed_publication_count"] == 0
    assert profile["bibliographic_publication_count"] == len(
        profile["publication_ids"]
    )
    assert profile["characteristics"]["conditions"] == [
        "A - Schizophrenia",
        "C - Acute",
    ]
    assert profile["characteristics"]["interventions"] == ["Drug A", "Placebo"]


def test_prepare_alessandro_dataset_is_deterministic_and_matcher_ready(
    tmp_path: Path,
) -> None:
    write_json(tmp_path / "studies_dataset.json", _alessandro_source())
    config = _alessandro_config(tmp_path)
    first = prepare_mvp_dataset(config)
    first_manifest = read_json(config.sample_dir / "manifest.json")
    second = prepare_mvp_dataset(config)
    second_manifest = read_json(config.sample_dir / "manifest.json")
    assert first == second
    assert first_manifest == second_manifest
    assert first["study_count"] == 2
    assert first["multi_publication_study_count"] == 1
    assert first["singleton_study_count"] == 1
    assert first["bibliographic_publication_count"] == 3
    assert first["pubmed_publication_count"] == 0
    assert first_manifest["dataset_source"] == "alessandro_json"
    queries = list(read_jsonl(config.sample_dir / "benchmark_queries.jsonl"))
    assert {row["expected_decision"] for row in queries} == {
        "match_existing",
        "create_new",
    }
    publications = list(read_jsonl(config.sample_dir / "publication_profiles.jsonl"))
    assert all(row["embedding_eligible"] for row in publications)
    assert all(row["publication_type"] == "bibliographic_report" for row in publications)
    studies = list(read_jsonl(config.sample_dir / "study_profiles.jsonl"))
    publication_owners = Counter(
        publication_id
        for study in studies
        for publication_id in study["publication_ids"]
    )
    assert set(publication_owners.values()) == {1}
    normalized_manifest = read_json(config.dataset_dir / "manifest.json")
    assert normalized_manifest["statistics"]["retained_study_count"] == 3
    assert (config.dataset_dir / "ambiguity_audit.jsonl").is_file()
    assert (config.dataset_dir / "excluded_studies.jsonl").is_file()


def test_prepare_alessandro_sample_excludes_locked_cohort_studies(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "studies_dataset.json"
    write_json(source_path, _alessandro_source())
    excluded_id = next(
        row["study_id"]
        for row in load_alessandro_candidates(source_path)["candidates"]
        if row["publication_count"] == 1
    )
    exclusion_path = tmp_path / "locked_cohort.json"
    write_json(exclusion_path, {"split_study_ids": {"validation": [excluded_id]}})
    config = _alessandro_config(tmp_path)
    config = replace(
        config,
        sample=replace(config.sample, exclusion_manifests=(exclusion_path,)),
    )
    prepare_mvp_dataset(config)
    manifest = read_json(config.sample_dir / "manifest.json")
    assert excluded_id not in manifest["selected_study_ids"]
    assert manifest["excluded_study_id_count"] == 1
    assert str(exclusion_path) in manifest["exclusion_manifest_sha256"]


def test_build_study_profile_includes_cochrane_study_characteristics(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    reviews_dir = config.paths.final_dir.parent / "02_included" / "reviews"
    reviews_dir.mkdir(parents=True)
    write_json(
        reviews_dir / "review.json",
        {
            "studies": [
                {
                    "short_name": "Smith 2020",
                    "comparison": "Drug A versus placebo",
                    "countries": ["Germany"],
                    "duration": "12 weeks",
                    "number_of_participants": "120",
                    "status_of_study": "completed",
                    "trial_registration_id": "NCT00000001",
                    "characteristics": {
                        "methods_raw": "Randomized, double blind",
                        "participants_raw": "Adults with depression",
                        "interventions_raw": "Drug A daily",
                        "outcomes_raw": "Depression score",
                        "notes_raw": "Multicenter study",
                    },
                }
            ]
        },
    )
    row = {
        "study_id": "study:a",
        "category_ids": ["mental_disorders_f03"],
        "publication_ids": ["pmid:1", "pmid:2"],
        "publication_count": 2,
        "pubmed_publication_count": 2,
        "who_publication_count": 0,
        "study_entities": [
            {
                "source_file": "review.json",
                "study_index": 0,
                "study_short_name": "Smith 2020",
                "review_doi": "10.1002/example",
                "review_title": "Example review",
                "relationship_type": "published data only",
                "trial_registration_ids": ["NCT00000001"],
            }
        ],
    }
    profile = build_study_profile(config, row, {})
    assert profile["study_names"] == ["Smith 2020"]
    assert profile["trial_registration_ids"] == ["NCT00000001"]
    assert profile["characteristics"]["participants"] == [
        "Adults with depression"
    ]
    assert profile["characteristics"]["interventions"] == ["Drug A daily"]
    assert profile["source_reviews"][0]["review_title"] == "Example review"


def test_latest_publication_prefers_year_then_pmid() -> None:
    rows = [
        {"publication_id": "pmid:10", "publication_type": "pubmed_article", "pmid": "10", "year": 2020},
        {"publication_id": "pmid:12", "publication_type": "pubmed_article", "pmid": "12", "year": 2020},
        {"publication_id": "pmid:99", "publication_type": "pubmed_article", "pmid": "99", "year": 2019},
        {"publication_id": "who:x", "publication_type": "who_trial_registration"},
    ]
    assert latest_pubmed_publication(rows)["publication_id"] == "pmid:12"


def test_stratified_sample_is_deterministic() -> None:
    rows = [
        {
            "study_id": f"study:{index}",
            "category_ids": ["cancer" if index % 2 else "infections"],
            "query_year": 2000 + index,
            "has_who": index % 3 == 0,
        }
        for index in range(30)
    ]
    first = proportional_stratified_sample(rows, 10, "fixed")
    second = proportional_stratified_sample(list(reversed(rows)), 10, "fixed")
    assert [row["study_id"] for row in first] == [row["study_id"] for row in second]
    assert len(first) == 10


def test_who_parser_extracts_matcher_fields(tmp_path: Path) -> None:
    html = tmp_path / "who.html"
    html.write_text(
        """<html><body>
        <div>Public title:</div><div>A trial of treatment A</div>
        <div>Scientific title:</div><div>Randomised treatment A versus placebo</div>
        <div>Target sample size:</div><div>120</div>
        <div>Study type:</div><div>Interventional</div>
        <div>Study design:</div><div>Parallel; Randomised</div>
        <div>Countries of recruitment</div><div>Germany</div>
        <div>Contacts</div>
        <div>Health Condition(s) or Problem(s) studied</div><div>Depression</div>
        <div>Intervention(s)</div><div>Treatment A</div>
        <div>Primary Outcome(s)</div><div>Symptom score</div>
        <div>Secondary ID(s)</div><div>None</div>
        </body></html>""",
        encoding="utf-8",
    )
    fields = parse_who_html(html)
    assert fields["public_title"] == "A trial of treatment A"
    assert fields["conditions"] == "Depression"
    assert fields["interventions"] == "Treatment A"
    assert fields["target_sample_size"] == "120"
    text = who_embedding_text(fields)
    assert "Conditions: Depression" in text
    assert "Study design: Parallel; Randomised" in text


def test_pubmed_profile_builds_openai_embedding_text(tmp_path: Path) -> None:
    config = _config(tmp_path)
    profile = build_publication_profile(
        config,
        {
            "publication_id": "pmid:1",
            "publication_type": "pubmed_article",
            "pmid": "1",
            "title": "  Trial   title ",
            "abstract": " Trial abstract. ",
            "authors": ["A Author"],
        },
    )
    assert profile["embedding_text"] == "Trial title\nTrial abstract."
    assert profile["embedding_eligible"] is True
    assert len(profile["embedding_text_sha256"]) == 64


def test_missing_llm_provider_and_model_are_rejected(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("MATCHER_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("MATCHER_LLM_MODEL", raising=False)
    config = _config(tmp_path)
    config = replace(config, agent=replace(config.agent, provider="", model=""))
    with pytest.raises(ValueError, match="MATCHER_LLM_PROVIDER"):
        create_chat_model(config)


def test_query_id_file_accepts_provenance_object_and_rejects_duplicates(
    tmp_path: Path,
) -> None:
    path = tmp_path / "query_ids.json"
    write_json(path, {"source_run": "run-1", "query_ids": ["query:2", "query:1"]})
    assert _read_query_id_file(path) == {"query:1", "query:2"}

    write_json(path, {"query_ids": ["query:1", "query:1"]})
    with pytest.raises(ValueError, match="duplicate"):
        _read_query_id_file(path)


def test_openai_compatible_chat_model_uses_configured_transport(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("TEST_COMPATIBLE_API_KEY", "test-key")
    config = _config(tmp_path)
    config = replace(
        config,
        agent=replace(
            config.agent,
            provider="openai_compatible",
            model="test/gemma",
            base_url="http://model.example/v1",
            api_key_env="TEST_COMPATIBLE_API_KEY",
            use_responses_api=False,
            reasoning_effort="none",
            temperature=0.0,
        ),
    )

    model = create_chat_model(config)
    bound = model.bind_tools(
        [
            {
                "type": "function",
                "function": {
                    "name": "test_tool",
                    "description": "A test tool.",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
    )

    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "test/gemma"
    assert model.openai_api_base == "http://model.example/v1"
    assert model.use_responses_api is False
    assert model.reasoning_effort == "none"
    assert model.temperature == 0.0
    assert model.max_tokens is None
    assert bound.kwargs["parallel_tool_calls"] is False


def test_native_openai_chat_model_receives_reasoning_configuration(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    config = _config(tmp_path)
    config = replace(
        config,
        agent=replace(
            config.agent,
            provider="openai",
            model="test-luna",
            reasoning_effort="none",
            max_output_tokens=0,
        ),
    )

    model = create_chat_model(config)
    bound = model.bind_tools(
        [
            {
                "type": "function",
                "function": {
                    "name": "test_tool",
                    "description": "A test tool.",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
    )

    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "openai/test-luna"
    assert model.openai_api_base == "https://openrouter.ai/api/v1"
    assert model.use_responses_api is True
    assert model.reasoning_effort == "none"
    assert bound.kwargs["parallel_tool_calls"] is False


def test_openai_compatible_chat_model_requires_its_named_credential(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("MISSING_COMPATIBLE_API_KEY", raising=False)
    config = _config(tmp_path)
    config = replace(
        config,
        agent=replace(
            config.agent,
            provider="openai_compatible",
            model="test/gemma",
            base_url="http://model.example/v1",
            api_key_env="MISSING_COMPATIBLE_API_KEY",
            use_responses_api=False,
        ),
    )

    with pytest.raises(ValueError, match="MISSING_COMPATIBLE_API_KEY"):
        create_chat_model(config)


def test_openai_compatible_agent_recovers_missing_required_tool_call(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config = replace(
        config,
        agent=replace(config.agent, provider="openai_compatible"),
    )
    query, studies, publications = _agent_inputs()
    model = ScriptedToolModel(
        responses=[
            AIMessage(content="I should return a structured decision."),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "CreateNewDecision",
                        "args": {
                            "decision": "create_new",
                            "evidence_publication_ids": ["pmid:query"],
                            "reason_codes": ["insufficient_evidence"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            ),
        ]
    )

    result = run_query(
        config,
        query,
        studies,
        publications,
        StubVectorStore(),
        model=model,
    )

    assert result["status"] == "completed"
    assert result["decision"]["decision"] == "create_new"
    assert result["tool_usage"]["manager_model_steps"] == 2
    retry = next(
        event
        for event in result["provenance"]["events"]
        if event["event_type"] == "structured_output_retry"
    )
    assert retry["details"]["discarded_response_content"] == [
        "I should return a structured decision."
    ]


def test_openai_compatible_agent_repairs_without_removing_investigation_tools(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config = replace(
        config,
        agent=replace(config.agent, provider="openai_compatible"),
    )
    query, studies, publications = _agent_inputs()
    model = ScriptedToolModel(
        responses=[
            AIMessage(content="", invalid_tool_calls=[{
                "name": "check_evidence_coverage", "args": '{"rationale":',
                "id": "invalid", "error": "invalid JSON", "type": "invalid_tool_call",
            }]),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "CreateNewDecision",
                        "args": {
                            "decision": "create_new",
                            "evidence_publication_ids": ["pmid:query"],
                            "reason_codes": ["insufficient_evidence"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            ),
        ]
    )

    result = run_query(
        config,
        query,
        studies,
        publications,
        StubVectorStore(),
        model=model,
        recover_invalid_manager_call=True,
    )

    assert result["status"] == "completed"
    assert result["decision"]["decision"] == "create_new"
    assert result["tool_usage"]["manager_model_steps"] == 2
    retry = next(
        event
        for event in result["provenance"]["events"]
        if event["event_type"] == "manager_tool_repair"
    )
    assert retry["details"]["failed_tools"] == ["check_evidence_coverage"]


def test_openai_compatible_agent_accepts_create_new_without_bookkeeping(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config = replace(
        config,
        agent=replace(config.agent, provider="openai_compatible"),
    )
    query, studies, publications = _agent_inputs()
    model = ScriptedToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "CreateNewDecision",
                        "args": {
                            "decision": "create_new",
                            "evidence_publication_ids": ["pmid:query"],
                            "reason_codes": ["insufficient_evidence"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )

    result = run_query(
        config,
        query,
        studies,
        publications,
        StubVectorStore(),
        model=model,
    )

    assert result["status"] == "completed"
    assert result["decision"] == {
        "decision": "create_new",
        "evidence_publication_ids": ["pmid:query"],
        "reason_codes": ["insufficient_evidence"],
    }
    assert all(
        event["event_type"] != "structured_output_normalization"
        for event in result["provenance"]["events"]
    )


def test_gemma_context_compaction_preserves_original_tool_result() -> None:
    full_result = json.dumps(
        {
            "publications": [
                {
                    "publication_id": f"pmid:{index}",
                    "title": f"Publication {index}",
                    "abstract": "clinical evidence " * 500,
                }
                for index in range(30)
            ]
        }
    )
    messages = [
        HumanMessage(content="Find the matching study."),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_candidate_study",
                    "args": {"study_id": "study:1"},
                    "id": "candidate",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(
            content=full_result,
            name="get_candidate_study",
            tool_call_id="candidate",
        ),
    ]

    compacted, statistics = _bounded_model_messages(
        messages,
        trigger_tokens=2_000,
        keep_tool_results=1,
    )

    assert statistics is not None
    assert statistics["estimated_tokens_after"] < statistics["estimated_tokens_before"]
    assert messages[-1].content == full_result
    assert compacted[-1].content != full_result
    assert len(compacted[-1].content) < len(full_result)
    assert json.loads(compacted[-1].content)["publications"]


def test_prepare_dataset_selects_requested_multi_and_singletons(tmp_path: Path) -> None:
    config = _config(tmp_path)
    final_dir = config.paths.final_dir
    publications = []
    studies = []
    for index in range(4):
        ids = [f"pmid:{index}1", f"pmid:{index}2"]
        studies.append({"study_id": f"study:m{index}", "publication_ids": ids, "category_ids": ["cancer"]})
        publications.extend(
            {
                "publication_id": value,
                "publication_type": "pubmed_article",
                "pmid": value.split(":")[1],
                "title": value,
                "abstract": "abstract",
                "year": 2000 + offset,
            }
            for offset, value in enumerate(ids)
        )
    for index in range(3):
        publication_id = f"pmid:9{index}"
        studies.append({"study_id": f"study:s{index}", "publication_ids": [publication_id], "category_ids": ["infections"]})
        publications.append(
            {
                "publication_id": publication_id,
                "publication_type": "pubmed_article",
                "pmid": publication_id.split(":")[1],
                "title": publication_id,
                "abstract": "abstract",
                "year": 2010,
            }
        )
    write_jsonl(final_dir / "publications.jsonl", publications)
    write_jsonl(final_dir / "selected_evaluation_dataset.jsonl", studies)
    summary = prepare_mvp_dataset(config)
    assert summary["study_count"] == 3
    assert summary["multi_publication_study_count"] == 2
    assert summary["singleton_study_count"] == 1
    queries = list(read_jsonl(config.sample_dir / "benchmark_queries.jsonl"))
    assert sum(row["expected_decision"] == "match_existing" for row in queries) == 2
    assert sum(row["expected_decision"] == "create_new" for row in queries) == 1
    assert read_json(config.sample_dir / "manifest.json")["selected_study_ids"] == sorted(
        row["source_study_id"] for row in queries
    )


def test_qdrant_stores_vectors_groups_studies_and_excludes_query(tmp_path: Path) -> None:
    config = _config(tmp_path)
    write_jsonl(
        config.sample_dir / "publication_profiles.jsonl",
        [
            {"publication_id": "pmid:q", "publication_type": "pubmed_article", "year": 2020, "title": "Alpha depression trial", "registration_ids": ["NCT00000001"], "embedding_text": "same", "embedding_text_sha256": "q", "embedding_eligible": True},
            {"publication_id": "pmid:other", "publication_type": "pubmed_article", "year": 2019, "title": "Alpha depression follow-up", "registration_ids": ["NCT 0000-0001"], "embedding_text": "same", "embedding_text_sha256": "o", "embedding_eligible": True},
            {"publication_id": "pmid:different", "publication_type": "pubmed_article", "year": 2018, "title": "Unrelated surgical study", "embedding_text": "different", "embedding_text_sha256": "d", "embedding_eligible": True},
        ],
    )
    write_jsonl(
        config.sample_dir / "study_profiles.jsonl",
        [
            {"study_id": "study:a", "publication_ids": ["pmid:q", "pmid:other"]},
            {"study_id": "study:b", "publication_ids": ["pmid:different"]},
        ],
    )
    client = QdrantClient(":memory:")
    summary = build_index(config, embedding_client=FakeEmbeddings(), qdrant_client=client)
    assert summary["qdrant_points_count"] == 3
    assert summary["indexed_vector_count"] == 3 * len(ASPECT_VECTOR_NAMES)
    assert summary["vector_names"] == list(ASPECT_VECTOR_NAMES)
    store = StudyVectorStore(config, qdrant_client=client, embedding_client=FakeEmbeddings())
    results = store.search(
        {"publication_id": "pmid:q", "embedding_text": "same"}, top_k=2
    )
    returned_publications = {
        hit["publication_id"] for row in results for hit in row["publication_hits"]
    }
    assert "pmid:q" not in returned_publications
    assert results[0]["study_id"] == "study:a"
    assert results[0]["publication_hits"][0]["publication_id"] == "pmid:other"
    for aspect in ASPECT_VECTOR_NAMES[1:]:
        aspect_results = store.search_aspect(
            {
                "publication_id": "pmid:q",
                "publication_type": "pubmed_article",
                "title": "Alpha depression trial",
            },
            aspect=aspect,
            top_k=2,
        )
        assert "pmid:q" not in {
            hit["publication_id"]
            for row in aspect_results
            for hit in row["publication_hits"]
        }
    publication_profiles = {
        str(row["publication_id"]): row
        for row in read_jsonl(config.sample_dir / "publication_profiles.jsonl")
    }
    study_profiles = {
        str(row["study_id"]): row
        for row in read_jsonl(config.sample_dir / "study_profiles.jsonl")
    }
    store.configure_profiles(publication_profiles, study_profiles)
    lexical_results = store.search_lexical(publication_profiles["pmid:q"], top_k=2)
    identifier_results = store.search_identifiers(
        publication_profiles["pmid:q"], top_k=2
    )
    assert lexical_results[0]["study_id"] == "study:a"
    assert identifier_results[0]["study_id"] == "study:a"
    assert lexical_results[0]["rank"] == identifier_results[0]["rank"] == 1
    route_results = store.search_enabled_routes(
        publication_profiles["pmid:q"], top_k=2
    )
    combined_results = merge_independent_rankings(route_results)
    assert "pmid:q" not in {
        hit["publication_id"]
        for row in combined_results
        for hit in row["publication_hits"]
    }
    assert sorted(route_results) == ["dense", "identifier", "lexical"]


def test_embedding_cache_survives_rebuild_and_only_embeds_new_inputs(tmp_path: Path) -> None:
    config = _config(tmp_path)
    publications = [
        {
            "publication_id": "pmid:one",
            "publication_type": "pubmed_article",
            "title": "First trial",
            "abstract": "First abstract",
            "embedding_text": "First trial\nFirst abstract",
            "embedding_text_sha256": hashlib.sha256(b"First trial\nFirst abstract").hexdigest(),
            "embedding_eligible": True,
        }
    ]
    studies = [{"study_id": "study:one", "publication_ids": ["pmid:one"]}]
    write_jsonl(config.sample_dir / "publication_profiles.jsonl", publications)
    write_jsonl(config.sample_dir / "study_profiles.jsonl", studies)
    client = QdrantClient(":memory:")

    first_embedder = CountingEmbeddings()
    first = build_index(config, embedding_client=first_embedder, qdrant_client=client)
    assert len(first_embedder.texts) == 5
    assert first["newly_embedded_vector_count"] == 5
    assert first["estimated_embedding_input_tokens"] > 0

    second_embedder = CountingEmbeddings()
    second = build_index(config, embedding_client=second_embedder, qdrant_client=client)
    assert second_embedder.texts == []
    assert second["newly_embedded_vector_count"] == 0
    assert second["embedding_cache_reused_vector_count"] == 5
    assert second["estimated_embedding_input_tokens"] == 0

    publications.append(
        {
            "publication_id": "pmid:two",
            "publication_type": "pubmed_article",
            "title": "Second trial",
            "abstract": "Second abstract",
            "embedding_text": "Second trial\nSecond abstract",
            "embedding_text_sha256": hashlib.sha256(b"Second trial\nSecond abstract").hexdigest(),
            "embedding_eligible": True,
        }
    )
    studies.append({"study_id": "study:two", "publication_ids": ["pmid:two"]})
    write_jsonl(config.sample_dir / "publication_profiles.jsonl", publications)
    write_jsonl(config.sample_dir / "study_profiles.jsonl", studies)
    third_embedder = CountingEmbeddings()
    third = build_index(config, embedding_client=third_embedder, qdrant_client=client)
    assert len(third_embedder.texts) == 5
    assert third["newly_embedded_vector_count"] == 5
    assert third["embedding_cache_reused_vector_count"] == 5
    assert third["indexed_publication_count"] == 2

    # The persistent cache also works when the Qdrant collection is replaced.
    fresh_client = QdrantClient(":memory:")
    fourth_embedder = CountingEmbeddings()
    fourth = build_index(config, embedding_client=fourth_embedder, qdrant_client=fresh_client)
    assert fourth_embedder.texts == []
    assert fourth["embedding_cache_reused_vector_count"] == 10
    no_client_needed = build_index(config, qdrant_client=QdrantClient(":memory:"))
    assert no_client_needed["newly_embedded_vector_count"] == 0

    publications[0]["embedding_text"] = "Revised general embedding input"
    publications[0]["embedding_text_sha256"] = hashlib.sha256(
        b"Revised general embedding input"
    ).hexdigest()
    write_jsonl(config.sample_dir / "publication_profiles.jsonl", publications)
    revised_embedder = CountingEmbeddings()
    revised = build_index(config, embedding_client=revised_embedder, qdrant_client=fresh_client)
    assert revised_embedder.texts == ["Revised general embedding input"]
    assert revised["newly_embedded_vector_count"] == 1
    assert revised["embedding_cache_reused_vector_count"] == 9


def test_embedding_cache_imports_existing_qdrant_vectors(tmp_path: Path) -> None:
    config = _config(tmp_path)
    text = "Previously indexed title\nAbstract"
    write_jsonl(
        config.sample_dir / "publication_profiles.jsonl",
        [{
            "publication_id": "pmid:old",
            "publication_type": "pubmed_article",
            "title": "Previously indexed title",
            "abstract": "Abstract",
            "embedding_text": text,
            "embedding_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "embedding_eligible": True,
        }],
    )
    write_jsonl(
        config.sample_dir / "study_profiles.jsonl",
        [{"study_id": "study:old", "publication_ids": ["pmid:old"]}],
    )
    client = QdrantClient(":memory:")
    build_index(config, embedding_client=CountingEmbeddings(), qdrant_client=client)
    (config.paths.work_dir / "embedding_cache.sqlite3").unlink()
    reuse_embedder = CountingEmbeddings()
    summary = build_index(config, embedding_client=reuse_embedder, qdrant_client=client)
    assert reuse_embedder.texts == []
    assert summary["embedding_cache_imported_vector_count"] == 5
    assert summary["newly_embedded_vector_count"] == 0

    (config.paths.work_dir / "embedding_cache.sqlite3").unlink()
    new_text = "New publication\nNew abstract"
    write_jsonl(
        config.sample_dir / "publication_profiles.jsonl",
        [
            *list(read_jsonl(config.sample_dir / "publication_profiles.jsonl")),
            {
                "publication_id": "pmid:new",
                "publication_type": "pubmed_article",
                "title": "New publication",
                "abstract": "New abstract",
                "embedding_text": new_text,
                "embedding_text_sha256": hashlib.sha256(new_text.encode()).hexdigest(),
                "embedding_eligible": True,
            },
        ],
    )
    write_jsonl(
        config.sample_dir / "study_profiles.jsonl",
        [
            *list(read_jsonl(config.sample_dir / "study_profiles.jsonl")),
            {"study_id": "study:new", "publication_ids": ["pmid:new"]},
        ],
    )
    new_embedder = CountingEmbeddings()
    new_summary = build_index(
        config,
        embedding_client=new_embedder,
        qdrant_client=client,
        collection_namespace="new-cohort",
    )
    assert new_summary["embedding_cache_imported_vector_count"] == 5
    assert new_summary["newly_embedded_vector_count"] == 5
    assert len(new_embedder.texts) == 5


def test_embedding_cache_keeps_completed_calls_after_index_failure(tmp_path: Path) -> None:
    config = _config(tmp_path)
    text = "Interrupted indexing trial"
    write_jsonl(
        config.sample_dir / "publication_profiles.jsonl",
        [{
            "publication_id": "pmid:interrupted",
            "publication_type": "pubmed_article",
            "title": text,
            "embedding_text": text,
            "embedding_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "embedding_eligible": True,
        }],
    )
    write_jsonl(
        config.sample_dir / "study_profiles.jsonl",
        [{"study_id": "study:interrupted", "publication_ids": ["pmid:interrupted"]}],
    )

    class InterruptedEmbeddings(CountingEmbeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            if self.texts:
                raise RuntimeError("simulated provider interruption")
            return super().embed_documents(texts)

    client = QdrantClient(":memory:")
    with pytest.raises(RuntimeError, match="simulated provider interruption"):
        build_index(
            config,
            embedding_client=InterruptedEmbeddings(),
            qdrant_client=client,
        )
    assert not client.collection_exists(collection_name(config))
    resumed_embedder = CountingEmbeddings()
    summary = build_index(
        config,
        embedding_client=resumed_embedder,
        qdrant_client=client,
    )
    assert len(resumed_embedder.texts) == 4
    assert summary["newly_embedded_vector_count"] == 4


def test_embedding_cache_imports_matching_legacy_general_vector(tmp_path: Path) -> None:
    config = _config(tmp_path)
    text = "Legacy publication input"
    write_jsonl(
        config.sample_dir / "publication_profiles.jsonl",
        [{
            "publication_id": "pmid:legacy",
            "publication_type": "pubmed_article",
            "title": text,
            "embedding_text": text,
            "embedding_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "embedding_eligible": True,
        }],
    )
    write_jsonl(
        config.sample_dir / "study_profiles.jsonl",
        [{"study_id": "study:legacy", "publication_ids": ["pmid:legacy"]}],
    )
    client = QdrantClient(":memory:")
    legacy_name = "test_matcher_fake_model_legacy"
    client.create_collection(
        legacy_name,
        vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE),
        metadata={"embedding_provider": "fake", "embedding_model": "fake-model"},
    )
    client.upsert(
        legacy_name,
        points=[models.PointStruct(
            id=point_id("pmid:legacy"),
            vector=FakeEmbeddings()._vector(text),
            payload={
                "publication_id": "pmid:legacy",
                "embedding_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            },
        )],
    )
    embedder = CountingEmbeddings()
    summary = build_index(config, embedding_client=embedder, qdrant_client=client)
    assert summary["embedding_cache_imported_vector_count"] == 1
    assert summary["newly_embedded_vector_count"] == 4
    assert len(embedder.texts) == 4


def test_aspect_embedding_text_is_deterministic_and_publication_only() -> None:
    profile = {
        "publication_type": "bibliographic_report",
        "title": "Drug A for first episode psychosis",
        "abstract": "Adults received Drug A or placebo and symptom scores were measured.",
    }
    intervention = aspect_embedding_text(profile, "intervention")
    participants = aspect_embedding_text(profile, "participants")
    assert intervention == aspect_embedding_text(profile, "intervention")
    assert intervention != participants
    assert "Drug A for first episode psychosis" in intervention
    assert "study_id" not in intervention
    with pytest.raises(ValueError, match="Unsupported retrieval aspect"):
        aspect_embedding_text(profile, "invalid")


def test_identifier_normalization_handles_common_variants() -> None:
    assert normalize_doi("https://doi.org/10.1000/Example.") == "10.1000/example"
    assert normalize_doi("doi: 10.1000/EXAMPLE") == "10.1000/example"
    assert normalize_registration_id("NCT 0000-0001") == "NCT00000001"
    assert normalize_registration_id("EUCTR2013-003254-24-DE") == (
        "EUCTR201300325424DE"
    )


def test_independent_search_audit_preserves_route_ranks_and_identifier_evidence(
    tmp_path: Path,
) -> None:
    publications = {
        "pmid:q": {
            "publication_id": "pmid:q",
            "publication_type": "pubmed_article",
            "title": "Trial of treatment alpha",
            "abstract": "Adults with depression",
            "registration_ids": ["NCT 0000-0001"],
        },
        "pmid:companion": {
            "publication_id": "pmid:companion",
            "publication_type": "pubmed_article",
            "title": "Treatment alpha follow-up",
            "abstract": "Depression outcomes",
            "registration_ids": ["NCT00000001"],
        },
        "pmid:distractor": {
            "publication_id": "pmid:distractor",
            "publication_type": "pubmed_article",
            "title": "Unrelated surgery",
            "abstract": "Postoperative recovery",
            "registration_ids": [],
        },
    }
    studies = {
        "study:target": {
            "study_id": "study:target",
            "publication_ids": ["pmid:q", "pmid:companion"],
        },
        "study:distractor": {
            "study_id": "study:distractor",
            "publication_ids": ["pmid:distractor"],
        },
    }
    dense = [
        {
            "rank": 1,
            "study_id": "study:distractor",
            "score": 0.9,
            "publication_hits": [
                {
                    "publication_id": "pmid:distractor",
                    "publication_type": "pubmed_article",
                    "score": 0.9,
                }
            ],
        },
        {
            "rank": 2,
            "study_id": "study:target",
            "score": 0.8,
            "publication_hits": [
                {
                    "publication_id": "pmid:companion",
                    "publication_type": "pubmed_article",
                    "score": 0.8,
                }
            ],
        },
    ]
    evidence_index = PublicationEvidenceIndex(publications, studies)
    lexical = rank_study_results(
        group_lexical_hits(
            evidence_index.lexical_search(
                publications["pmid:q"], publication_limit=10
            )
        ),
        top_k=2,
    )
    identifier = rank_study_results(
        evidence_index.identifier_search(publications["pmid:q"]), top_k=2
    )
    results = merge_independent_rankings(
        {"dense": dense, "lexical": lexical, "identifier": identifier}
    )
    target = next(row for row in results if row["study_id"] == "study:target")
    assert target["route_ranks"] == {"dense": 2, "identifier": 1, "lexical": 1}
    assert target["best_route_rank"] == 1
    assert target["exact_identifier_matches"] == [
        {
            "identifier_type": "registration_id",
            "normalized_value": "NCT00000001",
            "ambiguity": "unique_within_index",
            "matching_study_count": 1,
        }
    ]


def test_identifier_index_marks_multi_study_matches_ambiguous() -> None:
    publications = {
        "pmid:q": {
            "publication_id": "pmid:q",
            "publication_type": "pubmed_article",
            "registration_ids": ["NCT00000001"],
        },
        "pmid:a": {
            "publication_id": "pmid:a",
            "publication_type": "pubmed_article",
            "registration_ids": ["NCT00000001"],
        },
        "pmid:b": {
            "publication_id": "pmid:b",
            "publication_type": "pubmed_article",
            "registration_ids": ["NCT00000001"],
        },
    }
    studies = {
        "study:a": {"study_id": "study:a", "publication_ids": ["pmid:q", "pmid:a"]},
        "study:b": {"study_id": "study:b", "publication_ids": ["pmid:b"]},
    }
    matches = PublicationEvidenceIndex(publications, studies).identifier_search(
        publications["pmid:q"]
    )
    assert {row["study_id"] for row in matches} == {"study:a", "study:b"}
    assert {
        match["ambiguity"]
        for row in matches
        for match in row["exact_identifier_matches"]
    } == {"ambiguous_within_index"}


def test_evidence_coverage_reports_missing_and_satisfied_requirements(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    trace = SimpleNamespace(
        search_depths=[10],
        search_routes_attempted={"dense", "lexical", "identifier"},
        search_results=[
            {"study_id": "study:a"},
            {"study_id": "study:b"},
        ],
        inspected_study_ids={"study:a", "study:b"},
        compared_study_ids={"study:a"},
        evidence_coverage_calls=1,
    )
    report = evidence_coverage_report(trace, config.evidence)
    assert report["sufficient_for_create_new"] is True
    trace.search_routes_attempted = {"dense"}
    report = evidence_coverage_report(trace, config.evidence)
    assert report["sufficient_for_create_new"] is False
    assert report["missing_requirements"] == [
        "identifier_route_attempted",
        "lexical_route_attempted",
    ]


def test_full_text_reader_returns_bounded_page_referenced_evidence(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    pdf_store = tmp_path / "pdf-store"
    pdf_path = pdf_store / "pdfs" / "01" / "1.pdf"
    pdf_path.parent.mkdir(parents=True)
    pdf_path.write_bytes(b"placeholder")
    config = replace(
        config,
        paths=replace(config.paths, pdf_store_dir=pdf_store),
    )

    class FakePage:
        def __init__(self, text: str) -> None:
            self.text = text

        def extract_text(self) -> str:
            return self.text

    class FakeReader:
        is_encrypted = False

        def __init__(self, _: Path) -> None:
            self.pages = [
                FakePage("Administrative material"),
                FakePage(
                    "Adults with depression were randomized to treatment alpha "
                    "or placebo. Recruitment lasted twelve months."
                ),
            ]

    result = read_full_text_evidence(
        config,
        {
            "publication_id": "pmid:1",
            "local_pdf": {
                "relative_path": "pdfs/01/1.pdf",
                "size_bytes": len(b"placeholder"),
                "sha256": hashlib.sha256(b"placeholder").hexdigest(),
            },
        },
        question="population treatment placebo recruitment",
        reader_factory=FakeReader,
    )
    assert result["status"] == "evidence_found"
    assert result["relative_path"] == "pdfs/01/1.pdf"
    assert result["snippets"][0]["page_number"] == 2
    assert "placebo" in result["snippets"][0]["matched_terms"]
    assert not Path(result["relative_path"]).is_absolute()


def test_embedding_token_estimate_is_deterministic() -> None:
    first = estimate_embedding_tokens(["Trial title", "Trial abstract"], "text-embedding-3-small")
    second = estimate_embedding_tokens(["Trial title", "Trial abstract"], "text-embedding-3-small")
    assert first == second
    assert first > 0


def test_cost_estimate_separates_cached_tokens(tmp_path: Path) -> None:
    config = _config(tmp_path)
    report = estimate_cost(
        config,
        token_usage={
            "input_tokens": 1_000,
            "cached_input_tokens": 200,
            "output_tokens": 500,
            "reasoning_output_tokens": 100,
        },
        embedding_input_tokens=2_000,
    )
    assert report["llm"]["uncached_input_tokens"] == 800
    assert report["llm"]["estimated_cost_usd"] == pytest.approx(0.00182)
    assert report["embedding"]["estimated_cost_usd"] == pytest.approx(0.00004)
    assert report["estimated_total_cost_usd"] == pytest.approx(0.00186)


def test_evaluation_always_writes_cost_estimate(tmp_path: Path) -> None:
    config = _config(tmp_path)
    write_jsonl(
        config.sample_dir / "benchmark_queries.jsonl",
        [
            {
                "query_id": "q1",
                "expected_decision": "create_new",
                "expected_study_id": None,
            }
        ],
    )
    write_json(
        config.sample_dir / "index_manifest.json",
        {"estimated_embedding_input_tokens": 2_000},
    )
    run_dir = config.runs_dir / "priced"
    write_jsonl(
        run_dir / "predictions.jsonl",
        [
            {
                "query_id": "q1",
                "status": "completed",
                "decision": {"decision": "create_new", "matched_study_id": None},
                "tool_usage": {},
                "token_usage": {"input_tokens": 1_000, "output_tokens": 500},
                "latency_seconds": 1.25,
            }
        ],
    )
    report = evaluate_run(config, "priced")
    assert report["estimated_cost"]["estimated_total_cost_usd"] > 0
    assert report["estimated_cost"]["embedding"]["estimated_input_tokens"] == 0
    assert report["estimated_cost"]["index_build_embedding"]["estimated_input_tokens"] == 2_000
    assert report["latency"]["mean_seconds"] == 1.25
    assert (run_dir / "cost_estimate.json").is_file()


def test_matcher_visualization_selects_three_outcome_types() -> None:
    queries = [
        {"query_id": "q1", "expected_decision": "match_existing", "expected_study_id": "s1", "has_who_evidence": True},
        {"query_id": "q2", "expected_decision": "match_existing", "expected_study_id": "s2", "has_who_evidence": False},
        {"query_id": "q3", "expected_decision": "create_new", "expected_study_id": None, "has_who_evidence": False},
    ]
    predictions = [
        {"query_id": "q1", "status": "completed", "decision": {"decision": "match_existing", "matched_study_id": "s1"}, "tool_usage": {"comparison_agent_calls": 1}},
        {"query_id": "q2", "status": "completed", "decision": {"decision": "create_new", "matched_study_id": None}, "tool_usage": {}},
        {"query_id": "q3", "status": "completed", "decision": {"decision": "create_new", "matched_study_id": None}, "tool_usage": {}},
    ]
    selected = select_case_queries(queries, predictions)
    assert [row[0] for row in selected] == [
        "correct_existing_match",
        "existing_study_miss",
        "correct_new_study",
    ]
    single = select_case_queries(queries[:1], predictions[:1])
    assert [row[0] for row in single] == ["correct_existing_match"]


def test_case_inspection_projects_observable_events() -> None:
    query = {
        "query_id": "query:pmid:query",
        "query_publication_id": "pmid:query",
        "expected_decision": "match_existing",
        "expected_study_id": "study:target",
        "source_study_id": "study:target",
    }
    decision = {
        "decision": "match_existing",
        "matched_study_id": "study:target",
        "evidence_publication_ids": ["pmid:companion"],
        "reason_codes": ["semantic_similarity"],
    }
    prediction = {
        "query_id": query["query_id"],
        "status": "completed",
        "decision": decision,
        "latency_seconds": 2.5,
        "tool_usage": {"search_calls": 1, "candidate_detail_calls": 1},
        "token_usage": {"total_tokens": 123},
    }
    trace = {
        "provenance": {
            "trace_schema_version": "2.0",
            "scope_note": "Observable events only.",
            "events": [
                {
                    "sequence": 1,
                    "actor": "manager",
                    "event_type": "input_received",
                    "details": {
                        "publication": {
                            "publication_id": "pmid:query",
                            "publication_type": "pubmed_article",
                            "title": "Query trial report",
                            "abstract": "A " * 400,
                            "year": 2024,
                        }
                    },
                },
                {
                    "sequence": 2,
                    "actor": "manager",
                    "event_type": "tool_execution",
                    "details": {
                        "tool": "search_similar_studies",
                        "arguments": {"top_k": 10},
                        "result": [
                            {
                                "rank": 1,
                                "study_id": "study:target",
                                "score": 0.88,
                                "publication_hits": [
                                    {
                                        "publication_id": "pmid:companion",
                                        "publication_type": "pubmed_article",
                                        "score": 0.88,
                                    }
                                ],
                            }
                        ],
                    },
                },
                {
                    "sequence": 3,
                    "actor": "comparison_subagent",
                    "event_type": "tool_execution",
                    "details": {
                        "tool": "compare_candidate_studies",
                        "arguments": {"study_ids": ["study:target"]},
                        "result": {
                            "best_study_id": "study:target",
                            "compatible_study_ids": ["study:target"],
                            "contradictory_study_ids": [],
                            "evidence": ["The populations and interventions agree."],
                        },
                        "observable_model_steps": [
                            {
                                "message_type": "model_response",
                                "provider": "fake",
                                "model": "fake-model",
                                "tool_calls": [],
                                "usage": {"total_tokens": 10},
                            }
                        ],
                    },
                },
                {
                    "sequence": 4,
                    "actor": "manager",
                    "event_type": "final_decision",
                    "details": {"decision": decision},
                },
            ],
        }
    }
    publications = {
        "pmid:query": {
            "publication_id": "pmid:query",
            "publication_type": "pubmed_article",
            "title": "Query trial report",
            "abstract": "A " * 400,
            "year": 2024,
        },
        "pmid:companion": {
            "publication_id": "pmid:companion",
            "publication_type": "pubmed_article",
            "title": "Companion report",
            "year": 2022,
        },
    }
    studies = {
        "study:target": {
            "study_id": "study:target",
            "category_ids": ["cancer_neoplasms"],
            "publication_count": 2,
            "publication_ids": ["pmid:query", "pmid:companion"],
        }
    }

    result = build_case_inspection(
        run_id="test-run",
        case_number=1,
        case_type="correct_existing_match",
        query=query,
        prediction=prediction,
        trace=trace,
        publication_by_id=publications,
        study_by_id=studies,
    )

    assert result["case_number"] == 1
    assert result["outcome"]["correct"] is True
    assert [step["action"] for step in result["steps"]] == [
        "receive_query_publication",
        "search_similar_studies",
        "compare_candidate_studies",
        "return_structured_decision",
    ]
    assert result["steps"][1]["candidate_studies"][0]["publication_hits"][0][
        "publication"
    ]["title"] == "Companion report"
    assert result["steps"][2]["comparison_result"]["evidence"]
    assert result["steps"][0]["reasoning"]["status"] == "recorded_workflow_rationale"
    assert result["steps"][1]["reasoning"]["status"] == "audit_interpretation"
    assert result["steps"][2]["reasoning"]["status"] == "recorded_structured_evidence"
    assert result["steps"][3]["reasoning"]["reason_codes"] == [
        "semantic_similarity"
    ]
    assert result["provenance"]["hidden_chain_of_thought_recorded"] is False
    assert len(result["query_publication"]["abstract_excerpt"]) == 600


def test_metrics_dashboard_is_deterministic_svg(tmp_path: Path) -> None:
    metrics = {
        "matching_metrics": {
            "exact_outcome_accuracy": 0.94,
            "existing_study_accuracy": 0.925,
            "new_study_accuracy": 1.0,
            "failed_prediction_count": 0,
            "true_positive": 74,
            "false_negative": 6,
            "false_positive": 0,
            "true_negative": 20,
        },
        "retrieval_metrics": {
            "candidate_recall": {"1": 0.925, "5": 0.975, "10": 0.975},
            "mean_reciprocal_rank": 0.95,
        },
        "tool_usage": {
            "search_calls": 100,
            "candidate_detail_calls": 374,
            "comparison_agent_calls": 81,
            "terminated_without_search": 0,
            "comparison_retry_exhaustions": 0,
            "manager_step_limit_failures": 0,
        },
        "token_usage": {
            "input_tokens": 1000,
            "cached_input_tokens": 200,
            "output_tokens": 100,
        },
        "latency": {"mean_seconds": 2.0, "p95_seconds": 3.0},
        "estimated_cost": {"estimated_total_cost_usd": 0.25},
    }
    manifest = {"run_id": "run", "llm_provider": "fake", "llm_model": "fake-model"}
    sample = {
        "study_count": 100,
        "existing_study_query_count": 80,
        "new_study_query_count": 20,
        "publication_count": 300,
    }
    first = tmp_path / "first.svg"
    second = tmp_path / "second.svg"
    render_metrics_dashboard(metrics, manifest, sample, first)
    render_metrics_dashboard(metrics, manifest, sample, second)
    assert first.read_bytes() == second.read_bytes()
    assert first.read_text(encoding="utf-8").startswith("<svg")
    assert "Candidate Retrieval" in first.read_text(encoding="utf-8")


def test_rationale_report_keeps_important_tool_result_data() -> None:
    query = {
        "query_id": "query:pmid:1",
        "query_publication_id": "pmid:1",
        "expected_decision": "match_existing",
        "expected_study_id": "study:a",
    }
    prediction = {
        "decision": {
            "decision": "match_existing",
            "matched_study_id": "study:a",
            "evidence_publication_ids": ["pmid:2"],
            "reason_codes": ["same_population"],
        },
        "tool_usage": {"search_calls": 1},
    }
    trace = {
        "provenance": {
            "events": [
                {
                    "actor": "manager",
                    "event_type": "tool_execution",
                    "details": {
                        "tool": "search_identifier_candidates",
                        "arguments": {"rationale": "Check registry identity."},
                        "result": [
                            {
                                "study_id": "study:a",
                                "rank": 1,
                                "score": 1.0,
                                "retrieval_route": "identifier",
                                "publication_hits": [
                                    {
                                        "publication_id": "pmid:2",
                                        "publication_type": "pubmed_article",
                                        "score": 1.0,
                                    }
                                ],
                                "exact_identifier_matches": [
                                    {
                                        "identifier_type": "registration_id",
                                        "normalized_value": "NCT00000001",
                                        "ambiguity": "unique_within_index",
                                        "matching_study_count": 1,
                                    }
                                ],
                            }
                        ],
                    },
                },
                {
                    "actor": "manager",
                    "event_type": "tool_execution",
                    "details": {
                        "tool": "get_candidate_study",
                        "arguments": {"rationale": "Inspect candidate evidence."},
                        "result": {
                            "study_id": "study:a",
                            "study_names": ["Smith 2020"],
                            "category_ids": ["cancer"],
                            "trial_registration_ids": ["NCT00000001"],
                            "source_reviews": [
                                {
                                    "review_title": "Example review",
                                    "review_doi": "10.1002/example",
                                }
                            ],
                            "characteristics": {
                                "participants": ["Adults with cancer"]
                            },
                            "publication_count_available": 1,
                            "publications": [
                                {
                                    "publication_id": "pmid:2",
                                    "publication_type": "pubmed_article",
                                    "year": 2020,
                                    "title": "Companion report",
                                    "abstract": "Detailed companion evidence.",
                                }
                            ],
                        },
                    },
                },
                {
                    "actor": "manager",
                    "event_type": "final_decision",
                    "details": {"decision": prediction["decision"]},
                },
            ]
        }
    }
    report = render_rationale_report(
        run_id="run",
        query=query,
        prediction=prediction,
        trace=trace,
        publication={
            "publication_id": "pmid:1",
            "publication_type": "pubmed_article",
            "title": "Query",
        },
    )
    assert "publication: pmid:2 type=pubmed_article score=1.0" in report
    assert "registration_id=NCT00000001 status=unique_within_index" in report
    assert "participants: Adults with cancer" in report
    assert "Title: Companion report" in report
    assert "AI rationale codes: same_population" in report


def _agent_inputs():
    query = {
        "publication_id": "pmid:query",
        "publication_type": "pubmed_article",
        "title": "A trial",
        "abstract": "Treatment versus placebo",
        "embedding_text": "A trial\nTreatment versus placebo",
    }
    companion = {
        "publication_id": "pmid:companion",
        "publication_type": "pubmed_article",
        "title": "Earlier report",
        "abstract": "Treatment versus placebo",
    }
    studies = {
        "study:candidate": {
            "study_id": "study:candidate",
            "publication_ids": ["pmid:companion"],
            "study_names": ["Candidate 2019"],
            "category_ids": ["cancer"],
            "trial_registration_ids": ["NCT00000001"],
            "source_reviews": [
                {"review_doi": "10.1002/example", "review_title": "Example review"}
            ],
            "characteristics": {
                "participants": ["Adults with the target condition"],
                "interventions": ["Treatment versus placebo"],
            },
        }
    }
    publications = {"pmid:query": query, "pmid:companion": companion}
    return query, studies, publications


def test_manager_can_terminate_immediately(tmp_path: Path) -> None:
    config = _config(tmp_path)
    query, studies, publications = _agent_inputs()
    model = ScriptedToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "CreateNewDecision",
                        "args": {
                            "decision": "create_new",
                            "evidence_publication_ids": ["pmid:query"],
                            "reason_codes": ["insufficient_evidence"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )
    result = run_query(config, query, studies, publications, StubVectorStore(), model=model)
    assert result["status"] == "completed"
    assert result["decision"]["decision"] == "create_new"
    assert result["tool_usage"]["terminated_without_search"] is True


def test_manager_can_search_then_match(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config = replace(config, agent=replace(config.agent, decision_guidelines_enabled=False))
    query, studies, publications = _agent_inputs()
    model = ScriptedToolModel(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "search_semantic_candidates", "args": {"top_k": 5, "rationale": "Find semantically related reports before deciding."}, "id": "search", "type": "tool_call"}]),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "MatchExistingDecision",
                        "args": {
                            "decision": "match_existing",
                            "matched_study_id": "study:candidate",
                            "evidence_publication_ids": ["pmid:companion"],
                            "reason_codes": ["semantic_similarity"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            ),
        ]
    )
    result = run_query(config, query, studies, publications, StubVectorStore(), model=model)
    assert result["status"] == "completed"
    assert result["decision"]["matched_study_id"] == "study:candidate"
    assert "confidence" not in result["decision"]
    assert result["tool_usage"]["search_calls"] == 1
    assert [
        event["event_type"] for event in result["provenance"]["events"]
    ] == ["input_received", "tool_execution", "final_decision"]
    search_event = result["provenance"]["events"][1]
    assert search_event["details"]["tool"] == "search_semantic_candidates"
    assert search_event["details"]["arguments"]["top_k"] == 5
    assert search_event["details"]["arguments"]["rationale"] == (
        "Find semantically related reports before deciding."
    )
    hit = search_event["details"]["result"][0]["publication_hits"][0]
    assert hit["title"] == "Earlier report"
    assert hit["abstract"] == "Treatment versus placebo"
    assert result["provenance"]["events"][0]["details"][
        "maximum_agent_steps"
    ] == config.agent.max_steps
    assert result["provenance"]["state"] == {
        "message_history_scope": "single_query_invocation",
        "persistent_cross_query_memory": False,
        "comparison_subagent_state_isolated": True,
    }
    assert [
        step["message_type"]
        for step in result["provenance"]["manager_observable_model_steps"]
    ] == [
        "model_response",
        "tool_response",
        "model_response",
        "tool_response",
    ]


def test_search_pagination_returns_distinct_pages_and_suppresses_repeats(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    query, studies, publications = _agent_inputs()

    class PaginatedVectorStore(StubVectorStore):
        requested_limits: list[int]

        def __init__(self) -> None:
            self.requested_limits = []

        def search(self, query_publication, *, top_k):
            self.requested_limits.append(top_k)
            return [
                {
                    "rank": rank,
                    "study_id": f"study:page-{rank}",
                    "score": 1.0 / rank,
                    "publication_hits": [
                        {
                            "publication_id": f"pmid:page-{rank}",
                            "publication_type": "pubmed_article",
                            "score": 1.0 / rank,
                        }
                    ],
                }
                for rank in range(1, min(top_k, 10) + 1)
            ]

    store = PaginatedVectorStore()
    model = ScriptedToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_semantic_candidates",
                        "args": {
                            "top_k": 5,
                            "page": 1,
                            "rationale": "Inspect the first semantic page.",
                        },
                        "id": "page-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_semantic_candidates",
                        "args": {
                            "top_k": 5,
                            "page": 2,
                            "rationale": "Inspect the next semantic page.",
                        },
                        "id": "page-2",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_semantic_candidates",
                        "args": {
                            "top_k": 5,
                            "page": 3,
                            "rationale": "Request a page beyond the available results.",
                        },
                        "id": "page-3-exhausted",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_semantic_candidates",
                        "args": {
                            "top_k": 5,
                            "page": 1,
                            "rationale": "Repeat the first page.",
                        },
                        "id": "page-1-repeat",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "CreateNewDecision",
                        "args": {
                            "decision": "create_new",
                            "evidence_publication_ids": ["pmid:query"],
                            "reason_codes": ["no_compatible_candidate"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            ),
        ]
    )
    result = run_query(
        config,
        query,
        studies,
        publications,
        store,
        model=model,
    )

    assert result["status"] == "completed"
    search_events = [
        event
        for event in result["provenance"]["events"]
        if (event.get("details") or {}).get("tool")
        == "search_semantic_candidates"
    ]
    assert [
        [candidate["rank"] for candidate in event["details"]["result"]]
        for event in search_events
    ] == [list(range(1, 6)), list(range(6, 11)), [], []]
    assert store.requested_limits == [6, 11]
    assert search_events[0]["details"]["diagnostics"]["next_page"] == 2
    assert "exhausted at page 2" in search_events[2]["details"]["diagnostics"][
        "error"
    ]
    assert search_events[3]["details"]["diagnostics"]["already_returned"] is True
    assert search_events[3]["details"]["diagnostics"]["next_page"] is None
    assert result["tool_usage"]["search_route_pages"] == {"dense": [1, 2]}
    assert result["provenance"]["final_evidence_coverage"][
        "maximum_search_depth"
    ] == 10
    manager_search_outputs = [
        json.loads(step["output"])
        for step in result["provenance"]["manager_observable_model_steps"]
        if step.get("message_type") == "tool_response"
        and step.get("tool") == "search_semantic_candidates"
    ]
    assert [row["page"] for row in manager_search_outputs] == [1, 2, 3, 1]
    assert [
        [candidate["rank"] for candidate in row["candidates"]]
        for row in manager_search_outputs
    ] == [list(range(1, 6)), list(range(6, 11)), [], []]


def test_agent_views_hide_dataset_specific_provenance_and_categories() -> None:
    publication = agent_publication(
        {
            "publication_id": "bibliographic_report:1",
            "publication_type": "bibliographic_report",
            "source_dataset": "alessandro",
            "source_report_id": "1",
            "title": "Trial report",
        }
    )
    study = agent_study(
        {
            "study_id": "study:abc",
            "source_dataset": "alessandro",
            "category_ids": ["alessandro_population:schizophrenia"],
            "study_names": ["Example 2020"],
        }
    )
    assert publication == {
        "publication_id": "bibliographic_report:1",
        "publication_type": "bibliographic_report",
        "title": "Trial report",
    }
    assert study == {"study_id": "study:abc", "study_names": ["Example 2020"]}
    assert "alessandro" not in json.dumps(
        {"publication": publication, "study": study},
        sort_keys=True,
    ).casefold()


def test_manager_search_routes_are_independent_and_share_candidate_visibility(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    query, studies, publications = _agent_inputs()
    model = ScriptedToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_lexical_candidates",
                        "args": {"top_k": 5, "rationale": "Find exact terminology."},
                        "id": "lexical",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_identifier_candidates",
                        "args": {"top_k": 5, "rationale": "Check exact identifiers."},
                        "id": "identifier",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_candidate_study",
                        "args": {
                            "study_id": "study:candidate",
                            "rationale": "Inspect a candidate found by either route.",
                        },
                        "id": "details",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "MatchExistingDecision",
                        "args": {
                            "decision": "match_existing",
                            "matched_study_id": "study:candidate",
                            "evidence_publication_ids": ["pmid:companion"],
                            "reason_codes": ["lexical_and_identifier_evidence"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            ),
        ]
    )
    result = run_query(
        config,
        query,
        studies,
        publications,
        StubVectorStore(),
        model=model,
    )
    assert result["status"] == "completed"
    assert result["tool_usage"]["search_route_calls"] == {
        "identifier": 1,
        "lexical": 1,
    }
    search_events = [
        event
        for event in result["provenance"]["events"]
        if (event.get("details") or {}).get("tool", "").startswith("search_")
    ]
    assert [event["details"]["diagnostics"]["route"] for event in search_events] == [
        "lexical",
        "identifier",
    ]
    assert result["decision"]["matched_study_id"] == "study:candidate"
    detail_event = next(
        event
        for event in result["provenance"]["events"]
        if (event.get("details") or {}).get("tool") == "get_candidate_study"
    )
    assert detail_event["details"]["result"]["study_names"] == ["Candidate 2019"]
    assert detail_event["details"]["result"]["characteristics"]["interventions"] == [
        "Treatment versus placebo"
    ]
    assert "publication_ids" not in detail_event["details"]["result"]


def test_evidence_coverage_respects_retrieval_ablation(tmp_path: Path) -> None:
    config = _config(tmp_path)
    trace = SimpleNamespace(
        required_search_routes={"dense"},
        search_depths=[10],
        search_routes_attempted={"dense"},
        search_results=[{"study_id": "study:a"}],
        inspected_study_ids={"study:a"},
        compared_study_ids={"study:a"},
        evidence_coverage_calls=1,
    )
    report = evidence_coverage_report(trace, config.evidence)
    assert report["sufficient_for_create_new"] is True
    assert report["required_routes"] == ["dense"]
    assert "lexical_route_attempted" not in report["checks"]


def test_retrieval_ablation_removes_disabled_tools_from_manager(tmp_path: Path) -> None:
    original = _config(tmp_path)
    config = replace(
        original,
        retrieval=replace(
            original.retrieval,
            lexical_enabled=False,
            identifier_enabled=False,
        ),
    )
    query, studies, publications = _agent_inputs()
    model = RecordingToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "CreateNewDecision",
                        "args": {
                            "decision": "create_new",
                            "evidence_publication_ids": ["pmid:query"],
                            "reason_codes": ["insufficient_evidence"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )
    result = run_query(
        config,
        query,
        studies,
        publications,
        StubVectorStore(),
        model=model,
    )
    assert "search_semantic_candidates" in model.bound_tool_names
    assert "search_lexical_candidates" not in model.bound_tool_names
    assert "search_identifier_candidates" not in model.bound_tool_names
    assert result["provenance"]["final_evidence_coverage"]["required_routes"] == [
        "dense"
    ]


def test_bound_tools_include_descriptions_and_parameter_guidance(tmp_path: Path) -> None:
    config = _config(tmp_path)
    query, studies, publications = _agent_inputs()
    model = RecordingToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "CreateNewDecision",
                        "args": {
                            "decision": "create_new",
                            "evidence_publication_ids": ["pmid:query"],
                            "reason_codes": ["new_study"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )
    run_query(
        config,
        query,
        studies,
        publications,
        StubVectorStore(),
        model=model,
    )
    assert "Qdrant cosine search" in model.bound_tool_descriptions[
        "search_semantic_candidates"
    ]
    assert "normalized names" in model.bound_tool_descriptions["get_candidate_study"]
    assert "stateless biomedical verifier" in model.bound_tool_descriptions[
        "compare_candidate_studies"
    ]
    assert {
        "compare_candidate_studies",
        "MatchExistingDecision",
        "CreateNewDecision",
    }.issubset(model.bound_tool_names)
    semantic_properties = model.bound_tool_schemas["search_semantic_candidates"][
        "properties"
    ]
    assert "recorded in the audit trace" in semantic_properties["rationale"][
        "description"
    ]
    assert "Study groups per page" in semantic_properties["top_k"][
        "description"
    ]
    assert "One-based result page" in semantic_properties["page"]["description"]
    comparison_properties = model.bound_tool_schemas[
        "compare_candidate_studies"
    ]["properties"]
    assert "previously returned" in comparison_properties["study_ids"][
        "description"
    ]
    assert "recorded in the audit trace" in comparison_properties["rationale"][
        "description"
    ]


def test_aspect_retrieval_tools_are_independently_configurable(tmp_path: Path) -> None:
    original = _config(tmp_path)
    config = replace(
        original,
        retrieval=replace(
            original.retrieval,
            participants_enabled=True,
            intervention_enabled=True,
            condition_enabled=True,
            outcome_enabled=True,
        ),
    )
    query, studies, publications = _agent_inputs()
    model = RecordingToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "CreateNewDecision",
                        "args": {
                            "decision": "create_new",
                            "evidence_publication_ids": ["pmid:query"],
                            "reason_codes": ["new_study"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )
    result = run_query(
        config,
        query,
        studies,
        publications,
        StubVectorStore(),
        model=model,
    )
    assert {
        "search_participant_candidates",
        "search_intervention_candidates",
        "search_condition_candidates",
        "search_outcome_candidates",
    }.issubset(model.bound_tool_names)
    assert result["provenance"]["final_evidence_coverage"]["required_routes"] == [
        "aspect_condition",
        "aspect_intervention",
        "aspect_outcome",
        "aspect_participants",
        "dense",
        "identifier",
        "lexical",
    ]


def test_case_visualization_preserves_aspect_search_rationale(tmp_path: Path) -> None:
    query = {
        "query_id": "query:pmid:q",
        "query_publication_id": "pmid:q",
        "expected_decision": "match_existing",
        "expected_study_id": "study:target",
    }
    prediction = {
        "decision": {
            "decision": "match_existing",
            "matched_study_id": "study:target",
            "reason_codes": ["matching_population"],
            "evidence_publication_ids": ["pmid:candidate"],
        }
    }
    trace = {
        "provenance": {
            "events": [
                {
                    "sequence": 1,
                    "actor": "manager",
                    "event_type": "tool_execution",
                    "details": {
                        "tool": "search_participant_candidates",
                        "arguments": {
                            "top_k": 5,
                            "rationale": "Match the distinctive participant population.",
                        },
                        "diagnostics": {"route": "aspect_participants"},
                        "result": [
                            {
                                "rank": 1,
                                "study_id": "study:target",
                                "score": 0.9,
                                "publication_hits": [
                                    {
                                        "publication_id": "pmid:candidate",
                                        "publication_type": "pubmed_article",
                                        "score": 0.9,
                                    }
                                ],
                            }
                        ],
                    },
                }
            ]
        }
    }
    inspection = build_case_inspection(
        run_id="test-run",
        case_number=1,
        case_type="correct_existing_match",
        query=query,
        prediction=prediction,
        trace=trace,
        publication_by_id={
            "pmid:q": {"publication_id": "pmid:q", "title": "Query"},
            "pmid:candidate": {
                "publication_id": "pmid:candidate",
                "title": "Candidate",
            },
        },
        study_by_id={"study:target": {"study_id": "study:target"}},
    )
    step = inspection["steps"][0]
    assert step["action"] == "search_participant_candidates"
    assert step["reasoning"]["status"] == "recorded_manager_rationale"
    assert step["reasoning"]["statement"] == (
        "Match the distinctive participant population."
    )
    assert step["candidate_studies"][0]["study_id"] == "study:target"


def test_manager_can_audit_evidence_coverage(tmp_path: Path) -> None:
    config = _config(tmp_path)
    query, studies, publications = _agent_inputs()
    model = ScriptedToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_semantic_candidates",
                        "args": {"top_k": 10, "rationale": "Retrieve candidates."},
                        "id": "search",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "check_evidence_coverage",
                        "args": {"rationale": "Audit evidence before deciding."},
                        "id": "coverage",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "CreateNewDecision",
                        "args": {
                            "decision": "create_new",
                            "evidence_publication_ids": ["pmid:query"],
                            "reason_codes": ["insufficient_evidence"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            ),
        ]
    )
    result = run_query(
        config,
        query,
        studies,
        publications,
        StubVectorStore(),
        model=model,
    )
    assert result["status"] == "completed"
    assert result["tool_usage"]["evidence_coverage_calls"] == 1
    coverage_event = next(
        event
        for event in result["provenance"]["events"]
        if (event.get("details") or {}).get("tool") == "check_evidence_coverage"
    )
    assert coverage_event["details"]["result"]["checks"][
        "coverage_check_called"
    ] is True
    assert result["provenance"]["final_evidence_coverage"][
        "sufficient_for_create_new"
    ] is False


def test_manager_cannot_read_undisclosed_full_text(tmp_path: Path) -> None:
    config = _config(tmp_path)
    query, studies, publications = _agent_inputs()
    model = ScriptedToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_full_text_evidence",
                        "args": {
                            "publication_id": "pmid:hidden",
                            "question": "Compare the interventions",
                            "rationale": "Inspect hidden evidence.",
                        },
                        "id": "full-text",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "CreateNewDecision",
                        "args": {
                            "decision": "create_new",
                            "evidence_publication_ids": ["pmid:query"],
                            "reason_codes": ["insufficient_evidence"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            ),
        ]
    )
    result = run_query(
        config,
        query,
        studies,
        publications,
        StubVectorStore(),
        model=model,
    )
    assert result["status"] == "completed"
    assert result["tool_usage"]["full_text_calls"] == 1
    full_text_event = next(
        event
        for event in result["provenance"]["events"]
        if (event.get("details") or {}).get("tool") == "read_full_text_evidence"
    )
    assert "not visible" in full_text_event["details"]["result"]["error"]


@pytest.mark.parametrize("enabled", [False, True])
def test_full_text_tool_follows_evidence_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    config = _config(tmp_path)
    config = replace(config, evidence=replace(config.evidence, full_text_enabled=enabled))
    query, studies, publications = _agent_inputs()
    observed: list[str] = []

    def capture_agent(*args, **kwargs):
        observed.extend(tool.name for tool in kwargs["tools"])
        raise RuntimeError("captured manager tools")

    monkeypatch.setattr("study_matcher.agent.create_agent", capture_agent)
    with pytest.raises(RuntimeError, match="captured manager tools"):
        run_query(
            config,
            query,
            studies,
            publications,
            StubVectorStore(),
            model=FakeMessagesListChatModel(responses=[]),
        )
    assert ("read_full_text_evidence" in observed) is enabled


def test_manager_can_delegate_candidate_comparison(tmp_path: Path) -> None:
    config = _config(tmp_path)
    query, studies, publications = _agent_inputs()
    model = ScriptedToolModel(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "search_semantic_candidates", "args": {"top_k": 5, "rationale": "Retrieve likely candidate studies."}, "id": "search", "type": "tool_call"}]),
            AIMessage(content="", tool_calls=[{"name": "compare_candidate_studies", "args": {"study_ids": ["study:candidate"], "rationale": "Verify the leading candidate."}, "id": "compare", "type": "tool_call"}]),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "CandidateComparison",
                        "args": {
                            "best_study_id": "study:candidate",
                            "compatible_study_ids": ["study:candidate"],
                            "contradictory_study_ids": [],
                            "evidence": ["The interventions agree."],
                            "dimension_assessments": [
                                {
                                    "study_id": "study:candidate",
                                    "dimension": "intervention",
                                    "judgment": "support",
                                    "evidence": ["Both reports compare treatment with placebo."],
                                    "evidence_publication_ids": ["pmid:companion"],
                                }
                            ],
                        },
                        "id": "comparison-result",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "MatchExistingDecision",
                        "args": {
                            "decision": "match_existing",
                            "matched_study_id": "study:candidate",
                            "evidence_publication_ids": ["pmid:companion"],
                            "reason_codes": ["clinical_comparison"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            ),
        ]
    )
    result = run_query(config, query, studies, publications, StubVectorStore(), model=model)
    assert result["status"] == "completed"
    assert result["tool_usage"]["comparison_agent_calls"] == 1
    assert result["tool_usage"]["comparison_model_attempts"] == 1
    assert result["tool_usage"]["comparison_agent_failures"] == 0
    assert result["decision"]["matched_study_id"] == "study:candidate"
    comparison_event = next(
        event
        for event in result["provenance"]["events"]
        if event["actor"] == "comparison_subagent"
        and event["event_type"] == "tool_execution"
    )
    assert comparison_event["details"]["result"]["best_study_id"] == "study:candidate"
    assert comparison_event["details"]["result"]["evidence"] == [
        "The interventions agree."
    ]
    assert comparison_event["details"]["result"]["dimension_assessments"][0][
        "judgment"
    ] == "support"
    assert "confidence" not in comparison_event["details"]["result"]


@pytest.mark.parametrize("compact_context", [True, False])
def test_openai_compatible_comparison_accepts_valid_fenced_json(
    tmp_path: Path, monkeypatch, compact_context: bool,
) -> None:
    config = _config(tmp_path)
    config = replace(
        config,
        agent=replace(
            config.agent,
            provider="openai_compatible",
            base_url="http://example.test/v1",
            context_compaction_enabled=compact_context,
            context_window_tokens=32768,
            context_trigger_tokens=18000 if compact_context else 1,
        ),
    )
    query, studies, publications = _agent_inputs()
    if not compact_context:
        def unexpected_compaction(*args, **kwargs):
            raise AssertionError("Disabled context compaction must not run")

        monkeypatch.setattr("study_matcher.agent._bounded_model_messages", unexpected_compaction)
        monkeypatch.setattr("study_matcher.agent._compact_json_value", unexpected_compaction)
    comparison_json = """```json
{
  "best_study_id": "study:candidate",
  "compatible_study_ids": ["study:candidate"],
  "contradictory_study_ids": [],
  "evidence": ["The trial design and intervention agree."],
  "dimension_assessments": []
}
```"""
    parsed, error = _candidate_comparison_from_content(comparison_json)
    assert error is None
    assert parsed is not None
    assert parsed.best_study_id == "study:candidate"
    model = ScriptedToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_semantic_candidates",
                        "args": {"top_k": 5, "rationale": "Find candidates."},
                        "id": "search",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "compare_candidate_studies",
                        "args": {
                            "study_ids": ["study:candidate"],
                            "rationale": "Compare the candidate.",
                        },
                        "id": "compare",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content=comparison_json),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "MatchExistingDecision",
                        "args": {
                            "decision": "match_existing",
                            "matched_study_id": "study:candidate",
                            "evidence_publication_ids": ["pmid:companion"],
                            "reason_codes": ["comparison_support"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            ),
        ]
    )

    result = run_query(
        config,
        query,
        studies,
        publications,
        StubVectorStore(),
        model=model,
    )

    assert result["status"] == "completed"
    assert result["tool_usage"]["comparison_model_attempts"] == 1
    assert result["tool_usage"]["comparison_agent_failures"] == 0
    normalization = next(
        event
        for event in result["provenance"]["events"]
        if event["event_type"] == "structured_output_normalization"
        and (event.get("details") or {}).get("target_schema")
        == "CandidateComparison"
    )
    assert normalization["details"]["source"] == (
        "validated_json_in_model_content"
    )
    if not compact_context:
        events = result["provenance"]["events"]
        assert not any(e["event_type"] == "context_compaction" for e in events)
        comparison = next(
            e for e in events
            if e["event_type"] == "tool_execution"
            and e["details"].get("tool") == "compare_candidate_studies"
        )
        assert comparison["details"]["model_input_compaction"] is None


def test_comparison_retry_exhaustion_returns_control_to_manager(tmp_path: Path) -> None:
    config = replace(
        _config(tmp_path),
        agent=replace(_config(tmp_path).agent, comparison_max_attempts=3),
    )
    query, studies, publications = _agent_inputs()
    invalid_comparisons = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "CandidateComparison",
                    "args": {
                        "best_study_id": "study:candidate",
                        "compatible_study_ids": ["study:candidate"],
                        "dimension_assessments": [
                            {
                                "study_id": "study:candidate",
                                "dimension": "invalid_dimension",
                                "judgment": "support",
                            }
                        ],
                    },
                    "id": f"invalid-comparison-{attempt}",
                    "type": "tool_call",
                }
            ],
        )
        for attempt in range(1, 4)
    ]
    model = ScriptedToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_semantic_candidates",
                        "args": {
                            "top_k": 5,
                            "rationale": "Find candidate studies.",
                        },
                        "id": "search",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "compare_candidate_studies",
                        "args": {
                            "study_ids": ["study:candidate"],
                            "rationale": "Verify the candidate.",
                        },
                        "id": "compare",
                        "type": "tool_call",
                    }
                ],
            ),
            *invalid_comparisons,
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "MatchExistingDecision",
                        "args": {
                            "decision": "match_existing",
                            "matched_study_id": "study:candidate",
                            "evidence_publication_ids": ["pmid:companion"],
                            "reason_codes": ["manager_evidence_without_verifier"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            ),
        ]
    )

    result = run_query(
        config,
        query,
        studies,
        publications,
        StubVectorStore(),
        model=model,
    )

    assert result["status"] == "completed"
    assert result["decision"]["matched_study_id"] == "study:candidate"
    assert result["tool_usage"]["comparison_agent_calls"] == 1
    assert result["tool_usage"]["comparison_model_attempts"] == 3
    assert result["tool_usage"]["comparison_agent_failures"] == 1
    assert result["tool_usage"]["comparison_retry_exhaustions"] == 1
    attempts = [
        event
        for event in result["provenance"]["events"]
        if event["event_type"] == "model_attempt"
    ]
    assert [event["details"]["status"] for event in attempts] == [
        "schema_rejected",
        "schema_rejected",
        "schema_rejected",
    ]
    assert all(event["details"].get("validation_error") for event in attempts)
    assert all(event["details"].get("structured_output_calls") for event in attempts)
    comparison_event = next(
        event
        for event in result["provenance"]["events"]
        if event["event_type"] == "tool_execution"
        and (event.get("details") or {}).get("tool")
        == "compare_candidate_studies"
    )
    assert comparison_event["details"]["result"]["error_type"] == (
        "comparison_structured_output_retry_exhausted"
    )
    rationale_report = render_rationale_report(
        run_id="retry-test",
        query={
            "query_id": "query:pmid:query",
            "query_publication_id": "pmid:query",
            "expected_decision": "match_existing",
            "expected_study_id": "study:candidate",
        },
        prediction={"query_id": "query:pmid:query", **result},
        trace={"query_id": "query:pmid:query", **result},
        publication=query,
    )
    assert "Maximum model attempts per comparison: 3" in rationale_report
    assert "comparison_model_attempt" in rationale_report
    assert "invalid_dimension" in rationale_report
    assert "Validation feedback:" in rationale_report


def test_manager_rejects_undiscovered_study(tmp_path: Path) -> None:
    config = _config(tmp_path)
    query, studies, publications = _agent_inputs()
    model = ScriptedToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "MatchExistingDecision",
                        "args": {
                            "decision": "match_existing",
                            "matched_study_id": "study:candidate",
                            "evidence_publication_ids": [],
                            "reason_codes": ["guess"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )
    result = run_query(config, query, studies, publications, StubVectorStore(), model=model)
    assert result["status"] == "run_failed"
    assert "not discovered" in result["error"]


def test_agent_step_limit_records_failure(tmp_path: Path) -> None:
    config = replace(_config(tmp_path), agent=replace(_config(tmp_path).agent, max_steps=2))
    query, studies, publications = _agent_inputs()
    looping = AIMessage(content="", tool_calls=[{"name": "search_semantic_candidates", "args": {"top_k": 5, "rationale": "Repeat candidate retrieval."}, "id": "search", "type": "tool_call"}])
    model = ScriptedToolModel(responses=[looping, looping, looping])
    result = run_query(config, query, studies, publications, StubVectorStore(), model=model)
    assert result["status"] == "run_failed"
    assert "ManagerStepLimitError" in result["error"]
    assert result["tool_usage"]["manager_model_steps"] == 2
    assert result["provenance"]["manager_step_log"] == [
        {"step": 1, "maximum_steps": 2, "final_decision_only": False},
        {"step": 2, "maximum_steps": 2, "final_decision_only": True},
    ]


def test_metrics_count_wrong_study_as_false_positive_and_negative() -> None:
    queries = [
        {"query_id": "q1", "expected_decision": "match_existing", "expected_study_id": "s1"},
        {"query_id": "q2", "expected_decision": "create_new", "expected_study_id": None},
    ]
    predictions = [
        {"query_id": "q1", "status": "completed", "decision": {"decision": "match_existing", "matched_study_id": "wrong"}},
        {"query_id": "q2", "status": "completed", "decision": {"decision": "create_new", "matched_study_id": None}},
    ]
    metrics = evaluate_predictions(queries, predictions)
    assert metrics["false_positive"] == 1
    assert metrics["false_negative"] == 1
    assert metrics["true_negative"] == 1


def test_mocked_end_to_end_runner_writes_prediction_and_trace(tmp_path: Path) -> None:
    config = _config(tmp_path)
    query = {
        "publication_id": "pmid:only",
        "publication_type": "pubmed_article",
        "title": "Only report",
        "abstract": "No related candidate evidence",
        "embedding_text": "Only report\nNo related candidate evidence",
    }
    write_jsonl(config.sample_dir / "publication_profiles.jsonl", [query])
    write_jsonl(
        config.sample_dir / "study_profiles.jsonl",
        [{"study_id": "study:singleton", "publication_ids": ["pmid:only"]}],
    )
    write_jsonl(
        config.sample_dir / "benchmark_queries.jsonl",
        [
            {
                "query_id": "query:pmid:only",
                "query_publication_id": "pmid:only",
                "expected_decision": "create_new",
                "expected_study_id": None,
            },
            {
                "query_id": "query:pmid:not-selected",
                "query_publication_id": "pmid:only",
                "expected_decision": "create_new",
                "expected_study_id": None,
            },
        ],
    )
    model = ScriptedToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "CreateNewDecision",
                        "args": {
                            "decision": "create_new",
                            "evidence_publication_ids": ["pmid:only"],
                            "reason_codes": ["no_candidate_evidence"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )
    manifest = run_sample(
        config,
        run_id="mocked",
        resume=False,
        vector_store=StubVectorStore(),
        model=model,
        query_ids={"query:pmid:only"},
    )
    run_dir = config.runs_dir / "mocked"
    prediction = next(read_jsonl(run_dir / "predictions.jsonl"))
    trace = next(read_jsonl(run_dir / "traces.jsonl"))
    assert manifest["prediction_count"] == 1
    assert manifest["query_count"] == 1
    assert manifest["query_ids"] == ["query:pmid:only"]
    assert prediction["decision"]["decision"] == "create_new"
    assert trace["tool_usage"]["terminated_without_search"] is True
    assert trace["provenance"]["trace_schema_version"] == "3.7"
    assert trace["provenance"]["state"]["persistent_cross_query_memory"] is False
    assert (run_dir / "failure_summary.json").is_file()
    assert read_json(run_dir / "failure_summary.json")["failure_count"] == 0
    assert (run_dir / "provenance_manifest.json").is_file()
    rationale_reports = list((run_dir / "rationales").glob("*.txt"))
    assert manifest["rationale_report_count"] == 1
    assert len(rationale_reports) == 1
    rationale_text = rationale_reports[0].read_text(encoding="utf-8")
    assert f"Maximum manager model turns: {config.agent.max_steps}" in rationale_text
    assert "AI rationale codes: no_candidate_evidence" in rationale_text
    assert "Hidden chain-of-thought is not available" in rationale_text
    inspected = inspect_query_trace(
        config,
        run="mocked",
        query_id="query:pmid:only",
    )
    assert inspected["provenance_coverage"]["level"] == "full_observable_event_ledger"
    assert inspected["provenance_coverage"]["hidden_chain_of_thought_recorded"] is False


@pytest.mark.full
def test_local_full_snapshot_prepares_exact_100_studies() -> None:
    root = Path(__file__).resolve().parents[1]
    final_dir = root / ".cache/reproducible_pipeline/07_final"
    if not final_dir.is_dir():
        pytest.skip("Local Stage 07 thesis snapshot is unavailable")
    config = load_config(root / "matcher.toml")
    summary = prepare_mvp_dataset(config)
    assert summary["study_count"] == 100
    assert summary["multi_publication_study_count"] == 80
    assert summary["singleton_study_count"] == 20
    assert summary["publication_count"] >= 100
