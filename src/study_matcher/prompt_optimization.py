from __future__ import annotations

import json
import math
import os
import re
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Callable, Sequence

from .agent import COMPARISON_PROMPT, MANAGER_PROMPT, create_chat_model, effective_manager_prompt, run_query
from .config import MatcherConfig
from .cost import aggregate_token_usage, estimate_cost
from .dataset import (
    load_dataset_candidates,
    proportional_stratified_sample,
    write_sample_dataset,
    refresh_publication_identifiers,
)
from .failure_analysis import audit_index, audit_retrieval, classify_case
from .io import (
    canonical_json,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    write_json,
    write_jsonl,
)
from .runner import run_sample
from .optimization_feedback import (
    SCORING_OBJECTIVE, evidence_feedback, failure_scope,
    load_reviewed_feedback, reflection_context, behavior_feedback,
    MAIN_FEEDBACK_FORMAT, project_main_feedback, verify_main_projection,
)
from .optimization_strategy import RecordedReflection, TrainingRegressionAcceptance, REFLECTION_REQUEST_FORMAT, MAIN_PROMPT_QUALITY_POLICY
from .optimization_analysis import ArtifactFailureAnalyst
from .optimization_candidate import (
    Candidate, candidate_hash, component_hashes, prompt_bundle, save_candidate,
)
from .vector_store import (
    StudyVectorStore,
    build_index,
    collection_name,
    create_qdrant_client,
)


OPTIMIZATION_SCHEMA_VERSION = "study-matcher-prompt-optimization-v1"
SPLITS = ("train", "validation")


class _ExampleLoader:
    """Give GEPA distinct cache keys for train and validation examples."""

    def __init__(self, examples: Sequence[dict[str, Any]]) -> None:
        self._examples = {str(row["example_id"]): row for row in examples}
        if len(self._examples) != len(examples):
            raise ValueError("Optimization example IDs must be unique")

    def all_ids(self) -> list[str]:
        return list(self._examples)

    def fetch(self, ids: Sequence[str]) -> list[dict[str, Any]]:
        return [self._examples[value] for value in ids]

    def __len__(self) -> int:
        return len(self._examples)


def _run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _split_dir(config: MatcherConfig, split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(f"Unknown prompt-optimization split: {split}")
    return config.optimization_dataset_dir / split


def _namespace(config: MatcherConfig, split: str) -> str:
    return f"prompt-optimization:{config.prompt_optimization.name}:{split}"


def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


def _prepare_from_sweep(
    config: MatcherConfig,
    *,
    held_out_test_ids: set[str],
    mvp_manifest_path: Path,
) -> dict[str, Any]:
    settings = config.prompt_optimization
    source_sample_dir = config.paths.work_dir / "samples" / str(settings.source_sample)
    source_run_dir = config.runs_dir / str(settings.source_run)
    source_manifest_path = source_sample_dir / "manifest.json"
    source_cases_path = source_run_dir / "diagnostic_cases.jsonl"
    source_queries_path = source_sample_dir / "benchmark_queries.jsonl"
    source_publications_path = source_sample_dir / "publication_profiles.jsonl"
    source_studies_path = source_sample_dir / "study_profiles.jsonl"
    source_paths = {
        "sample_manifest": source_manifest_path,
        "diagnostic_cases": source_cases_path,
        "benchmark_queries": source_queries_path,
        "publication_profiles": source_publications_path,
        "study_profiles": source_studies_path,
    }
    for path in source_paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Sweep optimization source is missing: {path}")
    queries = list(read_jsonl(source_queries_path))
    cases = {str(row["query_id"]): row for row in read_jsonl(source_cases_path)}
    if len(queries) != len(cases) or any(str(q["query_id"]) not in cases for q in queries):
        raise ValueError("Sweep diagnostics do not cover every source query")
    by_class_outcome: dict[tuple[bool, bool], list[dict[str, Any]]] = {
        (existing, failed): []
        for existing in (True, False)
        for failed in (True, False)
    }
    study_ids: set[str] = set()
    for query in queries:
        study_id = str(query["source_study_id"])
        if study_id in study_ids or study_id in held_out_test_ids:
            raise ValueError("Sweep queries must be study-unique and disjoint from MVP")
        study_ids.add(study_id)
        case = cases[str(query["query_id"])]
        if case.get("expected_decision") != query.get("expected_decision"):
            raise ValueError("Sweep diagnosis and query labels disagree")
        existing = query["expected_decision"] == "match_existing"
        failed = case["outcome"] != "correct"
        by_class_outcome[(existing, failed)].append({
            **query,
            "study_id": study_id,
            "publication_count": int(query["study_publication_count"]),
            "has_who": bool(query.get("has_who_evidence")),
        })

    existing_fraction = settings.validation_existing_fraction
    if existing_fraction is None:
        raise ValueError("Sweep-derived optimization requires validation_existing_fraction")
    total_existing = int(settings.total_studies * existing_fraction + 0.5)
    train_existing = int(settings.train_studies * existing_fraction + 0.5)
    class_targets = {
        True: (total_existing, train_existing),
        False: (settings.total_studies - total_existing,
                settings.train_studies - train_existing),
    }
    selections: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    for existing, (total_target, train_target) in class_targets.items():
        failures = by_class_outcome[(existing, True)]
        correct_pool = by_class_outcome[(existing, False)]
        correct_needed = total_target - len(failures)
        if correct_needed < 0 or correct_needed > len(correct_pool):
            raise ValueError("Sweep has too many failures or too few correct cases for class quota")
        correct = proportional_stratified_sample(
            correct_pool, correct_needed,
            f"{settings.seed}:correct:{existing}",
        )
        train_failure_target = int(
            len(failures) * settings.train_studies / settings.total_studies + 0.5
        )
        train_correct_target = train_target - train_failure_target
        if train_correct_target < 0 or train_correct_target > len(correct):
            raise ValueError("Sweep failure allocation cannot satisfy train class quota")
        train_failures = proportional_stratified_sample(
            failures, train_failure_target,
            f"{settings.seed}:train:failure:{existing}",
        )
        train_correct = proportional_stratified_sample(
            correct, train_correct_target,
            f"{settings.seed}:train:correct:{existing}",
        )
        train_ids = {str(row["study_id"]) for row in train_failures + train_correct}
        selections["train"].extend(train_failures + train_correct)
        selections["validation"].extend(
            row for row in failures + correct if str(row["study_id"]) not in train_ids
        )

    source_hashes = {name: sha256_file(path) for name, path in source_paths.items()}
    split_summaries: dict[str, Any] = {}
    split_ids: dict[str, set[str]] = {}
    for split, selected in selections.items():
        split_dir = _split_dir(config, split)
        split_dir.mkdir(parents=True, exist_ok=True)
        selected = sorted(selected, key=lambda row: str(row["query_id"]))
        selected_query_ids = {str(row["query_id"]) for row in selected}
        split_ids[split] = {str(row["study_id"]) for row in selected}
        publications = [refresh_publication_identifiers(p) for p in read_jsonl(source_publications_path)]
        publications_by_id = {p["publication_id"]: p for p in publications}
        studies = list(read_jsonl(source_studies_path))
        for study in studies:
            study["trial_registration_ids"] = sorted(set(study.get("trial_registration_ids") or []) | {
                ident for pid in study.get("publication_ids", [])
                for ident in publications_by_id.get(pid, {}).get("registration_ids", [])
            })
        write_jsonl(split_dir / "publication_profiles.jsonl", publications)
        write_jsonl(split_dir / "study_profiles.jsonl", studies)
        write_jsonl(
            split_dir / "benchmark_queries.jsonl",
            [query for query in queries if str(query["query_id"]) in selected_query_ids],
        )
        outcome_counts = dict(sorted(Counter(
            cases[str(row["query_id"])]["outcome"] for row in selected
        ).items()))
        summary = {
            "query_count": len(selected),
            "existing_study_query_count": sum(
                row["expected_decision"] == "match_existing" for row in selected
            ),
            "new_study_query_count": sum(
                row["expected_decision"] == "create_new" for row in selected
            ),
            "seed_outcomes": outcome_counts,
            "index_corpus_study_count": len(study_ids),
        }
        split_summaries[split] = summary
        write_json(split_dir / "sample_summary.json", summary)
        write_json(split_dir / "manifest.json", {
            "schema_version": OPTIMIZATION_SCHEMA_VERSION,
            "split": split,
            "selected_study_ids": sorted(split_ids[split]),
            "selected_query_ids": sorted(selected_query_ids),
            "index_corpus_study_ids": sorted(study_ids),
            "source_sample": settings.source_sample,
            "source_run": settings.source_run,
            "source_sha256": source_hashes,
        })
    if len(selections["train"]) != settings.train_studies or len(
        selections["validation"]
    ) != settings.validation_studies or split_ids["train"] & split_ids["validation"]:
        raise ValueError("Sweep-derived optimization split is not study-disjoint or complete")
    manifest = {
        "schema_version": OPTIMIZATION_SCHEMA_VERSION,
        "name": settings.name,
        "seed": settings.seed,
        "config_hash": config.config_hash,
        "source_sample": settings.source_sample,
        "source_run": settings.source_run,
        "source_sha256": source_hashes,
        "index_corpus_study_count": len(study_ids),
        "source_failure_count": sum(
            case["outcome"] != "correct" for case in cases.values()
        ),
        "requested_optimization_study_count": settings.total_studies,
        "requested_train_study_count": settings.train_studies,
        "requested_validation_study_count": settings.validation_studies,
        "validation_existing_fraction": existing_fraction,
        "held_out_test_sample": config.sample.name,
        "held_out_test_study_count": len(held_out_test_ids),
        "held_out_test_manifest_sha256": sha256_file(mvp_manifest_path),
        "study_disjoint": True,
        "split_study_ids": {split: sorted(ids) for split, ids in split_ids.items()},
        "split_summaries": split_summaries,
    }
    write_json(config.optimization_dataset_dir / "manifest.json", manifest)
    return manifest


def prepare_prompt_optimization(config: MatcherConfig) -> dict[str, Any]:
    mvp_manifest_path = config.sample_dir / "manifest.json"
    if not mvp_manifest_path.is_file():
        raise FileNotFoundError(
            "Prepare the fixed MVP test sample before prompt-optimization splits"
        )
    mvp_manifest = read_json(mvp_manifest_path)
    held_out_test_ids = {
        str(value) for value in mvp_manifest.get("selected_study_ids") or []
    }
    if config.prompt_optimization.source_run:
        return _prepare_from_sweep(
            config,
            held_out_test_ids=held_out_test_ids,
            mvp_manifest_path=mvp_manifest_path,
        )
    candidates, publication_by_id, input_paths = load_dataset_candidates(config)
    available = [
        row for row in candidates if str(row["study_id"]) not in held_out_test_ids
    ]
    settings = config.prompt_optimization
    train = proportional_stratified_sample(
        available,
        settings.train_studies,
        f"{settings.seed}:train",
    )
    train_ids = {str(row["study_id"]) for row in train}
    remaining = [
        row for row in available if str(row["study_id"]) not in train_ids
    ]
    if settings.validation_existing_fraction is None:
        validation = proportional_stratified_sample(
            remaining,
            settings.validation_studies,
            f"{settings.seed}:validation",
        )
    else:
        existing_count = int(
            settings.validation_studies * settings.validation_existing_fraction + 0.5
        )
        existing = [row for row in remaining if row["publication_count"] > 1]
        new = [row for row in remaining if row["publication_count"] == 1]
        if (
            len(existing) < existing_count
            or len(new) < settings.validation_studies - existing_count
        ):
            raise ValueError(
                "Not enough existing or new studies for the requested "
                "validation_existing_fraction"
            )
        validation = sorted(
            proportional_stratified_sample(
                existing, existing_count, f"{settings.seed}:validation:existing"
            )
            + proportional_stratified_sample(
                new,
                settings.validation_studies - existing_count,
                f"{settings.seed}:validation:new",
            ),
            key=lambda row: str(row["study_id"]),
        )
    selections = {
        "train": train,
        "validation": validation,
    }
    split_summaries: dict[str, Any] = {}
    for split, selected in selections.items():
        split_summaries[split] = write_sample_dataset(
            config,
            selected=selected,
            publication_by_id=publication_by_id,
            output_dir=_split_dir(config, split),
            sample_name=f"{settings.name}:{split}",
            seed=f"{settings.seed}:{split}",
            input_paths=input_paths,
            extra_manifest={
                "split": split,
                "held_out_test_manifest_sha256": sha256_file(mvp_manifest_path),
            },
        )

    split_ids = {
        split: {
            str(value)
            for value in read_json(_split_dir(config, split) / "manifest.json").get(
                "selected_study_ids"
            )
            or []
        }
        for split in SPLITS
    }
    if split_ids["train"] & split_ids["validation"]:
        raise ValueError("Prompt-optimization train and validation studies overlap")
    if held_out_test_ids & (split_ids["train"] | split_ids["validation"]):
        raise ValueError("Prompt-optimization studies overlap the held-out MVP test set")
    manifest = {
        "schema_version": OPTIMIZATION_SCHEMA_VERSION,
        "name": settings.name,
        "seed": settings.seed,
        "config_hash": config.config_hash,
        "available_study_count_excluding_test": len(available),
        "requested_optimization_study_count": settings.total_studies,
        "requested_train_study_count": settings.train_studies,
        "requested_validation_study_count": settings.validation_studies,
        "validation_existing_fraction": settings.validation_existing_fraction,
        "held_out_test_sample": config.sample.name,
        "held_out_test_study_count": len(held_out_test_ids),
        "held_out_test_manifest_sha256": sha256_file(mvp_manifest_path),
        "study_disjoint": True,
        "split_study_ids": {
            split: sorted(values) for split, values in split_ids.items()
        },
        "split_summaries": split_summaries,
        "input_sha256": {
            name: sha256_file(path) for name, path in sorted(input_paths.items())
        },
    }
    write_json(config.optimization_dataset_dir / "manifest.json", manifest)
    return manifest


def _balance_validation_examples(
    examples: list[dict[str, Any]],
    queries_by_id: dict[str, dict[str, Any]],
    *,
    existing_fraction: float,
    seed: str,
) -> dict[str, int]:
    eligible = {
        True: [
            row
            for row in examples
            if row["optimization_eligible"]
            and queries_by_id[str(row["query_id"])]["expected_decision"]
            == "match_existing"
        ],
        False: [
            row
            for row in examples
            if row["optimization_eligible"]
            and queries_by_id[str(row["query_id"])]["expected_decision"]
            != "match_existing"
        ],
    }
    selected_counts: tuple[int, int] | None = None
    for total in range(sum(len(rows) for rows in eligible.values()), 1, -1):
        existing_count = int(total * existing_fraction + 0.5)
        new_count = total - existing_count
        if (
            0 < existing_count <= len(eligible[True])
            and 0 < new_count <= len(eligible[False])
        ):
            selected_counts = existing_count, new_count
            break
    if selected_counts is None:
        raise ValueError(
            "No study-disjoint validation examples remain in both decision classes"
        )
    for expected_existing, target in ((True, selected_counts[0]), (False, selected_counts[1])):
        ordered = sorted(
            eligible[expected_existing],
            key=lambda row: sha256_text(f"{seed}:{row['example_id']}"),
        )
        for row in ordered[target:]:
            row["optimization_eligible"] = False
            row["exclusion_reason"] = "validation_class_balance_reserve"
    return {
        "existing_before_balance": len(eligible[True]),
        "new_before_balance": len(eligible[False]),
        "existing_selected": selected_counts[0],
        "new_selected": selected_counts[1],
    }


def index_prompt_optimization(
    config: MatcherConfig,
    *,
    embedding_client: Any = None,
    qdrant_client: Any = None,
    audit_workers: int = 1,
) -> dict[str, Any]:
    if not 1 <= audit_workers <= 32:
        raise ValueError('audit_workers must be between 1 and 32')
    dataset_manifest = config.optimization_dataset_dir / "manifest.json"
    if not dataset_manifest.is_file():
        raise FileNotFoundError("Run optimize-prepare before optimize-index")
    dataset_metadata = read_json(dataset_manifest)
    if dataset_metadata.get("config_hash") != config.config_hash:
        raise ValueError(
            "Prompt-optimization sample uses a different config; run optimize-prepare"
        )
    if dataset_metadata.get("source_run"):
        source_sample_dir = config.paths.work_dir / "samples" / str(
            dataset_metadata["source_sample"]
        )
        source_run_dir = config.runs_dir / str(dataset_metadata["source_run"])
        source_paths = {
            "sample_manifest": source_sample_dir / "manifest.json",
            "diagnostic_cases": source_run_dir / "diagnostic_cases.jsonl",
            "benchmark_queries": source_sample_dir / "benchmark_queries.jsonl",
            "publication_profiles": source_sample_dir / "publication_profiles.jsonl",
            "study_profiles": source_sample_dir / "study_profiles.jsonl",
        }
        if any(
            not path.is_file()
            or sha256_file(path) != dataset_metadata["source_sha256"][name]
            for name, path in source_paths.items()
        ):
            raise ValueError("Sweep source changed; rerun optimize-prepare")
    client = qdrant_client or create_qdrant_client(config)
    results: dict[str, Any] = {}
    for split in SPLITS:
        split_dir = _split_dir(config, split)
        namespace = _namespace(config, split)
        index_summary = build_index(
            config,
            embedding_client=embedding_client,
            qdrant_client=client,
            sample_dir=split_dir,
            collection_namespace=namespace,
        )
        publications = {
            str(row["publication_id"]): row
            for row in read_jsonl(split_dir / "publication_profiles.jsonl")
        }
        studies = {
            str(row["study_id"]): row
            for row in read_jsonl(split_dir / "study_profiles.jsonl")
        }
        queries = list(read_jsonl(split_dir / "benchmark_queries.jsonl"))
        store = StudyVectorStore(
            config,
            qdrant_client=client,
            embedding_client=embedding_client,
            collection_namespace=namespace,
        )
        store.configure_profiles(publications, studies)
        index_records = audit_index(queries, studies, publications, store)
        audit_depth = min(config.failure_analysis.audit_top_k, len(studies))
        if audit_workers == 1:
            retrieval_records = audit_retrieval(queries, publications, store, audit_top_k=audit_depth)
        else:
            ordered_queries = sorted(queries, key=lambda q: str(q['query_id']))
            def audit_one(query):
                from qdrant_client.http.exceptions import ResponseHandlingException
                from httpx import TransportError
                for attempt in range(3):
                    try:
                        return audit_retrieval([query], publications, store, audit_top_k=audit_depth)[0]
                    except (ResponseHandlingException, TransportError):
                        if attempt == 2: raise
                        print(f'{split}: retrying interrupted retrieval audit for {query["query_id"]}', flush=True)
            with ThreadPoolExecutor(max_workers=audit_workers) as pool:
                retrieval_records = []
                for row in pool.map(audit_one, ordered_queries):
                    retrieval_records.append(row)
                    if len(retrieval_records) % 100 == 0 or len(retrieval_records) == len(queries):
                        print(f'{split}: retrieval audit {len(retrieval_records)}/{len(queries)}', flush=True)
        index_by_id = {str(row["query_id"]): row for row in index_records}
        examples: list[dict[str, Any]] = []
        for query in queries:
            query_id = str(query["query_id"])
            index_record = index_by_id[query_id]
            eligible = bool(index_record["benchmark_valid_for_automatic_analysis"])
            # Retrieval difficulty is part of the matcher task. Keep valid
            # cases even when the target lies beyond the first search page.
            examples.append(
                {
                    "example_id": f"{split}:{query_id}",
                    "query_id": query_id,
                    "split": split,
                    "optimization_eligible": eligible,
                    "exclusion_reason": None
                    if eligible
                    else "invalid_benchmark",
                }
            )
        balance_summary = None
        if (
            split == "validation"
            and config.prompt_optimization.validation_existing_fraction is not None
        ):
            balance_summary = _balance_validation_examples(
                examples,
                {str(row["query_id"]): row for row in queries},
                existing_fraction=config.prompt_optimization.validation_existing_fraction,
                seed=f"{config.prompt_optimization.seed}:validation:eligible",
            )
        write_jsonl(split_dir / "index_audit.jsonl", index_records)
        write_jsonl(split_dir / "retrieval_audit.jsonl", retrieval_records)
        write_jsonl(split_dir / "optimization_examples.jsonl", examples)
        results[split] = {
            **index_summary,
            "audit_top_k": audit_depth,
            "optimization_eligible_query_count": sum(
                bool(row["optimization_eligible"]) for row in examples
            ),
            "optimization_excluded_query_count": sum(
                not bool(row["optimization_eligible"]) for row in examples
            ),
            "validation_class_balance": balance_summary,
        }
    summary = {
        "schema_version": OPTIMIZATION_SCHEMA_VERSION,
        "config_hash": config.config_hash,
        "dataset_manifest_sha256": sha256_file(dataset_manifest),
        "splits": results,
    }
    write_json(config.optimization_dataset_dir / "index_summary.json", summary)
    return summary


def validate_manager_prompt(
    prompt: str,
    *,
    max_chars: int,
    forbidden_identifiers: Sequence[str] = (),
) -> list[str]:
    errors: list[str] = []
    if not isinstance(prompt, str) or not prompt.strip():
        return ["candidate prompt is empty"]
    if len(prompt) > max_chars:
        errors.append(f"candidate prompt exceeds {max_chars} characters")
    folded = prompt.casefold()
    leaked = [value for value in forbidden_identifiers if value.casefold() in folded]
    if leaked:
        errors.append("candidate prompt contains dataset-specific identifiers")
    if re.search(r"\bCASE_ID_\d+\b", prompt, re.IGNORECASE):
        errors.append("candidate prompt contains reflection-only case aliases")
    if re.search(
        r"\bconfidence\s+(?:score|value|rating|percentage|percent|probability|level)\b"
        r"|\b(?:return|provide|output|assign|include|report)\s+"
        r"(?:(?:a|an|the)\s+)?confidence\b",
        folded,
    ):
        errors.append("candidate prompt requests a confidence value")
    return errors


def validate_candidate(candidate: Candidate, *, max_chars: int,
                       forbidden_identifiers: Sequence[str] = ()) -> list[str]:
    try:
        bundle = prompt_bundle(candidate)
    except ValueError as exc:
        return [str(exc)]
    return [f"{name}: {error}" for name, text in bundle.items()
            for error in validate_manager_prompt(text, max_chars=max_chars,
                                                 forbidden_identifiers=forbidden_identifiers)]


class PromptOptimizationEvaluator:
    def __init__(
        self,
        config: MatcherConfig,
        run_dir: Path,
        *,
        model: Any = None,
        qdrant_client: Any = None,
        embedding_client: Any = None,
        query_runner: Callable[..., dict[str, Any]] = run_query,
        components: Sequence[str] = ("manager",),
    ) -> None:
        self.config = config
        self.run_dir = run_dir
        self.model = model or create_chat_model(config)
        self.qdrant_client = qdrant_client or create_qdrant_client(config)
        self.query_runner = query_runner
        self.components = tuple(components)
        self.lock = threading.Lock()
        self.records_path = run_dir / "metric_evaluations.jsonl"
        self.contexts: dict[str, dict[str, Any]] = {}
        forbidden: set[str] = set()
        for split in SPLITS:
            split_dir = _split_dir(config, split)
            publications = {
                str(row["publication_id"]): row
                for row in read_jsonl(split_dir / "publication_profiles.jsonl")
            }
            studies = {
                str(row["study_id"]): row
                for row in read_jsonl(split_dir / "study_profiles.jsonl")
            }
            queries = {
                str(row["query_id"]): row
                for row in read_jsonl(split_dir / "benchmark_queries.jsonl")
            }
            index_records = {
                str(row["query_id"]): row
                for row in read_jsonl(split_dir / "index_audit.jsonl")
            }
            retrieval_records = {
                str(row["query_id"]): row
                for row in read_jsonl(split_dir / "retrieval_audit.jsonl")
            }
            store = StudyVectorStore(
                config,
                qdrant_client=self.qdrant_client,
                embedding_client=embedding_client,
                collection_namespace=_namespace(config, split),
            )
            store.configure_profiles(publications, studies)
            self.contexts[split] = {
                "publications": publications,
                "studies": studies,
                "queries": queries,
                "index": index_records,
                "retrieval": retrieval_records,
                "store": store,
            }
            forbidden.update(publications)
            forbidden.update(studies)
            for profile in publications.values():
                forbidden.update(
                    str(value)
                    for value in profile.get("registration_ids") or []
                    if value
                )
                if profile.get("trial_registration_id"):
                    forbidden.add(str(profile["trial_registration_id"]))
        self.forbidden_identifiers = tuple(sorted(forbidden, key=len, reverse=True))
        self.reviewed_feedback = load_reviewed_feedback(
            config.prompt_optimization.reviewed_feedback_path,
            {str(row["query_id"]) for row in _eligible_examples(config, "train")},
        )

    def _append_record(self, record: dict[str, Any]) -> None:
        with self.lock:
            self.records_path.parent.mkdir(parents=True, exist_ok=True)
            with self.records_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(canonical_json(record) + "\n")
                handle.flush()
                os.fsync(handle.fileno())

    def __call__(
        self, candidate: Candidate, example: dict[str, Any]
    ) -> tuple[float, dict[str, Any]]:
        return self.evaluate(candidate, example)

    def evaluate(
        self, candidate: Candidate, example: dict[str, Any], *, evaluation_phase: str = "optimization"
    ) -> tuple[float, dict[str, Any]]:
        errors = validate_candidate(
            candidate,
            max_chars=self.config.prompt_optimization.max_prompt_chars,
            forbidden_identifiers=self.forbidden_identifiers,
        )
        if errors:
            invalid_record = {
                    "candidate_sha256": candidate_hash(candidate),
                    "example_id": example.get("example_id"),
                    "split": example.get("split"),
                    "query_id": example.get("query_id"),
                    "score": -1.0,
                    "evaluation_phase": evaluation_phase,
                    "status": "invalid_prompt",
                    "guardrail_errors": errors,
                    "tool_usage": {},
                    "token_usage": {},
                    "latency_seconds": 0.0,
                }
            invalid_feedback = {
                "split": example.get("split"),
                "outcome": "invalid_prompt",
                "errors": errors,
            }
            if example.get("split") == "train" and self.config.prompt_optimization.feedback_mode == "evidence":
                try:
                    invalid_component_hashes = component_hashes(candidate)
                except ValueError:
                    invalid_component_hashes = {}
                invalid_feedback.update(format=MAIN_FEEDBACK_FORMAT, score=-1.0, behavior={},
                    identity={"candidate_sha256": candidate_hash(candidate), "component_sha256": invalid_component_hashes,
                              "query_id": example.get("query_id"), "example_id": example.get("example_id"),
                              "evaluation_phase": evaluation_phase, "trace_path": None},
                    execution_scope="No matcher execution occurred; prompt guardrail rejected the candidate.")
            invalid_record["reflection_feedback"] = invalid_feedback
            self._append_record(invalid_record)
            return -1.0, invalid_feedback
        split = str(example["split"])
        query_id = str(example["query_id"])
        context = self.contexts[split]
        query = context["queries"][query_id]
        publication = context["publications"][str(query["query_publication_id"])]
        prompts = prompt_bundle(candidate)
        result = self.query_runner(
            self.config,
            publication,
            context["studies"],
            context["publications"],
            context["store"],
            model=self.model,
            manager_prompt=prompts["manager"],
            comparison_prompt=prompts["comparison"],
        )
        trace_path = self.records_path.parent / "evaluation_traces" / f"{candidate_hash(candidate)[:16]}-{sha256_text(str(example['example_id']))[:16]}-{uuid.uuid4().hex}.json"
        write_json(trace_path, {"query": query, "candidate_sha256": candidate_hash(candidate), "evaluation_phase": evaluation_phase,
                                "manager_prompt": effective_manager_prompt(self.config, prompts["manager"]),
                                "comparison_prompt": prompts["comparison"] if self.config.agent.comparison_enabled else None,
                                "result": result})
        prediction = {
            "query_id": query_id,
            "query_publication_id": query["query_publication_id"],
            **result,
        }
        case = classify_case(
            query,
            prediction,
            prediction,
            context["index"][query_id],
            context["retrieval"][query_id],
            agent_max_search_depth=self.config.agent.max_search_depth,
            manual_review_all_failures=False,
        )
        if case["outcome"] == "correct":
            score = 1.0
        elif case["outcome"] == "missed_existing_study":
            score = 0.0
        else:
            score = -1.0
        evidence = case.get("evidence") or {}
        side_info = {
            "split": split,
            "expected_decision_type": query["expected_decision"],
            "outcome": case["outcome"],
            "failure_cause": case.get("primary_cause"),
            "failure_subtype": case.get("subtype"),
            "target_retrieval_rank": evidence.get("target_rank"),
            "target_disclosed": evidence.get("target_disclosed"),
            "target_inspected": evidence.get("target_inspected"),
            "target_compared": evidence.get("target_compared"),
            "search_calls": int((result.get("tool_usage") or {}).get("search_calls") or 0),
            "comparison_calls": int(
                (result.get("tool_usage") or {}).get("comparison_agent_calls") or 0
            ),
            "latency_seconds": result.get("latency_seconds"),
            "total_tokens": int(
                (result.get("token_usage") or {}).get("total_tokens")
                or (
                    int((result.get("token_usage") or {}).get("input_tokens") or 0)
                    + int((result.get("token_usage") or {}).get("output_tokens") or 0)
                )
            ),
            "guidance": (
                "Improve the selected component's decision, tool-use or evidence-verification instructions as applicable; "
                "do not encode study, publication, or registry identifiers."
                if score < 1
                else "Preserve the general behavior that produced this correct decision."
            ),
        }
        scope = failure_scope(case, comparison_optimizable="comparison" in self.components)
        if split == "train" and self.config.prompt_optimization.feedback_mode == "legacy_evidence":
            side_info["behavior"] = behavior_feedback(case, result, self.config.agent.max_search_depth)
            side_info["failure_scope"] = scope
            side_info["evidence_excerpt"] = evidence_feedback(
                publication=publication, query=query, result=result, case=case,
                context={**context, "max_search_depth": self.config.agent.max_search_depth}, forbidden_identifiers=self.forbidden_identifiers,
                max_chars=self.config.prompt_optimization.feedback_max_chars,
                reviewed_note=self.reviewed_feedback.get(query_id),
            )
        local_record = {
            "candidate_sha256": candidate_hash(candidate),
            "component_sha256": component_hashes(candidate),
            "example_id": example["example_id"],
            "split": split,
            "query_id": query_id,
            "score": score,
            "evaluation_phase": evaluation_phase,
            "failure_scope": scope,
            "reflection_feedback": side_info,
            "diagnosis": case,
            "trace_path": str(trace_path.relative_to(self.records_path.parent)),
            "tool_usage": result.get("tool_usage") or {},
            "token_usage": result.get("token_usage") or {},
            "latency_seconds": result.get("latency_seconds"),
            "status": result.get("status"),
        }
        if split == "train" and self.config.prompt_optimization.feedback_mode == "evidence":
            trace = read_json(trace_path)
            side_info, receipt = project_main_feedback(
                local_record, trace, context=context, max_depth=self.config.agent.max_search_depth,
                forbidden_identifiers=self.forbidden_identifiers, reviewed_note=self.reviewed_feedback.get(query_id))
            receipt["verification"] = verify_main_projection(
                local_record, trace, side_info, receipt, context=context,
                max_depth=self.config.agent.max_search_depth, reviewed_note=self.reviewed_feedback.get(query_id))
            receipt_path = self.run_dir / "feedback_receipts" / (trace_path.stem + ".json")
            write_json(receipt_path, receipt)
            local_record["feedback_projection_receipt"] = str(receipt_path.relative_to(self.run_dir))
            local_record["reflection_feedback"] = side_info
        self._append_record(local_record)
        return score, side_info


def _eligible_examples(config: MatcherConfig, split: str) -> list[dict[str, Any]]:
    path = _split_dir(config, split) / "optimization_examples.jsonl"
    if not path.is_file():
        raise FileNotFoundError("Run optimize-index before optimize-prompt")
    return [row for row in read_jsonl(path) if row.get("optimization_eligible")]


def _reflection_lm_kwargs(config: MatcherConfig) -> dict[str, Any]:
    """Route GEPA reflection to the configured OpenAI-compatible task server."""
    if (
        config.agent.provider == "openai_compatible"
        and config.prompt_optimization.reflection_model == f"openai/{config.agent.model}"
    ):
        api_key = os.environ.get(config.agent.api_key_env, "").strip()
        if not api_key:
            raise ValueError(f"{config.agent.api_key_env} is required for Gemma reflection")
        return {"api_base": config.agent.base_url, "api_key": api_key}
    return {}


def _validation_class_metrics(
    records: list[dict[str, Any]],
    *,
    candidate_sha256: str,
    examples: list[dict[str, Any]],
    queries: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    evaluated = {
        str(row["example_id"]): row
        for row in records
        if row.get("split") == "validation"
        and row.get("candidate_sha256") == candidate_sha256
        and row.get("example_id") is not None
    }
    if not all(str(example["example_id"]) in evaluated for example in examples):
        return None
    totals = Counter()
    correct = Counter()
    outcomes = Counter()
    for example in examples:
        expected = str(queries[str(example["query_id"])]["expected_decision"])
        decision_type = "existing" if expected == "match_existing" else "new"
        outcome = str(
            (evaluated[str(example["example_id"])].get("diagnosis") or {}).get(
                "outcome"
            )
        )
        totals[decision_type] += 1
        correct[decision_type] += outcome == "correct"
        outcomes[outcome] += 1
    if not totals["existing"] or not totals["new"]:
        return None
    existing_accuracy = correct["existing"] / totals["existing"]
    new_accuracy = correct["new"] / totals["new"]
    return {
        "existing_study_count": totals["existing"],
        "new_study_count": totals["new"],
        "existing_study_accuracy": existing_accuracy,
        "new_study_accuracy": new_accuracy,
        "balanced_exact_accuracy": (existing_accuracy + new_accuracy) / 2,
        "exact_assignment_accuracy": sum(correct.values()) / sum(totals.values()),
        "false_match_count": outcomes["false_match"],
        "false_match_rate_among_new": outcomes["false_match"] / totals["new"],
        "wrong_study_assignment_count": outcomes["wrong_study_assignment"],
        "missed_existing_study_count": outcomes["missed_existing_study"],
        "execution_failure_count": outcomes["execution_failure"],
        "outcomes": dict(sorted(outcomes.items())),
    }


def _manager_only_selector(state, trajectories, scores, parent_idx, parent_candidate):
    """Keep the frozen comparison component in the candidate, but never revise it."""
    return ["manager"]


def run_prompt_optimization(
    config: MatcherConfig,
    *,
    run_id: str | None = None,
    max_metric_calls: int | None = None,
    reflection_minibatch_size: int | None = None,
    components: Sequence[str] = ("manager",),
    seed_prompt_path: Path | None = None,
    comparison_prompt_path: Path | None = None,
    resume: bool = False,
    safe_pause: bool = False,
    failure_analysis_enabled: bool | None = None,
    regression_replay_size: int | None = None,
    optimizer: Callable[..., Any] | None = None,
    model: Any = None,
    qdrant_client: Any = None,
    query_runner: Callable[..., dict[str, Any]] = run_query,
    embedding_client: Any = None,
    reflection_lm: Any = None,
) -> dict[str, Any]:
    settings = config.prompt_optimization
    analysis_enabled = settings.failure_analysis_enabled if failure_analysis_enabled is None else failure_analysis_enabled
    reflection_model_label = settings.reflection_model or "injected-test-optimizer"
    reflection_role = None
    if reflection_lm is not None:
        from .optimizer_roles import BudgetedOpenAILM
        if not isinstance(reflection_lm, BudgetedOpenAILM) or reflection_lm.role != "reflection":
            raise ValueError("Injected paid reflection must use the budgeted OpenAI reflection role")
        if analysis_enabled:
            raise ValueError("Paid main-agent reflection injection requires analyst off")
        if (reflection_lm.settings.reasoning_effort != settings.reflection_reasoning_effort
                or reflection_lm.settings.max_output_tokens != settings.reflection_max_output_tokens):
            raise ValueError("Injected reflection effort/output limits differ from optimizer settings")
        reflection_role = dict(reflection_lm.provenance)
        reflection_role["budget_settings"] = dict(reflection_lm.ledger.settings)
        reflection_model_label = "openai/" + reflection_lm.settings.model
    components = tuple(components)
    if components not in {("manager",), ("manager", "comparison")}:
        raise ValueError("Components must be manager or manager comparison (in that order)")
    if not config.agent.comparison_enabled and "comparison" in components:
        raise ValueError("Cannot optimize the comparison prompt while the comparison subagent is disabled")
    seed_manager = effective_manager_prompt(config, seed_prompt_path.read_text(encoding="utf-8") if seed_prompt_path else MANAGER_PROMPT)
    if comparison_prompt_path is not None and (components != ("manager",) or not config.agent.comparison_enabled):
        raise ValueError("A frozen comparison prompt requires manager-only optimization with comparison enabled")
    comparison_seed = comparison_prompt_path.read_text(encoding="utf-8") if comparison_prompt_path else COMPARISON_PROMPT
    if not comparison_seed.strip():
        raise ValueError("Comparison prompt must be nonempty")
    seed_candidate: Candidate = (
        {"manager": seed_manager, "comparison": comparison_seed}
        if len(components) == 2 or comparison_prompt_path is not None else seed_manager
    )
    replay_size = settings.regression_replay_size if regression_replay_size is None else regression_replay_size
    if replay_size < 0:
        raise ValueError("Regression replay size cannot be negative")
    live_gepa = optimizer is None
    dataset_manifest = config.optimization_dataset_dir / "manifest.json"
    index_summary = config.optimization_dataset_dir / "index_summary.json"
    if not dataset_manifest.is_file() or not index_summary.is_file():
        raise FileNotFoundError("Run optimize-prepare and optimize-index before optimize-prompt")
    dataset_metadata = read_json(dataset_manifest)
    index_metadata = read_json(index_summary)
    if (
        dataset_metadata.get("config_hash") != config.config_hash
        or index_metadata.get("config_hash") != config.config_hash
        or index_metadata.get("dataset_manifest_sha256") != sha256_file(dataset_manifest)
    ):
        raise ValueError(
            "Prompt-optimization data uses a different config; re-prepare and re-index"
        )
    if optimizer is None and not settings.reflection_model:
        raise ValueError(
            "GEPA_REFLECTION_MODEL must be configured, for example openai/<model>"
        )
    active_run_id = run_id or _run_id()
    run_dir = config.optimization_runs_dir / active_run_id
    if resume and not (run_dir / "gepa/gepa_state.bin").is_file():
        raise ValueError("Resume requires a saved GEPA checkpoint")
    if not resume and run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError(f"Prompt-optimization run already exists: {run_dir}")
    train = _eligible_examples(config, "train")
    validation = _eligible_examples(config, "validation")
    if not train or not validation:
        raise ValueError(
            "Prompt optimization needs eligible training and validation queries"
        )
    train_loader = _ExampleLoader(train)
    validation_loader = _ExampleLoader(validation)
    if set(train_loader.all_ids()) & set(validation_loader.all_ids()):
        raise ValueError("Training and validation example IDs overlap")
    budget = int(
        settings.max_metric_calls if max_metric_calls is None else max_metric_calls
    )
    minibatch_size = int(
        settings.reflection_minibatch_size
        if reflection_minibatch_size is None else reflection_minibatch_size
    )
    if minibatch_size <= 0:
        raise ValueError("Reflection minibatch size must be positive")
    if budget <= 0:
        raise ValueError("Prompt-optimization metric-call budget must be positive")
    if optimizer is None and budget <= len(validation):
        raise ValueError(
            "Prompt-optimization budget must exceed the initial full validation "
            f"evaluation ({len(validation)} metric calls)"
        )
    if settings.require_full_train_coverage and optimizer is None:
        needed = math.ceil(len(train) / minibatch_size)
        if settings.max_candidate_proposals < needed:
            raise ValueError(
                "Full training coverage needs at least "
                f"{needed} proposal iterations for {len(train)} cases "
                f"at minibatch size {minibatch_size}"
            )
        if budget < len(validation) + len(train):
            raise ValueError(
                "Full training coverage needs at least one metric call per "
                "training and validation case"
            )
    run_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "schema_version": OPTIMIZATION_SCHEMA_VERSION,
        "run_id": active_run_id,
        "config_hash": config.config_hash,
        "comparison_enabled": config.agent.comparison_enabled,
        "seed_prompt_source": str(seed_prompt_path) if seed_prompt_path else "built-in",
        "gepa_version": _package_version("gepa"),
        "litellm_version": _package_version("litellm"),
        "task_model": {
            "provider": config.agent.provider,
            "model": config.agent.model,
        },
        "reflection_model": reflection_model_label,
        "optimizer_roles": {"reflection": reflection_role, "analyst": None} if reflection_role else None,
        "manager_seed_prompt_sha256": sha256_text(seed_manager),
        "comparison_prompt_sha256": sha256_text(comparison_seed),
        "frozen_comparison_prompt_source": str(comparison_prompt_path) if comparison_prompt_path else None,
        "reflection_reasoning_effort": settings.reflection_reasoning_effort,
        "analyst_reasoning_effort": settings.analyst_reasoning_effort,
        "reflection_max_output_tokens": settings.reflection_max_output_tokens,
        "analyst_max_output_tokens": settings.analyst_max_output_tokens,
        "seed_candidate_sha256": candidate_hash(seed_candidate),
        "train_example_ids": [row["example_id"] for row in train],
        "validation_example_ids": [row["example_id"] for row in validation],
        "requested_optimization_studies": settings.total_studies,
        "train_study_count": settings.train_studies,
        "validation_study_count": settings.validation_studies,
        "held_out_test_study_ids": read_json(
            config.sample_dir / "manifest.json"
        ).get("selected_study_ids")
        or [],
        "max_metric_calls": budget,
        "engine": {
            "example_id_scheme": "split-prefixed-query-id",
            "max_workers": settings.max_workers,
            "max_candidate_proposals": settings.max_candidate_proposals,
            "cache_evaluation": settings.cache_evaluation,
            "reflection_minibatch_size": minibatch_size,
            "require_full_train_coverage": settings.require_full_train_coverage,
            "skip_perfect_score": settings.skip_perfect_score,
            "max_prompt_chars": settings.max_prompt_chars,
            "feedback_mode": settings.feedback_mode,
            "feedback_format": MAIN_FEEDBACK_FORMAT if settings.feedback_mode == "evidence" else settings.feedback_mode,
            "pause_checkpoint_format": "main-agent-resume-v1" if safe_pause else None,
            "feedback_max_chars": settings.feedback_max_chars,
            "failure_analysis_enabled": analysis_enabled,
            "failure_analysis_max_calls": settings.failure_analysis_max_calls,
            "failure_analysis_max_read_chars": settings.failure_analysis_max_read_chars,
            "failure_analysis_page_chars": settings.failure_analysis_page_chars,
            "regression_replay_size": replay_size,
            "regression_max_regressions": settings.regression_max_regressions,
            "replay_policy": "prior_fixes_and_successes_with_class_balanced_fresh_training_fill_v2",
            "proposal_quality_policy": MAIN_PROMPT_QUALITY_POLICY,
            "reflection_request_format": REFLECTION_REQUEST_FORMAT,
            "analyst_evidence_policy": "visibility_scoped_receipts_and_membership_claim_checks_v3",
            "components": list(components),
            "module_selector": "manager_only_frozen_comparison" if comparison_prompt_path is not None else "round_robin",
        },
        "input_sha256": {
            f"{split}/{name}": sha256_file(_split_dir(config, split) / name)
            for split in SPLITS
            for name in (
                "manifest.json",
                "optimization_examples.jsonl",
                "index_audit.jsonl",
                "retrieval_audit.jsonl",
                "publication_profiles.jsonl",
                "study_profiles.jsonl",
            )
        },
    }
    provenance["reviewed_feedback_sha256"] = (
        sha256_file(settings.reviewed_feedback_path) if settings.reviewed_feedback_path else None
    )
    provenance["optimizer_source_sha256"] = {
        name: sha256_file(Path(__file__).with_name(name))
        for name in ("prompt_optimization.py", "optimization_feedback.py", "optimization_strategy.py", "optimization_analysis.py", "optimization_candidate.py", "config.py", "agent.py", "dataset.py", "retrieval.py", "vector_store.py", "failure_analysis.py", "evidence.py", "models.py", "full_text_contract.py", "main_resume.py", "comparison_resume.py")
    }
    provenance["optimizer_source_sha256"]["comparison_fulltext.py"] = sha256_file(Path(__file__).with_name("comparison_fulltext.py"))
    if resume:
        old = read_json(run_dir / "provenance_manifest.json")
        if old.get("engine", {}).get("feedback_format", "legacy-bounded-v1") != provenance["engine"]["feedback_format"]:
            raise ValueError("Cannot resume with a different feedback format; preserve the original checkpoint and implementation")
        for key in ("config_hash", "seed_candidate_sha256", "input_sha256", "max_metric_calls", "engine", "gepa_version", "reflection_model", "task_model"):
            if old.get(key) != provenance.get(key):
                raise ValueError(f"Resume provenance mismatch: {key}")
        for name, digest in old.get("optimizer_source_sha256", {}).items():
            if name not in {"prompt_optimization.py", "optimization_strategy.py"} and provenance["optimizer_source_sha256"].get(name) != digest:
                raise ValueError(f"Task/analysis source changed since checkpoint: {name}")
        write_json(run_dir / "resume_code_provenance.json", provenance)
    else:
        write_json(run_dir / "provenance_manifest.json", provenance)
    save_candidate(run_dir, "seed", seed_candidate)
    context = reflection_context(config, components=components)
    write_json(run_dir / "reflection_context.json", context)
    if settings.reviewed_feedback_path:
        shutil.copyfile(settings.reviewed_feedback_path, run_dir / "reviewed_feedback.jsonl")
    evaluator = PromptOptimizationEvaluator(
        config,
        run_dir,
        model=model,
        qdrant_client=qdrant_client,
        query_runner=query_runner,
        embedding_client=embedding_client,
        components=components,
    )
    gepa_config: Any = None
    analysis_lm: Any = None
    pause = checkpoint = None
    if optimizer is None:
        try:
            from gepa.optimize_anything import (
                EngineConfig,
                GEPAConfig,
                ReflectionConfig,
                optimize_anything,
            )
        except ImportError as exc:
            raise ValueError(
                "Install prompt-optimization dependencies from requirements-optimizer.txt"
            ) from exc
        from .comparison_analyst_model import create_reflection_lm, create_analyst_lm
        if reflection_lm is None:
            reflection_lm = create_reflection_lm(config)
        analyst = None
        if analysis_enabled:
            analysis_lm = create_analyst_lm(config)
            analyst = ArtifactFailureAnalyst(
                analysis_lm, run_dir, evaluator.contexts["train"],
                {str(row["query_id"]) for row in train}, evaluator.reviewed_feedback,
                max_calls=settings.failure_analysis_max_calls,
                max_read_chars=settings.failure_analysis_max_read_chars,
                page_chars=settings.failure_analysis_page_chars,
            )
        reflection_strategy = RecordedReflection(reflection_lm, context, run_dir, analyst=analyst)
        acceptance = TrainingRegressionAcceptance(
            evaluator, train, run_dir,
            size=replay_size,
            max_regressions=settings.regression_max_regressions,
            budget=budget, validation_size=len(validation),
            workers=settings.max_workers, seed=settings.seed,
            expected_decisions={str(row["example_id"]): evaluator.contexts["train"]["queries"][str(row["query_id"])]["expected_decision"] for row in train},
        )
        optimizer = optimize_anything
        if resume and not safe_pause:
            from .optimization_resume import restore_strategy, restore_lm_usage
            restore_strategy(reflection_strategy, acceptance, run_dir)
            writer_receipts = [u for p in sorted((run_dir / "proposals").glob("*.json"))
                               for u in read_json(p).get("reflection_model_usage", [])]
            restore_lm_usage(reflection_lm, writer_receipts)
            if analysis_lm is not None:
                analyst_receipts = [u for p in sorted((run_dir / "failure_analysis").glob("*/report.json"))
                                    for u in read_json(p).get("per_call_model_usage", [])]
                restore_lm_usage(analysis_lm, analyst_receipts)
        sampling_options, reflection_options, control_options = {}, {}, {}
        if safe_pause:
            from .main_resume import MainCheckpoint, main_sampling
            from .comparison_resume import PauseControl
            rng, sampler, selector = main_sampling(minibatch_size, int(sha256_text(settings.seed)[:8],16))
            checkpoint = MainCheckpoint(run_dir, evaluator, reflection_strategy, acceptance, sampler, rng,
                                        {'reflection':reflection_lm, 'analyst':analysis_lm})
            if resume:
                checkpoint.restore()
                for marker in ['PAUSE','gepa/gepa.stop']:(run_dir / marker).unlink(missing_ok=True)
            pause = PauseControl(run_dir)
            sampling_options = {'candidate_selection_strategy':selector}
            reflection_options = {'batch_sampler':sampler}
            control_options = {'stop_callbacks':pause, 'callbacks':[checkpoint]}
        gepa_config = GEPAConfig(
            engine=EngineConfig(
                run_dir=str(run_dir / "gepa"),
                seed=int(sha256_text(settings.seed)[:8], 16),
                max_metric_calls=budget,
                max_candidate_proposals=settings.max_candidate_proposals,
                parallel=settings.max_workers > 1,
                max_workers=settings.max_workers,
                cache_evaluation=settings.cache_evaluation,
                capture_stdio=False,
                acceptance_criterion=acceptance,
                **sampling_options,
            ),
            reflection=ReflectionConfig(
                reflection_lm=reflection_lm,
                reflection_strategy=reflection_strategy,
                reflection_prompt_template=None,
                reflection_minibatch_size=minibatch_size,
                module_selector=_manager_only_selector if comparison_prompt_path is not None else "round_robin",
                skip_perfect_score=settings.skip_perfect_score,
                perfect_score=1.0 if settings.skip_perfect_score else None,
                **reflection_options,
            ),
            **control_options,
        )
        def optimize():
            return optimizer(seed_candidate=seed_candidate, evaluator=evaluator, dataset=train_loader,
                             valset=validation_loader, config=gepa_config)
        write_json(run_dir / 'run_status.json', {'status':'running','run_id':active_run_id,'resume':resume})
        try:
            if pause is not None:
                with pause.signals(): result = optimize()
            else:
                result = optimize()
        except BaseException as exc:
            write_json(run_dir / 'run_status.json', {'status':'failed','run_id':active_run_id,'error_type':type(exc).__name__})
            raise
    else:
        result = optimizer(
            seed_candidate=seed_candidate,
            evaluator=evaluator,
            dataset=train_loader,
            valset=validation_loader,
            objective=SCORING_OBJECTIVE,
            background=canonical_json(context),
            config=None,
        )
    best_prompt = result.best_candidate
    if isinstance(best_prompt, dict) != isinstance(seed_candidate, dict):
        raise ValueError("GEPA changed the candidate component structure")
    prompt_errors = validate_candidate(
        best_prompt,
        max_chars=settings.max_prompt_chars,
        forbidden_identifiers=evaluator.forbidden_identifiers,
    )
    if prompt_errors:
        raise ValueError("GEPA best prompt failed guardrails: " + "; ".join(prompt_errors))
    save_candidate(run_dir, "best", best_prompt)
    raw_result = result.to_dict() if hasattr(result, "to_dict") else {}
    write_json(run_dir / "gepa_result.json", raw_result)
    records = (
        list(read_jsonl(run_dir / "metric_evaluations.jsonl"))
        if (run_dir / "metric_evaluations.jsonl").is_file()
        else []
    )
    validation_queries = {
        str(row["query_id"]): row
        for row in read_jsonl(_split_dir(config, "validation") / "benchmark_queries.jsonl")
    }
    seed_validation = _validation_class_metrics(
        records,
        candidate_sha256=candidate_hash(seed_candidate),
        examples=validation,
        queries=validation_queries,
    )
    best_validation = _validation_class_metrics(
        records,
        candidate_sha256=candidate_hash(best_prompt),
        examples=validation,
        queries=validation_queries,
    )
    if live_gepa and (seed_validation is None or best_validation is None):
        raise RuntimeError(
            "Incomplete seed or best validation records; do not use this prompt. "
            "Check GEPA cache IDs and rerun with a fresh run ID."
        )
    interrupted_records = list(read_jsonl(run_dir / "interrupted_evaluations.jsonl")) if (run_dir / "interrupted_evaluations.jsonl").exists() else []
    token_usage = aggregate_token_usage(records + interrupted_records)
    task_cost = estimate_cost(config, token_usage=token_usage)
    reflection_lm = (
        getattr(getattr(gepa_config, "reflection", None), "reflection_lm", None)
        if gepa_config is not None
        else None
    )
    reflection_cost = {
        "model": reflection_model_label,
        "input_tokens": int(getattr(reflection_lm, "total_tokens_in", 0) or 0),
        "output_tokens": int(getattr(reflection_lm, "total_tokens_out", 0) or 0),
        "reasoning_output_tokens": int(getattr(reflection_lm, "total_reasoning_tokens", 0) or 0),
        "cached_input_tokens": int(getattr(reflection_lm, "total_cached_input_tokens", 0) or 0),
        "cached_usage_reported_calls": int(getattr(reflection_lm, "cached_usage_calls", 0) or 0),
        "provider_reported_cost_usd": round(
            float(getattr(reflection_lm, "total_cost", 0.0) or 0.0), 8
        ),
        "cost_available": reflection_lm is not None
        and hasattr(reflection_lm, "total_cost"),
    }
    cost = {
        "task_model": task_cost,
        "reflection_model": reflection_cost,
        "failure_analysis_model": {
            "enabled": analysis_enabled,
            "model": settings.reflection_model if analysis_enabled else None,
            "input_tokens": int(getattr(analysis_lm, "total_tokens_in", 0) or 0),
            "output_tokens": int(getattr(analysis_lm, "total_tokens_out", 0) or 0),
            "reasoning_output_tokens": int(getattr(analysis_lm, "total_reasoning_tokens", 0) or 0),
            "cached_input_tokens": int(getattr(analysis_lm, "total_cached_input_tokens", 0) or 0),
            "cached_usage_reported_calls": int(getattr(analysis_lm, "cached_usage_calls", 0) or 0),
            "provider_reported_cost_usd": round(float(getattr(analysis_lm, "total_cost", 0.0) or 0.0), 8),
            "cost_available": analysis_lm is not None and hasattr(analysis_lm, "total_cost"),
        },
        "estimated_total_cost_usd": round(
            float(task_cost["estimated_total_cost_usd"])
            + float(reflection_cost["provider_reported_cost_usd"])
            + float(getattr(analysis_lm, "total_cost", 0.0) or 0.0),
            8,
        ),
        "estimate_not_invoice": True,
    }
    write_json(run_dir / "cost_estimate.json", cost)
    summary = {
        "schema_version": OPTIMIZATION_SCHEMA_VERSION,
        "run_id": active_run_id,
        "seed_prompt_sha256": sha256_text(seed_manager),
        "best_prompt_sha256": component_hashes(best_prompt)["manager"],
        "seed_candidate_sha256": candidate_hash(seed_candidate),
        "best_candidate_sha256": candidate_hash(best_prompt),
        "seed_component_sha256": component_hashes(seed_candidate),
        "best_component_sha256": component_hashes(best_prompt),
        "optimized_components": list(components),
        "best_validation_score": (
            float(result.val_aggregate_scores[result.best_idx])
            if getattr(result, "val_aggregate_scores", None)
            else None
        ),
        "seed_validation_class_metrics": seed_validation,
        "best_validation_class_metrics": best_validation,
        "validation_no_regression": (
            {
                "existing_study_accuracy": (
                    best_validation["existing_study_accuracy"]
                    >= seed_validation["existing_study_accuracy"]
                ),
                "new_study_accuracy": (
                    best_validation["new_study_accuracy"]
                    >= seed_validation["new_study_accuracy"]
                ),
                "false_match_rate": (
                    best_validation["false_match_rate_among_new"]
                    <= seed_validation["false_match_rate_among_new"]
                ),
            }
            if seed_validation is not None and best_validation is not None
            else None
        ),
        "candidate_count": int(getattr(result, "num_candidates", 0)),
        "total_metric_calls": getattr(result, "total_metric_calls", len(records)),
        "recorded_metric_evaluation_count": len(records),
        "metric_call_accounting": (
            "total_metric_calls is GEPA budget accounting, including charged replay calls; "
            "recorded_metric_evaluation_count counts actual evaluator calls. GEPA adapter cache "
            "hits can consume engine budget without producing a new evaluator record."
        ),
        "regression_replay_evaluation_count": sum(
            row.get("evaluation_phase") == "regression_replay" for row in records
        ),
        "failure_layers": dict(sorted(Counter(
            (row.get("failure_scope") or {}).get("layer", "invalid_prompt") for row in records
        ).items())),
        "training_coverage": {
            "eligible_count": len(train),
            "evaluated_count": len({
                str(row["example_id"])
                for row in records if row.get("split") == "train"
            }),
        },
        "recorded_outcomes": dict(
            sorted(
                Counter(
                    str((row.get("diagnosis") or {}).get("outcome"))
                    for row in records
                ).items()
            )
        ),
        "estimated_cost": cost,
        "held_out_test_evaluated": False,
    }
    paused = pause is not None and pause() and checkpoint.iterations < settings.max_candidate_proposals and result.total_metric_calls < budget
    missing_training = sorted(set(train_loader.all_ids()) - {str(row['example_id']) for row in records if row.get('split') == 'train'})
    summary.update(status='paused' if paused else ('incomplete_training_coverage' if settings.require_full_train_coverage and missing_training else 'completed'),
                   iterations_completed=checkpoint.iterations if checkpoint is not None else None,
                   missing_training_ids=missing_training)
    write_json(run_dir / "optimization_summary.json", summary)
    write_json(run_dir / 'run_status.json', {'status':summary['status'],'run_id':active_run_id})
    if paused:
        print('Paused safely. Progress saved; internet may now be disconnected. Resume with the same run ID.', flush=True)
        return summary
    if (
        settings.require_full_train_coverage
        and summary["training_coverage"]["evaluated_count"] < len(train)
    ):
        raise RuntimeError(
            "GEPA stopped before evaluating every training case; see "
            f"{run_dir / 'optimization_summary.json'}"
        )
    write_json(config.optimization_runs_dir / "latest_run.json", {"run_id": active_run_id})
    return summary


def resolve_optimization_run(config: MatcherConfig, run: str) -> Path:
    if run == "latest":
        pointer = config.optimization_runs_dir / "latest_run.json"
        if not pointer.is_file():
            raise FileNotFoundError("No latest prompt-optimization run is recorded")
        run = str(read_json(pointer)["run_id"])
    run_dir = config.optimization_runs_dir / run
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Prompt-optimization run not found: {run_dir}")
    return run_dir


def evaluate_optimized_prompt(
    config: MatcherConfig,
    *,
    optimization_run: str = "latest",
    run_id: str | None = None,
    prompt_variant: str = "best",
    model: Any = None,
    vector_store: StudyVectorStore | None = None,
) -> dict[str, Any]:
    optimization_dir = resolve_optimization_run(config, optimization_run)
    provenance_path = optimization_dir / "provenance_manifest.json"
    if not provenance_path.is_file():
        raise FileNotFoundError(f"Optimization provenance not found: {provenance_path}")
    provenance = read_json(provenance_path)
    if provenance.get("config_hash") != config.config_hash:
        raise ValueError("Optimization run uses a different matcher config")
    if prompt_variant not in {"seed", "best"}:
        raise ValueError("prompt_variant must be seed or best")
    bundle_path = optimization_dir / f"{prompt_variant}_prompts.json"
    if bundle_path.is_file():
        prompts = prompt_bundle(read_json(bundle_path))
        summary = read_json(optimization_dir / "optimization_summary.json")
        expected_hashes = summary.get(f"{prompt_variant}_component_sha256")
        if expected_hashes is not None and component_hashes(prompts) != expected_hashes:
            raise ValueError("Saved optimization prompts do not match recorded hashes")
    elif provenance.get("engine", {}).get("components") == ["manager", "comparison"]:
        raise FileNotFoundError(f"Optimized prompt pair not found: {bundle_path}")
    else:
        # Legacy manager-only runs saved no comparison prompt artifact.
        prompt_path = optimization_dir / f"{prompt_variant}_prompt.txt"
        if not prompt_path.is_file():
            raise FileNotFoundError(f"Optimization prompt not found: {prompt_path}")
        prompts = prompt_bundle(prompt_path.read_text(encoding="utf-8"))
    active_run_id = (
        run_id or f"optimized-{optimization_dir.name}-{prompt_variant}-{_run_id()}"
    )
    manifest = run_sample(
        config,
        run_id=active_run_id,
        resume=False,
        vector_store=vector_store,
        model=model,
        manager_prompt=prompts["manager"],
        comparison_prompt=prompts["comparison"],
    )
    manifest["prompt_optimization_run"] = optimization_dir.name
    manifest["prompt_optimization_variant"] = prompt_variant
    manifest["prompt_optimization_summary_sha256"] = sha256_file(
        optimization_dir / "optimization_summary.json"
    )
    write_json(config.runs_dir / active_run_id / "run_manifest.json", manifest)
    return manifest
