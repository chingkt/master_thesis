from __future__ import annotations

import csv
import hashlib
import html
import io as textio
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable
from urllib.parse import quote
from urllib.parse import urlparse

from .config import PipelineConfig
from .dedup import DisjointSet, conservative_clusters, stable_cluster_id
from .io import (
    canonical_json,
    normalize_pmid,
    path_fingerprint,
    read_json,
    read_jsonl,
    safe_filename,
    sha256_file,
    write_json,
    write_jsonl,
    write_bytes,
    write_text,
)
from .models import StageContext, StageResult
from .pdf_store import (
    download_status_path,
    load_all_publication_file_manifests,
    publication_file_manifest_path,
    summarize_pdf_store_state,
    validate_pdf_store,
)
from .statistics import (
    category_overlap_statistics,
    category_statistics,
    publication_year_statistics,
    summarize_study_publications,
)
from .stage_visualizations import render_pipeline_stage_visualizations
from .trial_registration import scan_study
from .visualization import (
    render_final_dataset_comparison,
    render_selected_evaluation_comparison,
)


STAGE_DIRS = {
    "01-parse": "01_parsed",
    "02-included": "02_included",
    "03-normalize": "03_normalized",
    "04-pdf-verify": "04_verified_pdf",
    "04b-pdf-download": "04b_downloaded_pdf",
    "05-who": "05_who",
    "06-select": "06_selected",
    "07-export": "07_final",
}


def stage_dir(config: PipelineConfig, stage_id: str) -> Path:
    return config.paths.work_dir / STAGE_DIRS[stage_id]


def _review_json_files(path: Path) -> list[Path]:
    return sorted(
        candidate
        for candidate in path.glob("*.json")
        if candidate.name not in {"_batch_summary.json", "summary.json"}
    )


def _validate_review(payload: Any, source: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not isinstance(payload, dict):
        raise ValueError(f"Review JSON must be an object: {source}")
    review = payload.get("review")
    studies = payload.get("studies")
    if not isinstance(review, dict) or not isinstance(studies, list):
        raise ValueError(f"Review JSON lacks review/studies fields: {source}")
    if not review.get("title") and not review.get("doi"):
        raise ValueError(f"Review JSON lacks both title and DOI: {source}")
    if any(not isinstance(study, dict) for study in studies):
        raise ValueError(f"Review contains a non-object study: {source}")
    for study_index, study in enumerate(studies):
        if not isinstance(study.get("included_in_review"), bool):
            raise ValueError(
                f"Study lacks a boolean included_in_review at {source}:{study_index}"
            )
        publications = study.get("publications")
        if not isinstance(publications, list) or any(
            not isinstance(publication, dict) for publication in publications
        ):
            raise ValueError(
                f"Study has an invalid publications list at {source}:{study_index}"
            )
    return review, studies


def _reset_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def parse_stage(context: StageContext) -> StageResult:
    config = context.config
    output_dir = stage_dir(config, "01-parse")
    reviews_dir = output_dir / "reviews"
    index_path = output_dir / "review_index.jsonl"
    summary_path = output_dir / "summary.json"

    use_snapshot = context.mode == "snapshot" and config.paths.parsed_reviews_snapshot
    if use_snapshot:
        source_dir = config.paths.parsed_reviews_snapshot
        if source_dir is None or not source_dir.exists():
            raise FileNotFoundError(f"Parsed review snapshot not found: {source_dir}")
        source_kind = "snapshot"
        files = _review_json_files(source_dir)
    else:
        from .cochrane_parser import parse_cochrane_html_file

        source_dir = config.paths.input_html
        if not source_dir.exists():
            raise FileNotFoundError(f"Cochrane HTML directory not found: {source_dir}")
        html_files = sorted(source_dir.glob("*.html"))
        if not html_files:
            raise ValueError(f"No HTML files found in {source_dir}")
        stems = [path.stem.casefold() for path in html_files]
        duplicates = [stem for stem, count in Counter(stems).items() if count > 1]
        if duplicates:
            raise ValueError(f"Duplicate HTML output stems: {duplicates[:10]}")
        _reset_directory(reviews_dir)
        files = []
        failures = []
        for html_path in html_files:
            try:
                parsed = parse_cochrane_html_file(html_path).to_dict()
                parsed["review"]["source_html_file"] = html_path.name
                output_path = reviews_dir / f"{html_path.stem}.json"
                write_json(output_path, parsed)
                files.append(output_path)
            except Exception as exc:  # noqa: BLE001 - aggregate all parser failures.
                failures.append({"file": html_path.name, "error": f"{type(exc).__name__}: {exc}"})
        if failures:
            write_json(output_dir / "parse_failures.json", failures)
            raise RuntimeError(f"Failed to parse {len(failures)} Cochrane HTML files")
        source_kind = "generated"

    if not files:
        raise ValueError(f"No review JSON files found in {source_dir}")
    rows: list[dict[str, Any]] = []
    study_count = 0
    publication_count = 0
    publication_count_distribution: Counter[int] = Counter()
    for path in files:
        payload = read_json(path)
        review, studies = _validate_review(payload, path)
        publications = sum(len(study.get("publications") or []) for study in studies)
        study_count += len(studies)
        publication_count += publications
        publication_count_distribution.update(
            len(study.get("publications") or []) for study in studies
        )
        rows.append(
            {
                "file_name": path.name,
                "review_doi": review.get("doi"),
                "review_title": review.get("title"),
                "study_entity_count": len(studies),
                "publication_record_count": publications,
                "source_kind": source_kind,
            }
        )
    rows.sort(key=lambda row: row["file_name"])
    summary = {
        "review_count": len(rows),
        "study_entity_count": study_count,
        "publication_record_count": publication_count,
        "studies_with_zero_publications": publication_count_distribution.get(0, 0),
        "studies_with_one_publication": publication_count_distribution.get(1, 0),
        "studies_with_more_than_one_publication": sum(
            count
            for publication_total, count in publication_count_distribution.items()
            if publication_total > 1
        ),
        "publication_count_distribution": {
            str(publication_total): count
            for publication_total, count in sorted(publication_count_distribution.items())
        },
        "source_kind": source_kind,
    }
    write_jsonl(index_path, rows)
    write_json(summary_path, summary)
    return StageResult(
        outputs=[index_path, summary_path] + ([reviews_dir] if source_kind == "generated" else []),
        inputs=[source_dir],
        statistics=summary,
    )


def _parsed_reviews_dir(config: PipelineConfig) -> Path:
    summary = read_json(stage_dir(config, "01-parse") / "summary.json")
    if summary["source_kind"] == "snapshot":
        if config.paths.parsed_reviews_snapshot is None:
            raise ValueError("Snapshot parse summary has no configured parsed review directory")
        return config.paths.parsed_reviews_snapshot
    return stage_dir(config, "01-parse") / "reviews"


def included_stage(context: StageContext) -> StageResult:
    config = context.config
    input_dir = _parsed_reviews_dir(config)
    output_dir = stage_dir(config, "02-included")
    reviews_dir = output_dir / "reviews"
    index_path = output_dir / "review_index.jsonl"
    summary_path = output_dir / "summary.json"
    _reset_directory(reviews_dir)

    included_studies = excluded_studies = 0
    included_publications = excluded_publications = 0
    included_distribution: Counter[int] = Counter()
    excluded_distribution: Counter[int] = Counter()
    rows: list[dict[str, Any]] = []
    for source_path in _review_json_files(input_dir):
        payload = read_json(source_path)
        review, studies = _validate_review(payload, source_path)
        kept: list[dict[str, Any]] = []
        for source_study_index, study in enumerate(studies):
            publications = len(study.get("publications") or [])
            if study.get("included_in_review") is True:
                kept_study = dict(study)
                kept_study["source_study_index"] = source_study_index
                kept.append(kept_study)
                included_studies += 1
                included_publications += publications
                included_distribution[publications] += 1
            else:
                excluded_studies += 1
                excluded_publications += publications
                excluded_distribution[publications] += 1
        normalized_review = dict(review)
        source_html = normalized_review.get("source_html_file")
        if source_html:
            normalized_review["source_html_file"] = Path(str(source_html)).name
        output_path = reviews_dir / source_path.name
        write_json(output_path, {"review": normalized_review, "studies": kept})
        rows.append(
            {
                "file_name": output_path.name,
                "review_doi": review.get("doi"),
                "included_study_entity_count": len(kept),
                "included_publication_record_count": sum(
                    len(study.get("publications") or []) for study in kept
                ),
            }
        )
    rows.sort(key=lambda row: row["file_name"])
    summary = {
        "review_count": len(rows),
        "study_entity_count": included_studies,
        "publication_record_count": included_publications,
        "excluded_study_entity_count": excluded_studies,
        "excluded_publication_record_count": excluded_publications,
        "included_studies_with_one_publication": included_distribution.get(1, 0),
        "included_studies_with_more_than_one_publication": sum(
            count for total, count in included_distribution.items() if total > 1
        ),
        "included_publication_count_distribution": {
            str(total): count for total, count in sorted(included_distribution.items())
        },
        "excluded_publication_count_distribution": {
            str(total): count for total, count in sorted(excluded_distribution.items())
        },
        "included_study_retention": round(
            included_studies / (included_studies + excluded_studies), 6
        )
        if included_studies + excluded_studies
        else 0.0,
        "included_publication_retention": round(
            included_publications / (included_publications + excluded_publications), 6
        )
        if included_publications + excluded_publications
        else 0.0,
    }
    write_jsonl(index_path, rows)
    write_json(summary_path, summary)
    return StageResult(
        outputs=[reviews_dir, index_path, summary_path],
        inputs=[input_dir, stage_dir(config, "01-parse") / "review_index.jsonl"],
        statistics=summary,
    )


def study_entity_id(
    source_file: str,
    source_section: Any,
    review_doi: Any,
    study_index: int,
    canonical_key: Any,
) -> str:
    return "::".join(
        str(value)
        for value in (source_file, source_section, review_doi, study_index, canonical_key)
        if value is not None and str(value) != ""
    )


def _publication_record(publication: dict[str, Any], pmid: str) -> dict[str, Any]:
    return {
        "publication_id": f"pmid:{pmid}",
        "publication_type": "pubmed_article",
        "pmid": pmid,
        "title": publication.get("title"),
        "authors_raw": publication.get("authors_raw"),
        "authors": publication.get("authors") or [],
        "journal": publication.get("journal"),
        "year": publication.get("year"),
        "volume": publication.get("volume"),
        "issue": publication.get("issue"),
        "pages": publication.get("pages"),
        "doi": publication.get("doi"),
        "pubmed_url": publication.get("pubmed_url"),
        "abstract": publication.get("abstract"),
    }


def _publication_quality(row: dict[str, Any]) -> tuple[int, str]:
    score = sum(
        bool(row.get(field))
        for field in ("title", "authors", "journal", "year", "doi", "abstract")
    )
    return score, canonical_json(row)


def _one_to_one_publication_links(
    links: Iterable[tuple[str, str]],
) -> tuple[set[tuple[str, str]], set[str]]:
    link_pairs = set(links)
    studies_by_publication: dict[str, set[str]] = defaultdict(set)
    for study_id, publication_id in link_pairs:
        studies_by_publication[publication_id].add(study_id)
    ambiguous_publication_ids = {
        publication_id
        for publication_id, study_ids in studies_by_publication.items()
        if len(study_ids) > 1
    }
    return (
        {
            (study_id, publication_id)
            for study_id, publication_id in link_pairs
            if publication_id not in ambiguous_publication_ids
        },
        ambiguous_publication_ids,
    )


def _set_size_distribution(values_by_key: dict[str, set[str]]) -> dict[str, int]:
    return {
        str(size): count
        for size, count in sorted(
            Counter(len(values) for values in values_by_key.values()).items()
        )
    }


def normalized_stage(context: StageContext) -> StageResult:
    config = context.config
    input_dir = stage_dir(config, "02-included") / "reviews"
    output_dir = stage_dir(config, "03-normalize")
    publication_path = output_dir / "publications.jsonl"
    entity_path = output_dir / "study_entities.jsonl"
    entity_link_path = output_dir / "study_entity_publication_links.jsonl"
    cluster_path = output_dir / "study_clusters.jsonl"
    cluster_link_path = output_dir / "study_publication_links.jsonl"
    evidence_path = output_dir / "trial_registration_evidence.jsonl"
    hint_path = output_dir / "trial_registration_trace_hints.jsonl"
    accepted_edge_path = output_dir / "accepted_study_dedup_edges.jsonl"
    same_review_path = output_dir / "same_review_dedup_audit.jsonl"
    transitive_audit_path = output_dir / "blocked_transitive_dedup_audit.jsonl"
    summary_path = output_dir / "summary.json"

    publications: dict[str, dict[str, Any]] = {}
    publication_occurrences: Counter[str] = Counter()
    entities: dict[str, dict[str, Any]] = {}
    entity_publications: dict[str, set[str]] = defaultdict(set)
    registration_evidence: list[dict[str, Any]] = []
    trace_hints: list[dict[str, Any]] = []
    included_studies_seen = 0
    studies_without_pmids = 0
    source_publications_seen = 0
    valid_pmid_occurrences = 0

    for source_path in _review_json_files(input_dir):
        payload = read_json(source_path)
        review, studies = _validate_review(payload, source_path)
        review_doi = str(review.get("doi") or "")
        for filtered_study_index, study in enumerate(studies):
            included_studies_seen += 1
            study_index = int(study.get("source_study_index", filtered_study_index))
            source_section = study.get("source_section") or "included_studies"
            entity_id = study_entity_id(
                source_path.name,
                source_section,
                review_doi,
                study_index,
                study.get("canonical_key"),
            )
            accepted_ids, hints = scan_study(study)
            for entry in accepted_ids:
                registration_evidence.append({"study_entity_id": entity_id, **entry})
            for hint in hints:
                trace_hints.append({"study_entity_id": entity_id, **hint})

            for publication in study.get("publications") or []:
                source_publications_seen += 1
                pmid = normalize_pmid(publication.get("pmid"))
                if pmid is None:
                    continue
                valid_pmid_occurrences += 1
                publication_id = f"pmid:{pmid}"
                candidate = _publication_record(publication, pmid)
                existing = publications.get(publication_id)
                if existing is None or _publication_quality(candidate) > _publication_quality(existing):
                    publications[publication_id] = candidate
                publication_occurrences[publication_id] += 1
                entity_publications[entity_id].add(publication_id)

            if not entity_publications[entity_id]:
                studies_without_pmids += 1
                continue
            entities[entity_id] = {
                "study_entity_id": entity_id,
                "source_file": source_path.name,
                "source_section": source_section,
                "review_doi": review_doi or None,
                "review_title": review.get("title"),
                "study_index": study_index,
                "study_short_name": study.get("short_name"),
                "study_canonical_key": study.get("canonical_key"),
                "relationship_type": study.get("relationship_type"),
                "publication_ids": sorted(entity_publications[entity_id]),
                "trial_registration_ids": [
                    entry["trial_registration_id"] for entry in accepted_ids
                ],
            }

    for publication_id, row in publications.items():
        row["source_occurrence_count"] = publication_occurrences[publication_id]

    study_pmids = {
        entity_id: {publication_id.split(":", 1)[1] for publication_id in publication_ids}
        for entity_id, publication_ids in entity_publications.items()
        if entity_id in entities
    }
    study_names = {
        entity_id: {
            str(value)
            for value in (row.get("study_short_name"), row.get("study_canonical_key"))
            if value
        }
        for entity_id, row in entities.items()
    }
    study_reviews = {
        entity_id: str(row.get("review_doi") or row.get("source_file") or "")
        for entity_id, row in entities.items()
    }
    dedup = conservative_clusters(
        study_pmids,
        study_names,
        study_reviews,
        jaccard_threshold=config.jaccard_threshold,
    )

    cluster_rows: list[dict[str, Any]] = []
    cluster_links: set[tuple[str, str]] = set()
    for cluster_id, member_ids in dedup.clusters.items():
        publication_ids = sorted(
            {
                publication_id
                for member_id in member_ids
                for publication_id in entity_publications[member_id]
            }
        )
        trial_ids = sorted(
            {
                trial_id
                for member_id in member_ids
                for trial_id in entities[member_id].get("trial_registration_ids") or []
            }
        )
        cluster_rows.append(
            {
                "study_id": cluster_id,
                "study_entity_ids": member_ids,
                "study_entity_count": len(member_ids),
                "publication_ids": publication_ids,
                "publication_count": len(publication_ids),
                "trial_registration_ids": trial_ids,
                "review_dois": sorted(
                    {
                        str(entities[member_id]["review_doi"])
                        for member_id in member_ids
                        if entities[member_id].get("review_doi")
                    }
                ),
                "study_names": sorted(
                    {
                        str(value)
                        for member_id in member_ids
                        for value in (
                            entities[member_id].get("study_short_name"),
                            entities[member_id].get("study_canonical_key"),
                        )
                        if value
                    }
                ),
            }
        )
        cluster_links.update((cluster_id, publication_id) for publication_id in publication_ids)

    entity_link_rows = [
        {"study_entity_id": entity_id, "publication_id": publication_id}
        for entity_id in sorted(entities)
        for publication_id in sorted(entity_publications[entity_id])
    ]
    if config.require_one_to_one_publication_links:
        cluster_links, ambiguous_publication_ids = _one_to_one_publication_links(
            cluster_links
        )
    else:
        ambiguous_publication_ids = set()
    retained_publication_ids = {
        publication_id for _, publication_id in cluster_links
    }
    cluster_rows = [
        {
            **row,
            "publication_ids": sorted(
                publication_id
                for publication_id in row["publication_ids"]
                if publication_id in retained_publication_ids
            ),
            "publication_count": sum(
                publication_id in retained_publication_ids
                for publication_id in row["publication_ids"]
            ),
        }
        for row in cluster_rows
        if any(
            publication_id in retained_publication_ids
            for publication_id in row["publication_ids"]
        )
    ]
    cluster_link_rows = [
        {"study_id": study_id, "publication_id": publication_id}
        for study_id, publication_id in sorted(cluster_links)
    ]
    retained_study_ids = {str(row["study_id"]) for row in cluster_rows}
    link_summary = summarize_study_publications(
        cluster_links, study_ids=retained_study_ids
    )
    registration_ids_by_entry: dict[str, set[str]] = defaultdict(set)
    entries_by_registration_id: dict[str, set[str]] = defaultdict(set)
    for row in registration_evidence:
        entry_id = str(row["study_entity_id"])
        registration_id = str(row["trial_registration_id"])
        registration_ids_by_entry[entry_id].add(registration_id)
        entries_by_registration_id[registration_id].add(entry_id)

    registration_ids_by_study = {
        str(row["study_id"]): set(row.get("trial_registration_ids") or [])
        for row in cluster_rows
        if row.get("trial_registration_ids")
    }
    studies_by_registration_id: dict[str, set[str]] = defaultdict(set)
    for study_id, registration_ids in registration_ids_by_study.items():
        for registration_id in registration_ids:
            studies_by_registration_id[registration_id].add(study_id)

    registration_multiplicity = {
        "all_included_study_entries": {
            "association_count": sum(
                len(values) for values in registration_ids_by_entry.values()
            ),
            "study_entry_count": len(registration_ids_by_entry),
            "registration_id_count": len(entries_by_registration_id),
            "study_entries_with_one_registration_id": sum(
                len(values) == 1 for values in registration_ids_by_entry.values()
            ),
            "study_entries_with_multiple_registration_ids": sum(
                len(values) > 1 for values in registration_ids_by_entry.values()
            ),
            "registration_ids_in_one_study_entry": sum(
                len(values) == 1 for values in entries_by_registration_id.values()
            ),
            "registration_ids_in_multiple_study_entries": sum(
                len(values) > 1 for values in entries_by_registration_id.values()
            ),
            "registration_ids_per_study_entry_distribution": (
                _set_size_distribution(registration_ids_by_entry)
            ),
            "study_entries_per_registration_id_distribution": (
                _set_size_distribution(entries_by_registration_id)
            ),
        },
        "retained_pmid_studies": {
            "association_count": sum(
                len(values) for values in registration_ids_by_study.values()
            ),
            "study_count": len(registration_ids_by_study),
            "registration_id_count": len(studies_by_registration_id),
            "studies_with_one_registration_id": sum(
                len(values) == 1 for values in registration_ids_by_study.values()
            ),
            "studies_with_multiple_registration_ids": sum(
                len(values) > 1 for values in registration_ids_by_study.values()
            ),
            "registration_ids_linked_to_one_study": sum(
                len(values) == 1 for values in studies_by_registration_id.values()
            ),
            "registration_ids_linked_to_multiple_studies": sum(
                len(values) > 1 for values in studies_by_registration_id.values()
            ),
            "registration_ids_per_study_distribution": (
                _set_size_distribution(registration_ids_by_study)
            ),
            "studies_per_registration_id_distribution": (
                _set_size_distribution(studies_by_registration_id)
            ),
        },
    }
    summary = {
        "included_study_entities_seen": included_studies_seen,
        "source_publication_records_seen": source_publications_seen,
        "source_publication_records_with_valid_pmid": valid_pmid_occurrences,
        "study_entities_without_valid_pmid": studies_without_pmids,
        "study_entity_count": len(entities),
        "deduplicated_pmid_publication_count_before_one_to_one_filter": len(
            publications
        ),
        "unique_pmid_publication_count": len(retained_publication_ids),
        "publications_excluded_for_multiple_study_links": len(
            ambiguous_publication_ids
        ),
        "one_to_one_publication_link_filter_applied": (
            config.require_one_to_one_publication_links
        ),
        "duplicate_pmid_occurrence_count": valid_pmid_occurrences - len(publications),
        "duplicate_study_entity_publication_links_removed": (
            valid_pmid_occurrences - len(entity_link_rows)
        ),
        "study_entity_publication_link_count": len(entity_link_rows),
        "duplicate_cluster_publication_links_removed": (
            len(entity_link_rows) - len(cluster_link_rows)
        ),
        "trial_registration_id_evidence_count": len(registration_evidence),
        "trial_registration_trace_hint_count": len(trace_hints),
        "trial_registration_evidence_multiplicity": registration_multiplicity,
        **dedup.diagnostics,
        "study_cluster_count": len(cluster_rows),
        **link_summary,
    }
    write_jsonl(
        publication_path,
        (
            publications[key]
            for key in sorted(retained_publication_ids)
        ),
    )
    write_jsonl(entity_path, (entities[key] for key in sorted(entities)))
    write_jsonl(entity_link_path, entity_link_rows)
    write_jsonl(cluster_path, sorted(cluster_rows, key=lambda row: row["study_id"]))
    write_jsonl(cluster_link_path, cluster_link_rows)
    write_jsonl(
        evidence_path,
        sorted(registration_evidence, key=lambda row: (row["study_entity_id"], row["trial_registration_id"])),
    )
    write_jsonl(
        hint_path,
        sorted(trace_hints, key=lambda row: (row["study_entity_id"], row["source_field"], row["context"])),
    )
    write_jsonl(accepted_edge_path, dedup.accepted_edges)
    write_jsonl(same_review_path, dedup.skipped_same_review)
    write_jsonl(transitive_audit_path, dedup.blocked_transitive)
    write_json(summary_path, summary)
    return StageResult(
        outputs=[
            publication_path,
            entity_path,
            entity_link_path,
            cluster_path,
            cluster_link_path,
            evidence_path,
            hint_path,
            accepted_edge_path,
            same_review_path,
            transitive_audit_path,
            summary_path,
        ],
        inputs=[input_dir],
        statistics=summary,
    )


def _legacy_environment() -> dict[str, str]:
    environment = dict(os.environ)
    if not environment.get("NCBI_EMAIL") and environment.get("EMAIL"):
        environment["NCBI_EMAIL"] = environment["EMAIL"]
    return environment


def _run_legacy(config: PipelineConfig, script_name: str, arguments: list[str]) -> None:
    script = config.paths.legacy_dir / script_name
    if not script.exists():
        raise FileNotFoundError(f"Required legacy collector not found: {script}")
    command = [sys.executable, str(script), *arguments]
    completed = subprocess.run(
        command,
        cwd=config.config_path.parent,
        env=_legacy_environment(),
        check=False,
        text=True,
    )
    if completed.returncode:
        raise RuntimeError(
            f"Live collector failed ({script_name}, exit {completed.returncode})"
        )


def _live_enrichment_paths(context: StageContext) -> dict[str, Path]:
    config = context.config
    external = stage_dir(config, "04-pdf-verify") / "external"
    mesh_dir = external / "pubmed_mesh"
    abstract_dir = external / "pubmed_abstracts"
    openalex_dir = external / "openalex"
    direct_dir = external / "verified_pdf_direct"
    extraction_dir = external / "pdf_html_recovery"
    high_dir = external / "verified_pdf_high"
    publications = stage_dir(config, "03-normalize") / "publications.jsonl"
    included_reviews = stage_dir(config, "02-included") / "reviews"

    _run_legacy(
        config,
        "fetch_all_pubmed_mesh_terms.py",
        ["--input-dir", str(included_reviews), "--output-dir", str(mesh_dir)],
    )
    _run_legacy(
        config,
        "fetch_pubmed_abstracts.py",
        ["--input", str(publications), "--output-dir", str(abstract_dir)],
    )
    _run_legacy(
        config,
        "fetch_openalex_oa_status.py",
        [
            "--input-index",
            str(mesh_dir / "pmid_publication_index.jsonl"),
            "--output-dir",
            str(openalex_dir),
            "--requests-per-second",
            str(config.network.requests_per_second),
            "--retries",
            str(config.network.retries),
        ],
    )
    _run_legacy(
        config,
        "download_openalex_pdfs.py",
        [
            "--input",
            str(openalex_dir / "openalex_works_by_pmid.jsonl"),
            "--output-dir",
            str(direct_dir),
            "--probe-only",
            "--public-urls-only",
            "--browser-like-headers",
            "--follow-html-redirects",
            "--workers",
            str(config.network.workers),
            "--requests-per-second",
            str(config.network.requests_per_second),
            "--per-host-requests-per-second",
            str(config.network.per_host_requests_per_second),
            "--timeout-seconds",
            str(int(config.network.timeout_seconds)),
            "--retries",
            str(config.network.retries),
        ],
    )
    if config.include_high_confidence_pdf_recovery:
        _run_legacy(
            config,
            "extract_pdf_links_from_html_failures.py",
            [
                "--attempts",
                str(direct_dir / "download_attempts_by_pmid.jsonl"),
                "--output-dir",
                str(extraction_dir),
                "--workers",
                str(config.network.workers),
                "--requests-per-second",
                str(config.network.requests_per_second),
                "--per-host-requests-per-second",
                str(config.network.per_host_requests_per_second),
                "--timeout-seconds",
                str(int(config.network.timeout_seconds)),
            ],
        )
        _run_legacy(
            config,
            "probe_extracted_pdf_link_candidates.py",
            [
                "--input",
                str(extraction_dir / "pdf_link_candidates_by_pmid.jsonl"),
                "--existing-mapping",
                str(direct_dir / "pdf_file_mapping.jsonl"),
                "--output-dir",
                str(high_dir),
                "--confidence",
                "high",
                "--workers",
                str(config.network.workers),
                "--requests-per-second",
                str(config.network.requests_per_second),
                "--per-host-requests-per-second",
                str(config.network.per_host_requests_per_second),
                "--timeout-seconds",
                str(int(config.network.timeout_seconds)),
            ],
        )
    return {
        "abstracts": abstract_dir / "abstracts_by_pmid.jsonl",
        "mesh_terms": mesh_dir / "mesh_terms_by_pmid.jsonl",
        "mesh_descriptors": mesh_dir / "mesh_descriptors.jsonl",
        "openalex": openalex_dir / "openalex_works_by_pmid.jsonl",
        "direct": direct_dir / "pdf_file_mapping.jsonl",
        "high": high_dir / "pdf_file_mapping.jsonl",
    }


def _snapshot_enrichment_paths(config: PipelineConfig) -> dict[str, Path]:
    paths = {
        "abstracts": config.paths.pubmed_abstracts,
        "mesh_terms": config.paths.pubmed_mesh_terms,
        "mesh_descriptors": config.paths.mesh_descriptors,
        "openalex": config.paths.openalex_works,
        "direct": config.paths.verified_pdf_direct,
        "high": config.paths.verified_pdf_high,
    }
    if config.paths.verified_pdf_medium is not None:
        paths["medium"] = config.paths.verified_pdf_medium
    return paths


def _rows_by_key(path: Path, key: str) -> dict[str, dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    result: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        value = row.get(key)
        if value is not None and str(value).strip():
            result[str(value).strip()] = row
    return result


def _valid_pdf_mapping(row: dict[str, Any], *, require_high: bool = False) -> bool:
    if row.get("verified_by") != "pdf_signature":
        return False
    if not row.get("successful_url") or not row.get("probe_sha256"):
        return False
    if require_high and not is_high_confidence_pdf_candidate(row):
        return False
    return bool(re.fullmatch(r"[0-9a-f]{64}", str(row["probe_sha256"]), re.I))


def is_no_key_pdf_url(value: Any) -> bool:
    url = str(value or "").strip()
    return bool(url) and urlparse(url).hostname != "content.openalex.org"


def _valid_no_key_pdf_mapping(
    row: dict[str, Any], *, require_high: bool = False
) -> bool:
    return _valid_pdf_mapping(row, require_high=require_high) and is_no_key_pdf_url(
        row.get("successful_url")
    )


def has_pdf_signature(prefix: bytes) -> bool:
    return prefix.lstrip(b"\xef\xbb\xbf\x00\t\r\n ").startswith(b"%PDF-")


def is_high_confidence_pdf_candidate(row: dict[str, Any]) -> bool:
    if row.get("successful_confidence") != "high":
        return False
    source = str(row.get("successful_source") or "").casefold()
    candidate_url = str(row.get("successful_url") or "")
    return source.startswith("meta.citation_pdf_url") or urlparse(
        candidate_url
    ).path.casefold().endswith(".pdf")


OPENALEX_PDF_AVAILABILITY_VERSION = "openalex_components_v1"


def _has_nonempty_values(value: Any) -> bool:
    if isinstance(value, dict):
        return any(bool(item) for item in value.values())
    if isinstance(value, (list, tuple, set)):
        return any(bool(item) for item in value)
    return bool(value)


def compute_openalex_pdf_availability(row: dict[str, Any]) -> dict[str, Any]:
    """Recompute the legacy OpenAlex PDF signal without trusting its aggregate."""
    evidence: set[str] = set()
    boolean_components = {
        "has_any_pdf_url": "openalex_has_any_pdf_url",
        "has_pdf_url_filter_match": "openalex_has_pdf_url_filter_match",
        "matches_oa_pdf_url_filter": "openalex_oa_pdf_url_filter_match",
        "has_openalex_content_pdf": "openalex_has_content_pdf",
        "matches_oa_content_pdf_filter": "openalex_oa_content_pdf_filter_match",
    }
    for field, label in boolean_components.items():
        if row.get(field) is True:
            evidence.add(label)

    value_components = {
        "best_oa_pdf_url": "best_oa_pdf_url",
        "primary_pdf_url": "primary_pdf_url",
        "location_pdf_urls": "location_pdf_urls",
        "pdf_urls": "pdf_urls",
        "content_pdf_url": "openalex_content_pdf_url",
    }
    for field, label in value_components.items():
        if _has_nonempty_values(row.get(field)):
            evidence.add(label)
    content_urls = row.get("content_urls")
    if isinstance(content_urls, dict) and content_urls.get("pdf"):
        evidence.add("openalex_content_urls_pdf")

    computed = bool(evidence)
    stored_value = row.get("has_pdf_available")
    stored = stored_value if isinstance(stored_value, bool) else None
    return {
        "definition_version": OPENALEX_PDF_AVAILABILITY_VERSION,
        "has_pdf_available": computed,
        "evidence": sorted(evidence),
        "stored_has_pdf_available": stored,
        "stored_signal_matches_computed": stored is None or stored == computed,
    }


def _preferred_openalex_pdf_url(row: dict[str, Any]) -> str | None:
    candidates: list[Any] = [
        row.get("best_oa_pdf_url"),
        row.get("primary_pdf_url"),
        row.get("content_pdf_url"),
    ]
    content_urls = row.get("content_urls")
    if isinstance(content_urls, dict):
        candidates.append(content_urls.get("pdf"))
    for field in ("pdf_urls", "location_pdf_urls"):
        value = row.get(field)
        if isinstance(value, (list, tuple)):
            candidates.extend(value)
    return next((str(value) for value in candidates if value), None)


def _descriptor_tree_numbers(path: Path) -> dict[str, tuple[str, ...]]:
    result: dict[str, tuple[str, ...]] = {}
    for row in read_jsonl(path):
        descriptor_ui = row.get("descriptor_ui")
        if descriptor_ui and not row.get("fetch_error"):
            result[str(descriptor_ui)] = tuple(
                str(value) for value in row.get("tree_numbers") or [] if value
            )
    return result


def _publication_categories(
    mesh_terms: list[dict[str, Any]],
    descriptor_trees: dict[str, tuple[str, ...]],
    config: PipelineConfig,
) -> list[str]:
    tree_numbers = {
        tree
        for term in mesh_terms
        for tree in descriptor_trees.get(str(term.get("descriptor_ui") or ""), ())
    }
    matched = []
    for category in config.categories:
        if any(
            tree == prefix or tree.startswith(f"{prefix}.")
            for tree in tree_numbers
            for prefix in category.tree_prefixes
        ):
            matched.append(category.category_id)
    return sorted(matched)


def pdf_verify_stage(context: StageContext) -> StageResult:
    config = context.config
    output_dir = stage_dir(config, "04-pdf-verify")
    publication_path = output_dir / "publications.jsonl"
    cluster_path = output_dir / "study_clusters.jsonl"
    link_path = output_dir / "study_publication_links.jsonl"
    strict_publication_path = output_dir / "strict_verified_publications.jsonl"
    strict_cluster_path = output_dir / "strict_verified_study_clusters.jsonl"
    strict_link_path = output_dir / "strict_verified_study_publication_links.jsonl"
    audit_path = output_dir / "pdf_verification_audit.jsonl"
    summary_path = output_dir / "summary.json"
    source_publications = stage_dir(config, "03-normalize") / "publications.jsonl"
    source_clusters = stage_dir(config, "03-normalize") / "study_clusters.jsonl"
    source_links = stage_dir(config, "03-normalize") / "study_publication_links.jsonl"

    paths = (
        _live_enrichment_paths(context)
        if context.mode == "live"
        else _snapshot_enrichment_paths(config)
    )
    for name, path in paths.items():
        if name == "high" and not config.include_high_confidence_pdf_recovery:
            continue
        if name == "medium" and not path.exists():
            continue
        if not path.exists():
            raise FileNotFoundError(f"Missing {name} enrichment snapshot: {path}")

    abstracts = _rows_by_key(paths["abstracts"], "pmid")
    mesh_by_pmid = _rows_by_key(paths["mesh_terms"], "pmid")
    openalex_by_pmid = _rows_by_key(paths["openalex"], "pmid")
    descriptor_trees = _descriptor_tree_numbers(paths["mesh_descriptors"])

    source_publication_rows = list(read_jsonl(source_publications))
    source_pmids = {
        str(row["pmid"]) for row in source_publication_rows if row.get("pmid")
    }
    availability_by_pmid = {
        pmid: compute_openalex_pdf_availability(openalex_by_pmid.get(pmid, {}))
        for pmid in sorted(source_pmids, key=int)
    }
    verified: dict[str, tuple[str, dict[str, Any]]] = {}
    audit_rows: list[dict[str, Any]] = []
    for row in read_jsonl(paths["direct"]):
        pmid = str(row.get("pmid") or "")
        if pmid not in source_pmids:
            continue
        if _valid_no_key_pdf_mapping(row):
            verified[pmid] = ("direct_openalex", row)
        elif pmid:
            audit_rows.append(
                {
                    "pmid": pmid,
                    "source": "direct_openalex",
                    "reason": (
                        "requires_openalex_api_key"
                        if _valid_pdf_mapping(row)
                        else "invalid_mapping_evidence"
                    ),
                }
            )
    if config.include_high_confidence_pdf_recovery:
        for row in read_jsonl(paths["high"]):
            pmid = str(row.get("pmid") or "")
            if pmid not in source_pmids:
                continue
            if pmid in verified:
                continue
            if _valid_no_key_pdf_mapping(row, require_high=True):
                verified[pmid] = ("html_recovered_high", row)
            elif pmid:
                audit_rows.append(
                    {
                        "pmid": pmid,
                        "source": "html_recovered",
                        "reason": "not_verified_high_confidence",
                    }
                )
    if "medium" in paths and paths["medium"].exists():
        for row in read_jsonl(paths["medium"]):
            pmid = str(row.get("pmid") or "")
            if pmid in source_pmids and pmid not in verified:
                audit_rows.append(
                    {
                        "pmid": pmid,
                        "source": "html_recovered_medium",
                        "reason": "audit_only_medium_confidence",
                        "successful_url": row.get("successful_url"),
                        "probe_sha256": row.get("probe_sha256"),
                    }
                )

    for pmid, availability in availability_by_pmid.items():
        if not availability["stored_signal_matches_computed"]:
            audit_rows.append(
                {
                    "pmid": pmid,
                    "source": "openalex_availability",
                    "reason": "stored_has_pdf_available_mismatch",
                    "computed_has_pdf_available": availability["has_pdf_available"],
                    "stored_has_pdf_available": availability[
                        "stored_has_pdf_available"
                    ],
                    "availability_evidence": availability["evidence"],
                }
            )

    publication_rows: list[dict[str, Any]] = []
    kept_publication_ids: set[str] = set()
    provenance_counts: Counter[str] = Counter()
    availability_evidence_counts: Counter[str] = Counter()
    for publication in source_publication_rows:
        pmid = str(publication.get("pmid") or "")
        availability = availability_by_pmid[pmid]
        mapping = verified.get(pmid)
        provenance, verified_pdf = mapping if mapping is not None else (None, {})
        publication_id = str(publication["publication_id"])
        kept_publication_ids.add(publication_id)
        if provenance is not None:
            provenance_counts[provenance] += 1
        if availability["has_pdf_available"]:
            availability_evidence_counts.update(availability["evidence"])
        abstract_row = abstracts.get(pmid, {})
        mesh_row = mesh_by_pmid.get(pmid, {})
        openalex = openalex_by_pmid.get(pmid, {})
        mesh_terms = mesh_row.get("mesh_terms") or []
        verified_url = verified_pdf.get("successful_final_url") or verified_pdf.get(
            "successful_url"
        )
        publication_rows.append(
            {
                **publication,
                "year": (
                    publication.get("year")
                    or abstract_row.get("publication_year")
                    or openalex.get("publication_year")
                ),
                "abstract": abstract_row.get("abstract_text") or publication.get("abstract"),
                "mesh_terms": mesh_terms,
                "category_ids": _publication_categories(mesh_terms, descriptor_trees, config),
                "pdf": {
                    "has_pdf_available": availability["has_pdf_available"],
                    "availability_definition_version": availability[
                        "definition_version"
                    ],
                    "availability_evidence": availability["evidence"],
                    "inclusion_basis": "computed_openalex_pdf_availability_annotation",
                    "stored_has_pdf_available": availability[
                        "stored_has_pdf_available"
                    ],
                    "stored_signal_matches_computed": availability[
                        "stored_signal_matches_computed"
                    ],
                    "verified": mapping is not None,
                    "verification_provenance": provenance,
                    "url": verified_url or _preferred_openalex_pdf_url(openalex),
                    "requested_url": verified_pdf.get("successful_url"),
                    "final_url": verified_url,
                    "probe_sha256": verified_pdf.get("probe_sha256"),
                    "response_prefix_sha256": verified_pdf.get("probe_sha256"),
                    "bytes_read": verified_pdf.get("bytes_read"),
                    "verified_by": verified_pdf.get("verified_by"),
                    "http_status": verified_pdf.get("http_status"),
                    "redirect_chain": verified_pdf.get("redirect_chain") or [],
                    "candidate_source": verified_pdf.get("successful_source"),
                    "candidate_confidence": verified_pdf.get(
                        "successful_confidence"
                    ),
                },
                "openalex": {
                    "openalex_id": openalex.get("openalex_id"),
                    "is_open_access": bool(openalex.get("is_oa")),
                    "oa_status": openalex.get("oa_status"),
                    "has_pdf_available": availability["has_pdf_available"],
                    "has_any_pdf_url": bool(openalex.get("has_any_pdf_url")),
                    "has_openalex_content_pdf": bool(
                        openalex.get("has_openalex_content_pdf")
                    ),
                    "has_pdf_url_filter_match": bool(
                        openalex.get("has_pdf_url_filter_match")
                    ),
                    "matches_oa_content_pdf_filter": bool(
                        openalex.get("matches_oa_content_pdf_filter")
                    ),
                },
            }
        )

    links = [
        row
        for row in read_jsonl(source_links)
        if str(row["publication_id"]) in kept_publication_ids
    ]
    links_by_study: dict[str, set[str]] = defaultdict(set)
    for row in links:
        links_by_study[str(row["study_id"])].add(str(row["publication_id"]))
    clusters = []
    for cluster in read_jsonl(source_clusters):
        study_id = str(cluster["study_id"])
        publication_ids = sorted(links_by_study.get(study_id, set()))
        if not publication_ids:
            continue
        clusters.append(
            {
                **cluster,
                "publication_ids": publication_ids,
                "publication_count": len(publication_ids),
            }
        )
    link_pairs = {(str(row["study_id"]), str(row["publication_id"])) for row in links}
    strict_publication_ids = {
        str(row["publication_id"])
        for row in publication_rows
        if row["pdf"]["has_pdf_available"] and row["pdf"]["verified"]
    }
    strict_publications = [
        row
        for row in publication_rows
        if str(row["publication_id"]) in strict_publication_ids
    ]
    strict_links = [
        row
        for row in links
        if str(row["publication_id"]) in strict_publication_ids
    ]
    strict_links_by_study: dict[str, set[str]] = defaultdict(set)
    for row in strict_links:
        strict_links_by_study[str(row["study_id"])].add(str(row["publication_id"]))
    strict_clusters = []
    for cluster in clusters:
        study_id = str(cluster["study_id"])
        publication_ids = sorted(strict_links_by_study.get(study_id, set()))
        if publication_ids:
            strict_clusters.append(
                {
                    **cluster,
                    "publication_ids": publication_ids,
                    "publication_count": len(publication_ids),
                }
            )
    strict_summary = summarize_study_publications(
        (
            (str(row["study_id"]), str(row["publication_id"]))
            for row in strict_links
        ),
        study_ids=strict_links_by_study,
    )
    strict_summary["study_entity_count"] = len(
        {
            str(entity_id)
            for row in strict_clusters
            for entity_id in row.get("study_entity_ids") or []
        }
    )
    computed_signal_count = sum(
        availability["has_pdf_available"]
        for availability in availability_by_pmid.values()
    )
    stored_signal_count = sum(
        availability["stored_has_pdf_available"] is True
        for availability in availability_by_pmid.values()
    )
    candidate_publication_ids = {
        str(row["publication_id"])
        for row in publication_rows
        if row["pdf"]["has_pdf_available"]
    }
    (
        candidate_publications,
        candidate_clusters,
        candidate_links,
    ) = _scope_rows(
        publication_rows,
        clusters,
        links,
        candidate_publication_ids,
    )
    candidate_links_by_study: dict[str, set[str]] = defaultdict(set)
    for row in candidate_links:
        candidate_links_by_study[str(row["study_id"])].add(
            str(row["publication_id"])
        )
    candidate_summary = summarize_study_publications(
        (
            (str(row["study_id"]), str(row["publication_id"]))
            for row in candidate_links
        ),
        study_ids=candidate_links_by_study,
    )
    candidate_summary["study_entity_count"] = len(
        {
            str(entity_id)
            for row in candidate_clusters
            for entity_id in row.get("study_entity_ids") or []
        }
    )
    enriched_summary = summarize_study_publications(
        link_pairs, study_ids=links_by_study
    )
    enriched_summary["study_entity_count"] = len(
        {
            str(entity_id)
            for row in clusters
            for entity_id in row.get("study_entity_ids") or []
        }
    )
    abstract_nonempty_count = sum(
        bool(" ".join(str(row.get("abstract") or "").split()))
        for row in publication_rows
    )
    title_nonempty_count = sum(
        bool(" ".join(str(row.get("title") or "").split()))
        for row in publication_rows
    )
    embeddable_count = sum(
        is_embeddable_publication(row) for row in publication_rows
    )
    summary = {
        "source_normalized_publication_count": len(source_publication_rows),
        "stage_boundary": "pre_who_and_pre_final_trial_id_deduplication",
        "canonical_output_policy": (
            "all normalized PubMed publications enriched independently of PDF availability"
        ),
        "candidate_pool_policy": "computed_openalex_has_pdf_available",
        "confirmed_no_key_pdf_policy": (
            "high-confidence public URL verified by PDF signature; "
            "content.openalex.org excluded"
        ),
        # Compatibility key retained for existing consumers; this is the candidate policy.
        "pdf_inclusion_policy": "computed_openalex_has_pdf_available",
        "pdf_availability_definition_version": OPENALEX_PDF_AVAILABILITY_VERSION,
        "computed_openalex_pdf_available_publication_count": computed_signal_count,
        "stored_openalex_pdf_available_publication_count": stored_signal_count,
        "stored_signal_mismatch_count": sum(
            not availability["stored_signal_matches_computed"]
            for availability in availability_by_pmid.values()
        ),
        "availability_evidence_counts": dict(
            sorted(availability_evidence_counts.items())
        ),
        "signature_verified_publication_count": len(strict_publications),
        "signature_unverified_publication_count": (
            len(publication_rows) - len(strict_publications)
        ),
        "verification_provenance_counts": dict(sorted(provenance_counts.items())),
        "verified_mapping_outside_availability_signal_count": len(
            set(verified) - {
                pmid
                for pmid, availability in availability_by_pmid.items()
                if availability["has_pdf_available"]
            }
        ),
        "pdf_verification_audit_row_count": len(audit_rows),
        "abstract_nonempty_publication_count": abstract_nonempty_count,
        "title_nonempty_publication_count": title_nonempty_count,
        "embeddable_publication_count": embeddable_count,
        "textless_publication_count": len(publication_rows) - embeddable_count,
        "publication_retention_from_normalized": round(
            len(publication_rows) / len(source_publication_rows), 6
        )
        if source_publication_rows
        else 0.0,
        **enriched_summary,
        "enriched_publication_scope": enriched_summary,
        "candidate_pool": candidate_summary,
        "confirmed_no_key_pdf_subset": strict_summary,
        # Compatibility alias retained for existing consumers.
        "strict_verified_subset": strict_summary,
    }
    write_jsonl(publication_path, sorted(publication_rows, key=lambda row: row["publication_id"]))
    write_jsonl(cluster_path, sorted(clusters, key=lambda row: row["study_id"]))
    write_jsonl(link_path, sorted(links, key=lambda row: (row["study_id"], row["publication_id"])))
    write_jsonl(
        strict_publication_path,
        sorted(strict_publications, key=lambda row: row["publication_id"]),
    )
    write_jsonl(
        strict_cluster_path,
        sorted(strict_clusters, key=lambda row: row["study_id"]),
    )
    write_jsonl(
        strict_link_path,
        sorted(strict_links, key=lambda row: (row["study_id"], row["publication_id"])),
    )
    write_jsonl(
        audit_path,
        sorted(audit_rows, key=lambda row: (row["pmid"], row["source"], row["reason"])),
    )
    write_json(summary_path, summary)
    return StageResult(
        outputs=[
            publication_path,
            cluster_path,
            link_path,
            strict_publication_path,
            strict_cluster_path,
            strict_link_path,
            audit_path,
            summary_path,
        ],
        inputs=[source_publications, source_clusters, source_links, *paths.values()],
        statistics=summary,
        external_requests={
            "mode": context.mode,
            "collectors": [
                "PubMed",
                "OpenAlex PDF availability",
                "PDF-signature verification audit",
            ],
        },
    )


def pdf_download_stage(context: StageContext) -> StageResult:
    """Attach fully downloaded, verified public PDFs without making network calls."""
    config = context.config
    source_dir = stage_dir(config, "04-pdf-verify")
    output_dir = stage_dir(config, "04b-pdf-download")
    pdf_store_error: str | None = None
    try:
        validate_pdf_store(config)
        file_rows = load_all_publication_file_manifests(config, verify_files=True)
    except (OSError, ValueError, RuntimeError) as exc:
        # PDF materialization is optional for canonical dataset membership.
        pdf_store_error = str(exc)
        file_rows = []
    files_by_publication = {
        str(row["publication_id"]): row for row in file_rows
    }

    source_publication_path = source_dir / "publications.jsonl"
    source_cluster_path = source_dir / "study_clusters.jsonl"
    source_link_path = source_dir / "study_publication_links.jsonl"
    strict_publication_path = source_dir / "strict_verified_publications.jsonl"
    publications = list(read_jsonl(source_publication_path))
    clusters = list(read_jsonl(source_cluster_path))
    links = list(read_jsonl(source_link_path))
    endpoint_ids = {
        str(row["publication_id"]) for row in read_jsonl(strict_publication_path)
    }
    publication_ids = {str(row["publication_id"]) for row in publications}
    orphan_file_ids = sorted(set(files_by_publication) - endpoint_ids)

    enriched_publications = []
    attached_ids: set[str] = set()
    attached_file_rows = []
    for publication in publications:
        publication_id = str(publication["publication_id"])
        file_row = (
            files_by_publication.get(publication_id)
            if publication_id in endpoint_ids
            else None
        )
        pdf = dict(publication.get("pdf") or {})
        if file_row is not None:
            attached_ids.add(publication_id)
            attached_file_rows.append(file_row)
            pdf["local_file"] = {
                key: file_row.get(key)
                for key in (
                    "store_id",
                    "relative_path",
                    "sha256",
                    "size_bytes",
                    "page_count",
                    "media_type",
                    "source_type",
                    "source_host",
                    "transport_type",
                    "verification_status",
                )
            }
        else:
            pdf.pop("local_file", None)
        enriched_publications.append({**publication, "pdf": pdf})

    downloaded_publications, downloaded_clusters, downloaded_links = _scope_rows(
        enriched_publications,
        clusters,
        links,
        attached_ids,
    )
    downloaded_summary = summarize_study_publications(
        (
            (str(row["study_id"]), str(row["publication_id"]))
            for row in downloaded_links
        ),
        study_ids=(str(row["study_id"]) for row in downloaded_clusters),
    )
    downloaded_summary["study_entity_count"] = len(
        {
            str(entity_id)
            for row in downloaded_clusters
            for entity_id in row.get("study_entity_ids") or []
        }
    )
    store_state = summarize_pdf_store_state(
        config,
        target_publication_ids=endpoint_ids,
        file_rows=attached_file_rows,
    )
    summary = {
        "policy": "fully downloaded and structurally verified public PDF",
        "affects_dataset_membership": False,
        "pdf_store_available": pdf_store_error is None,
        "pdf_store_error": pdf_store_error,
        "store_id": config.pdf_download.store_id,
        "endpoint_verified_target_publication_count": len(endpoint_ids),
        **store_state,
        "missing_downloaded_publication_count": len(endpoint_ids - attached_ids),
        "unexpected_downloaded_publication_count": len(orphan_file_ids),
        "unexpected_downloaded_publication_ids": orphan_file_ids[:100],
        "downloaded_verified_subset": downloaded_summary,
    }

    publication_path = output_dir / "publications.jsonl"
    cluster_path = output_dir / "study_clusters.jsonl"
    link_path = output_dir / "study_publication_links.jsonl"
    file_manifest_path = output_dir / "publication_files.jsonl"
    downloaded_publication_path = output_dir / "downloaded_verified_publications.jsonl"
    downloaded_cluster_path = output_dir / "downloaded_verified_study_clusters.jsonl"
    downloaded_link_path = output_dir / "downloaded_verified_study_publication_links.jsonl"
    summary_path = output_dir / "summary.json"
    write_jsonl(
        publication_path,
        sorted(enriched_publications, key=lambda row: row["publication_id"]),
    )
    write_jsonl(cluster_path, sorted(clusters, key=lambda row: row["study_id"]))
    write_jsonl(
        link_path,
        sorted(links, key=lambda row: (row["study_id"], row["publication_id"])),
    )
    write_jsonl(
        file_manifest_path,
        sorted(attached_file_rows, key=lambda row: row["publication_id"]),
    )
    write_jsonl(
        downloaded_publication_path,
        sorted(downloaded_publications, key=lambda row: row["publication_id"]),
    )
    write_jsonl(
        downloaded_cluster_path,
        sorted(downloaded_clusters, key=lambda row: row["study_id"]),
    )
    write_jsonl(
        downloaded_link_path,
        sorted(
            downloaded_links,
            key=lambda row: (row["study_id"], row["publication_id"]),
        ),
    )
    write_json(summary_path, summary)
    external_inputs = [
        publication_file_manifest_path(config),
        config.paths.pdf_store_dir / ".cochrane-pdf-store.json",
    ]
    if download_status_path(config).exists():
        external_inputs.append(download_status_path(config))
    return StageResult(
        outputs=[
            publication_path,
            cluster_path,
            link_path,
            file_manifest_path,
            downloaded_publication_path,
            downloaded_cluster_path,
            downloaded_link_path,
            summary_path,
        ],
        inputs=[
            source_publication_path,
            source_cluster_path,
            source_link_path,
            strict_publication_path,
            *external_inputs,
        ],
        statistics=summary,
        external_requests={"mode": context.mode, "network_requests": 0},
        warnings=(
            [f"PDF store unavailable; continuing without local-file annotations: {pdf_store_error}"]
            if pdf_store_error
            else []
        ),
    )


def _valid_year(value: Any, maximum: int) -> bool:
    try:
        year = int(value)
    except (TypeError, ValueError):
        return False
    return 1800 <= year <= maximum


def _scope_rows(
    publications: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
    links: list[dict[str, Any]],
    publication_ids: set[str],
    *,
    study_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    selected_publications = [
        row for row in publications if str(row["publication_id"]) in publication_ids
    ]
    selected_links = [
        row
        for row in links
        if str(row["publication_id"]) in publication_ids
        and (
            study_ids is None
            or str(row["study_id"]) in study_ids
        )
    ]
    publication_by_id = {
        str(row["publication_id"]): row for row in selected_publications
    }
    links_by_study: dict[str, set[str]] = defaultdict(set)
    for row in selected_links:
        links_by_study[str(row["study_id"])].add(str(row["publication_id"]))
    selected_clusters = []
    for cluster in clusters:
        study_id = str(cluster["study_id"])
        cluster_publications = sorted(links_by_study.get(study_id, set()))
        if not cluster_publications:
            continue
        category_ids = sorted(
            {
                category_id
                for publication_id in cluster_publications
                for category_id in publication_by_id[publication_id].get("category_ids") or []
            }
        )
        selected_clusters.append(
            {
                **cluster,
                "publication_ids": cluster_publications,
                "publication_count": len(cluster_publications),
                "category_ids": category_ids,
            }
        )
    return selected_publications, selected_clusters, selected_links


def select_stage(context: StageContext) -> StageResult:
    config = context.config
    input_dir = stage_dir(config, "05-who")
    output_dir = stage_dir(config, "06-select")
    publications = list(read_jsonl(input_dir / "publications.jsonl"))
    clusters = list(read_jsonl(input_dir / "study_clusters.jsonl"))
    links = list(read_jsonl(input_dir / "study_publication_links.jsonl"))
    publication_by_id = {
        str(row["publication_id"]): row for row in publications
    }
    vector_ids = set(publication_by_id)
    studies_by_publication: dict[str, set[str]] = defaultdict(set)
    for row in links:
        studies_by_publication[str(row["publication_id"])].add(str(row["study_id"]))
    multi_study_publication_ids = {
        publication_id
        for publication_id, study_ids in studies_by_publication.items()
        if len(study_ids) > 1
    }
    if (
        config.require_one_to_one_publication_links
        and multi_study_publication_ids
    ):
        raise ValueError(
            "Stage 06 received publications linked to multiple studies; "
            "the Stage 03/05 one-to-one invariant was not enforced"
        )
    evaluation_publication_ids = vector_ids
    selected_trigger_ids = {
        str(row["publication_id"])
        for row in publications
        if str(row["publication_id"]) in evaluation_publication_ids
        and row.get("publication_type") == "pubmed_article"
        and row.get("category_ids")
        and _valid_year(row.get("year"), config.max_publication_year)
    }
    selected_trigger_study_ids = {
        str(row["study_id"])
        for row in links
        if str(row["publication_id"]) in selected_trigger_ids
    }
    selected_ids = {
        str(row["publication_id"])
        for row in links
        if str(row["study_id"]) in selected_trigger_study_ids
        and str(row["publication_id"]) in evaluation_publication_ids
    }
    trigger_categories_by_study: dict[str, set[str]] = defaultdict(set)
    for row in links:
        study_id = str(row["study_id"])
        publication_id = str(row["publication_id"])
        if publication_id not in selected_trigger_ids:
            continue
        trigger_categories_by_study[study_id].update(
            publication_by_id[publication_id].get("category_ids") or []
        )

    scopes: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]] = {
        "vector": _scope_rows(publications, clusters, links, vector_ids),
        "selected": _scope_rows(
            publications,
            clusters,
            links,
            selected_ids,
            study_ids=selected_trigger_study_ids,
        ),
    }
    selected_publications, selected_clusters, selected_links = scopes["selected"]
    selected_clusters = [
        {
            **row,
            "category_ids": sorted(
                trigger_categories_by_study.get(str(row["study_id"]), set())
            ),
        }
        for row in selected_clusters
    ]
    scopes["selected"] = (
        selected_publications,
        selected_clusters,
        selected_links,
    )
    outputs: list[Path] = []
    statistics: dict[str, Any] = {
        "selection_method": {
            "source": "PubMed MeSH descriptor assignments",
            "tree_resolution": (
                "descriptor UI resolved through MeSH descriptor tree metadata"
            ),
            "matching_rule": (
                "descriptor tree number equals a configured prefix or is its descendant"
            ),
            "major_topic_required": False,
            "study_assignment": (
                "a matching PubMed publication selects its study; all linked "
                "full-corpus publications, including WHO publications, are retained"
            ),
            "embedding_eligibility": (
                "non-empty normalized publication title or abstract; PDF availability "
                "is not an eligibility criterion"
            ),
            "categories_are_multi_label": True,
            "require_one_to_one_publication_links": (
                config.require_one_to_one_publication_links
            ),
            "publications_excluded_for_multiple_study_links": (
                0
            ),
            "maximum_publication_year": config.max_publication_year,
            "categories": [
                {
                    "category_id": category.category_id,
                    "name": category.name,
                    "tree_prefixes": list(category.tree_prefixes),
                }
                for category in config.categories
            ],
        },
        "scopes": {},
    }
    for scope, (scope_publications, scope_clusters, scope_links) in scopes.items():
        publication_path = output_dir / f"{scope}_publications.jsonl"
        cluster_path = output_dir / f"{scope}_studies.jsonl"
        link_path = output_dir / f"{scope}_study_publication_links.jsonl"
        write_jsonl(publication_path, sorted(scope_publications, key=lambda row: row["publication_id"]))
        write_jsonl(cluster_path, sorted(scope_clusters, key=lambda row: row["study_id"]))
        write_jsonl(link_path, sorted(scope_links, key=lambda row: (row["study_id"], row["publication_id"])))
        outputs.extend([publication_path, cluster_path, link_path])
        scope_summary = summarize_study_publications(
            (
                (str(row["study_id"]), str(row["publication_id"]))
                for row in scope_links
            ),
            study_ids=(str(row["study_id"]) for row in scope_clusters),
        )
        scope_summary.update(
            publication_year_statistics(
                scope_publications, config.max_publication_year
            )
        )
        scope_summary["study_entity_count"] = len(
            {
                str(entity_id)
                for row in scope_clusters
                for entity_id in row.get("study_entity_ids") or []
            }
        )
        scope_summary["publication_category_overlap"] = category_overlap_statistics(
            scope_publications
        )
        scope_summary["study_category_overlap"] = category_overlap_statistics(
            scope_clusters
        )
        statistics["scopes"][scope] = scope_summary

    category_labels = {category.category_id: category.name for category in config.categories}
    selected_category_rows = category_statistics(
        scopes["selected"][1],
        scopes["selected"][2],
        category_labels,
        {
            str(row["publication_id"]): str(row["publication_type"])
            for row in scopes["selected"][0]
        },
    )
    statistics["selected_categories"] = selected_category_rows
    vector_publication_count = statistics["scopes"]["vector"][
        "unique_publication_count"
    ]
    vector_study_count = statistics["scopes"]["vector"]["study_count"]
    statistics["selected_retention_from_vector"] = {
        "publications": round(
            statistics["scopes"]["selected"]["unique_publication_count"]
            / vector_publication_count,
            6,
        )
        if vector_publication_count
        else 0.0,
        "studies": round(
            statistics["scopes"]["selected"]["study_count"] / vector_study_count,
            6,
        )
        if vector_study_count
        else 0.0,
    }
    summary_path = output_dir / "summary.json"
    write_json(summary_path, statistics)
    outputs.append(summary_path)
    return StageResult(
        outputs=outputs,
        inputs=[
            input_dir / "publications.jsonl",
            input_dir / "study_clusters.jsonl",
            input_dir / "study_publication_links.jsonl",
        ],
        statistics=statistics,
    )


TRIALSEARCH_URL = "https://trialsearch.who.int/Trial2.aspx?TrialID={trial_id}"
TRIALSEARCH_MARKERS = ("Main ID", "Public title", "Recruitment status")
TRIALSEARCH_RECORD_FIELDS = {
    "DataList3_ctl01_DescriptionLabel": "registry",
    "DataList3_ctl01_TrialIDLabel": "trial_registration_id",
    "DataList3_ctl01_Date_registrationLabel": "registration_date",
    "DataList3_ctl01_Primary_sponsorLabel": "primary_sponsor",
    "DataList3_ctl01_Public_titleLabel": "public_title",
    "DataList3_ctl01_Scientific_titleLabel": "scientific_title",
    "DataList3_ctl01_Recruitment_statusLabel": "recruitment_status",
    "DataList3_ctl01_Study_typeLabel": "study_type",
}


class _TrialSearchRecordParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.values: dict[str, list[str]] = defaultdict(list)
        self._active_field: str | None = None
        self._active_depth = 0

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        if self._active_field is not None:
            self._active_depth += 1
            return
        element_id = dict(attrs).get("id")
        field = TRIALSEARCH_RECORD_FIELDS.get(str(element_id or ""))
        if field is not None:
            self._active_field = field
            self._active_depth = 1

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        return

    def handle_data(self, data: str) -> None:
        if self._active_field is not None:
            self.values[self._active_field].append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._active_field is None:
            return
        self._active_depth -= 1
        if self._active_depth == 0:
            self._active_field = None


def _normalized_trial_id(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def trialsearch_page_diagnostics(
    trial_id: str, text: str
) -> dict[str, Any]:
    record_marker = 'id="DataList3_ctl01_TrialIDLabel"'
    marker_index = text.find(record_marker)
    parser = _TrialSearchRecordParser()
    if marker_index >= 0:
        record_start = text.rfind("<table", 0, marker_index)
        record_end = text.find('<table id="DataList4"', marker_index)
        if record_start < 0:
            record_start = max(0, marker_index - 10_000)
        if record_end < 0:
            record_end = min(len(text), marker_index + 100_000)
        parser.feed(text[record_start:record_end])
    fields = {
        field: " ".join(" ".join(parts).split())
        for field, parts in parser.values.items()
    }
    record_trial_id = fields.get("trial_registration_id", "")
    record_id_matches = bool(record_trial_id) and (
        _normalized_trial_id(record_trial_id) == _normalized_trial_id(trial_id)
    )
    has_title = bool(
        fields.get("public_title") or fields.get("scientific_title")
    )
    populated_field_count = sum(bool(value) for value in fields.values())
    contains = normalized_registration_id_occurs(trial_id, text)
    marker_count = sum(marker in text for marker in TRIALSEARCH_MARKERS)
    useful = record_id_matches and has_title and populated_field_count >= 4
    if useful:
        rejection_reason = None
    elif not record_trial_id:
        rejection_reason = "missing_trial_record"
    elif not record_id_matches:
        rejection_reason = "record_id_mismatch"
    elif not has_title:
        rejection_reason = "missing_trial_title"
    else:
        rejection_reason = "insufficient_trial_record_fields"
    return {
        "contains_original_id": contains,
        "record_trial_registration_id": record_trial_id or None,
        "record_id_matches": record_id_matches,
        "has_trial_title": has_title,
        "populated_record_field_count": populated_field_count,
        "useful_trial_page": useful,
        "rejection_reason": rejection_reason,
        "strict_trial_page": (
            useful and marker_count == len(TRIALSEARCH_MARKERS)
        ),
        "marker_count": marker_count,
    }


class _RateLimiter:
    def __init__(self, requests_per_second: float) -> None:
        self.interval = 1.0 / requests_per_second
        self.lock = threading.Lock()
        self.last_request = 0.0

    def wait(self) -> None:
        with self.lock:
            delay = self.interval - (time.monotonic() - self.last_request)
            if delay > 0:
                time.sleep(delay)
            self.last_request = time.monotonic()


def _pre_who_vector_scope(
    config: PipelineConfig,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    input_dir = stage_dir(config, "04b-pdf-download")
    publications = list(read_jsonl(input_dir / "publications.jsonl"))
    clusters = list(read_jsonl(input_dir / "study_clusters.jsonl"))
    links = list(read_jsonl(input_dir / "study_publication_links.jsonl"))
    vector_publication_ids = {
        str(row["publication_id"])
        for row in publications
        if row.get("publication_type") == "pubmed_article"
        and is_embeddable_publication(row)
    }
    vector_links = [
        row
        for row in links
        if str(row["publication_id"]) in vector_publication_ids
    ]
    vector_study_ids = {str(row["study_id"]) for row in vector_links}
    vector_studies = [
        row for row in clusters if str(row["study_id"]) in vector_study_ids
    ]
    vector_publications = [
        row
        for row in publications
        if str(row["publication_id"]) in vector_publication_ids
    ]
    return vector_publications, vector_studies, vector_links


def select_unique_trial_registration_candidates(
    vector_studies: Iterable[dict[str, Any]],
    evidence_rows: Iterable[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    studies = list(vector_studies)
    study_by_id = {str(row["study_id"]): row for row in studies}
    study_id_by_entity = {
        str(entity_id): study_id
        for study_id, row in study_by_id.items()
        for entity_id in row.get("study_entity_ids") or []
    }
    raw_candidates: dict[str, dict[str, Any]] = {}
    study_registration_ids: dict[str, set[str]] = defaultdict(set)
    registration_study_ids: dict[str, set[str]] = defaultdict(set)
    association_entity_ids: dict[tuple[str, str], set[str]] = defaultdict(set)

    for row in evidence_rows:
        entity_id = str(row["study_entity_id"])
        study_id = study_id_by_entity.get(entity_id)
        if study_id is None:
            continue
        trial_id = str(row["trial_registration_id"])
        study_registration_ids[study_id].add(trial_id)
        registration_study_ids[trial_id].add(study_id)
        association_entity_ids[(study_id, trial_id)].add(entity_id)
        entry = raw_candidates.setdefault(
            trial_id,
            {
                "trial_registration_id": trial_id,
                "registries": set(),
                "study_entity_ids": set(),
                "study_ids": set(),
                "evidence": [],
            },
        )
        entry["registries"].add(str(row.get("registry") or "unknown"))
        entry["study_entity_ids"].add(entity_id)
        entry["study_ids"].add(study_id)
        entry["evidence"].append(
            {
                "study_entity_id": entity_id,
                "registry": row.get("registry"),
                "confidence": row.get("confidence"),
                "source_fields": sorted(
                    {
                        str(evidence.get("source_field"))
                        for evidence in row.get("evidence") or []
                        if evidence.get("source_field")
                    }
                ),
            }
        )

    eligible_candidates: dict[str, dict[str, Any]] = {}
    excluded_associations: list[dict[str, Any]] = []
    exclusion_reason_counts: Counter[str] = Counter()
    for study_id in sorted(study_registration_ids):
        study_trial_ids = study_registration_ids[study_id]
        for trial_id in sorted(study_trial_ids):
            trial_study_ids = registration_study_ids[trial_id]
            reasons = []
            if len(study_trial_ids) != 1:
                reasons.append("study_has_multiple_registration_ids")
            if len(trial_study_ids) != 1:
                reasons.append("registration_id_links_multiple_studies")
            if reasons:
                exclusion_reason_counts.update(reasons)
                excluded_associations.append(
                    {
                        "study_id": study_id,
                        "trial_registration_id": trial_id,
                        "study_registration_id_count": len(study_trial_ids),
                        "registration_id_study_count": len(trial_study_ids),
                        "study_entity_ids": sorted(
                            association_entity_ids[(study_id, trial_id)]
                        ),
                        "reasons": reasons,
                    }
                )
                continue

            raw = raw_candidates[trial_id]
            eligible_candidates[trial_id] = {
                **raw,
                "registries": sorted(raw["registries"]),
                "study_entity_ids": sorted(raw["study_entity_ids"]),
                "study_ids": sorted(raw["study_ids"]),
            }

    eligible_study_ids = {
        str(candidate["study_ids"][0]) for candidate in eligible_candidates.values()
    }
    excluded_study_ids = {
        str(row["study_id"]) for row in excluded_associations
    }
    excluded_trial_ids = {
        str(row["trial_registration_id"]) for row in excluded_associations
    }
    statistics = {
        "policy": {
            "requires_exactly_one_registration_id_per_study": True,
            "requires_exactly_one_study_per_registration_id": True,
            "evaluated_before_trialsearch_lookup": True,
            "excluded_studies_remain_in_pubmed_corpus": True,
        },
        "pre_filter_candidate_study_count": len(study_registration_ids),
        "pre_filter_candidate_trial_registration_id_count": len(
            registration_study_ids
        ),
        "pre_filter_study_registration_association_count": sum(
            len(values) for values in study_registration_ids.values()
        ),
        "eligible_candidate_study_count": len(eligible_study_ids),
        "eligible_candidate_trial_registration_id_count": len(
            eligible_candidates
        ),
        "eligible_study_registration_association_count": len(
            eligible_candidates
        ),
        "excluded_candidate_study_count": len(excluded_study_ids),
        "excluded_candidate_trial_registration_id_count": len(
            excluded_trial_ids
        ),
        "excluded_study_registration_association_count": len(
            excluded_associations
        ),
        "exclusion_reason_counts": dict(sorted(exclusion_reason_counts.items())),
    }
    return (
        dict(sorted(eligible_candidates.items())),
        excluded_associations,
        statistics,
    )


def _trial_registration_candidate_scope(
    config: PipelineConfig,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    _, vector_studies, _ = _pre_who_vector_scope(config)
    return select_unique_trial_registration_candidates(
        vector_studies,
        read_jsonl(
            stage_dir(config, "03-normalize")
            / "trial_registration_evidence.jsonl"
        ),
    )


def _candidate_trial_ids(config: PipelineConfig) -> dict[str, dict[str, Any]]:
    candidates, _, _ = _trial_registration_candidate_scope(config)
    return candidates


def _configured_manifest_rows(
    config: PipelineConfig, managed_manifest_path: Path
) -> dict[str, dict[str, Any]]:
    manifests = [
        config.paths.who_manifest,
        config.paths.work_dir / "06_who" / "manifest.jsonl",
        managed_manifest_path,
    ]
    rows_by_id: dict[str, dict[str, Any]] = {}
    seen_paths: set[Path] = set()
    for path in manifests:
        resolved = path.resolve()
        if resolved in seen_paths or not path.exists():
            continue
        seen_paths.add(resolved)
        for row in read_jsonl(path):
            trial_id = row.get("trial_registration_id")
            if not trial_id:
                continue
            previous = rows_by_id.get(str(trial_id), {})
            rows_by_id[str(trial_id)] = {
                **previous,
                **{key: value for key, value in row.items() if value is not None},
            }
    return rows_by_id


def _existing_who_html(
    config: PipelineConfig,
    trial_id: str,
    old_manifest: dict[str, dict[str, Any]],
    managed_dir: Path,
) -> Path | None:
    candidates = [
        managed_dir / safe_filename(trial_id, ".html"),
        managed_dir.parent / "rejected_html" / safe_filename(trial_id, ".html"),
        config.paths.work_dir / "06_who" / "html" / safe_filename(trial_id, ".html"),
        config.paths.work_dir
        / "06_who"
        / "rejected_html"
        / safe_filename(trial_id, ".html"),
        config.paths.who_html_dir / safe_filename(trial_id, ".html"),
    ]
    row = old_manifest.get(trial_id)
    if row and row.get("html_path"):
        path = Path(str(row["html_path"]))
        candidates.insert(0, path if path.is_absolute() else config.config_path.parent / path)
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    return None


def _portable_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def _inspect_who_html(trial_id: str, path: Path, root: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    diagnostics = trialsearch_page_diagnostics(trial_id, text)
    return {
        "stored": bool(diagnostics["useful_trial_page"]),
        **diagnostics,
        "content_length_bytes": path.stat().st_size,
        "content_sha256": sha256_file(path),
        "html_path": _portable_path(path, root),
    }


def normalized_registration_id_occurs(trial_id: str, text: str) -> bool:
    target = _normalized_trial_id(trial_id)
    normalized_text = _normalized_trial_id(text)
    return bool(target) and target in normalized_text


def _fetch_who_page(
    trial_id: str,
    output_dir: Path,
    rejected_output_dir: Path,
    config: PipelineConfig,
    limiter: _RateLimiter,
) -> dict[str, Any]:
    try:
        import requests
    except ImportError as exc:  # pragma: no cover - dependency preflight catches this.
        raise RuntimeError("requests is required for live TrialSearch collection") from exc

    url = TRIALSEARCH_URL.format(trial_id=quote(trial_id, safe=""))
    last_error: str | None = None
    response = None
    started = time.monotonic()
    transient_statuses = {408, 425, 429, 500, 502, 503, 504}
    for attempt in range(config.network.retries + 1):
        try:
            limiter.wait()
            response = requests.get(
                url,
                headers={
                    "User-Agent": "master-thesis-reproducible-pipeline/1.0"
                },
                timeout=config.network.timeout_seconds,
                allow_redirects=True,
            )
            if response.status_code not in transient_statuses or attempt >= config.network.retries:
                break
            retry_after = response.headers.get("retry-after")
            try:
                delay = min(30.0, max(0.0, float(retry_after)))
            except (TypeError, ValueError):
                delay = min(2.0, 0.25 * (attempt + 1))
            time.sleep(delay)
        except requests.RequestException as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < config.network.retries:
                time.sleep(min(2.0, 0.25 * (attempt + 1)))
    base = {
        "trial_registration_id": trial_id,
        "lookup_url": url,
        "elapsed_ms": round((time.monotonic() - started) * 1000),
        "request_error": last_error if response is None else None,
        "attempt_count": attempt + 1,
        "reused_existing": False,
        "http_status": response.status_code if response is not None else None,
        "effective_url": response.url if response is not None else None,
        "redirect_chain": (
            [item.url for item in response.history] + [response.url]
            if response is not None
            else []
        ),
        "content_type": response.headers.get("content-type") if response is not None else None,
        "stored": False,
        "contains_original_id": False,
        "record_trial_registration_id": None,
        "record_id_matches": False,
        "has_trial_title": False,
        "populated_record_field_count": 0,
        "useful_trial_page": False,
        "rejection_reason": None,
        "strict_trial_page": False,
    }
    if response is None:
        return base
    text = response.text or ""
    diagnostics = trialsearch_page_diagnostics(trial_id, text)
    if response.status_code != 200:
        return {
            **base,
            **diagnostics,
            "content_length_bytes": len(response.content or b""),
            "content_sha256": hashlib.sha256(response.content or b"").hexdigest(),
        }
    target_dir = (
        output_dir
        if diagnostics["useful_trial_page"]
        else rejected_output_dir
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / safe_filename(trial_id, ".html")
    write_bytes(output_path, response.content or b"")
    return {
        **base,
        **_inspect_who_html(trial_id, output_path, config.config_path.parent),
        "http_status": response.status_code,
        "effective_url": response.url,
        "content_type": response.headers.get("content-type"),
        "request_error": None,
    }


def who_progress_statistics(config: PipelineConfig) -> dict[str, Any]:
    """Summarize atomically stored WHO pages without changing collector state."""
    candidates = _candidate_trial_ids(config)
    html_dir = stage_dir(config, "05-who") / "html"
    accepted: dict[str, dict[str, Any]] = {}
    for trial_id in candidates:
        path = html_dir / safe_filename(trial_id, ".html")
        if not path.exists():
            continue
        inspected = _inspect_who_html(
            trial_id,
            path,
            config.config_path.parent,
        )
        if inspected["stored"]:
            accepted[trial_id] = inspected

    registry_counts = Counter(
        registry
        for trial_id in accepted
        for registry in candidates[trial_id]["registries"]
    )
    accepted_entity_links = sum(
        len(candidates[trial_id]["study_entity_ids"])
        for trial_id in accepted
    )
    rejected_dir = html_dir.parent / "rejected_html"
    locally_available_count = sum(
        (html_dir / safe_filename(trial_id, ".html")).is_file()
        or (rejected_dir / safe_filename(trial_id, ".html")).is_file()
        for trial_id in candidates
    )
    return {
        "collection_status": "in_progress",
        "candidate_study_entity_count": len(
            {
                entity_id
                for row in candidates.values()
                for entity_id in row["study_entity_ids"]
            }
        ),
        "candidate_trial_registration_id_count": len(candidates),
        "who_publication_count": len(accepted),
        "remaining_candidate_count": len(candidates) - len(accepted),
        "locally_available_html_count": locally_available_count,
        "useful_trial_page_count": len(accepted),
        "rejected_html_page_count": locally_available_count - len(accepted),
        "empty_shell_page_count": locally_available_count - len(accepted),
        "study_entity_who_publication_link_count": accepted_entity_links,
        "strict_trial_page_count": sum(
            bool(row["strict_trial_page"]) for row in accepted.values()
        ),
        "registry_counts": dict(sorted(registry_counts.items())),
    }


def who_stage(context: StageContext) -> StageResult:
    config = context.config
    output_dir = stage_dir(config, "05-who")
    fetched_html_dir = output_dir / "html"
    rejected_html_dir = output_dir / "rejected_html"
    manifest_path = output_dir / "manifest.jsonl"
    publication_path = output_dir / "who_publications.jsonl"
    link_path = output_dir / "study_entity_publication_links.jsonl"
    excluded_association_path = (
        output_dir / "excluded_trial_registration_associations.jsonl"
    )
    missing_path = output_dir / "missing_trial_registration_ids.jsonl"
    summary_path = output_dir / "summary.json"
    candidates, excluded_associations, association_statistics = (
        _trial_registration_candidate_scope(config)
    )
    old_manifest = _configured_manifest_rows(config, manifest_path)
    fetched_html_dir.mkdir(parents=True, exist_ok=True)
    rejected_html_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for trial_id in candidates:
        existing = _existing_who_html(
            config, trial_id, old_manifest, fetched_html_dir
        )
        if existing is None:
            previous = old_manifest.get(trial_id, {})
            if (
                previous
                and not previous.get("request_error")
                and previous.get("http_status") is not None
            ):
                results[trial_id] = {
                    **previous,
                    "trial_registration_id": trial_id,
                    "lookup_url": TRIALSEARCH_URL.format(
                        trial_id=quote(trial_id, safe="")
                    ),
                    "reused_existing": True,
                    "stored": False,
                    "contains_original_id": False,
                    "record_trial_registration_id": None,
                    "record_id_matches": False,
                    "has_trial_title": False,
                    "populated_record_field_count": 0,
                    "useful_trial_page": False,
                    "rejection_reason": "terminal_http_response",
                    "strict_trial_page": False,
                }
                continue
            missing.append(trial_id)
            continue
        inspected = _inspect_who_html(trial_id, existing, config.config_path.parent)
        target_dir = (
            fetched_html_dir if inspected["stored"] else rejected_html_dir
        )
        managed_path = target_dir / safe_filename(trial_id, ".html")
        if existing.resolve() != managed_path.resolve():
            write_bytes(managed_path, existing.read_bytes())
        inspected = _inspect_who_html(
            trial_id, managed_path, config.config_path.parent
        )
        previous = old_manifest.get(trial_id, {})
        results[trial_id] = {
            "trial_registration_id": trial_id,
            "lookup_url": TRIALSEARCH_URL.format(trial_id=quote(trial_id, safe="")),
            "reused_existing": True,
            "http_status": previous.get("http_status"),
            "effective_url": previous.get("effective_url"),
            "redirect_chain": previous.get("redirect_chain") or [],
            "content_type": previous.get("content_type"),
            "elapsed_ms": previous.get("elapsed_ms"),
            "attempt_count": previous.get("attempt_count"),
            "request_error": None,
            **inspected,
        }

    missing_before_live_fetch = len(missing)
    if missing and context.mode == "live":
        fetched_html_dir.mkdir(parents=True, exist_ok=True)
        who_rates = [
            rate
            for rate in (
                config.network.requests_per_second,
                config.network.per_host_requests_per_second,
            )
            if rate > 0
        ]
        limiter = _RateLimiter(
            min(who_rates)
        )
        with ThreadPoolExecutor(max_workers=config.network.workers) as executor:
            future_ids = {
                executor.submit(
                    _fetch_who_page,
                    trial_id,
                    fetched_html_dir,
                    rejected_html_dir,
                    config,
                    limiter,
                ): trial_id
                for trial_id in missing
            }
            for future in as_completed(future_ids):
                trial_id = future_ids[future]
                results[trial_id] = future.result()
        missing = [
            trial_id for trial_id in candidates if not results.get(trial_id, {}).get("stored")
        ]

    manifest_rows = []
    publication_rows = []
    link_rows = []
    for trial_id, candidate in candidates.items():
        result = results.get(
            trial_id,
            {
                "trial_registration_id": trial_id,
                "lookup_url": TRIALSEARCH_URL.format(trial_id=quote(trial_id, safe="")),
                "stored": False,
                "contains_original_id": False,
                "record_trial_registration_id": None,
                "record_id_matches": False,
                "has_trial_title": False,
                "populated_record_field_count": 0,
                "useful_trial_page": False,
                "rejection_reason": "missing_from_snapshot",
                "strict_trial_page": False,
                "request_error": "missing_from_snapshot",
            },
        )
        manifest_rows.append(
            {
                **result,
                "registries": candidate["registries"],
                "study_ids": candidate["study_ids"],
                "study_entity_ids": candidate["study_entity_ids"],
            }
        )
        if not result.get("stored") or not result.get("useful_trial_page"):
            continue
        publication_id = f"who_trialsearch:{trial_id}"
        publication_rows.append(
            {
                "publication_id": publication_id,
                "publication_type": "who_trial_registration",
                "trial_registration_id": trial_id,
                "title": f"WHO TrialSearch registration {trial_id}",
                "url": result.get("effective_url") or result.get("lookup_url"),
                "html_path": result.get("html_path"),
                "html_sha256": result.get("content_sha256"),
                "useful_trial_page": True,
                "registries": candidate["registries"],
            }
        )
        link_rows.extend(
            {
                "study_entity_id": entity_id,
                "publication_id": publication_id,
            }
            for entity_id in candidate["study_entity_ids"]
        )

    unresolved = [row for row in manifest_rows if row.get("request_error")]
    terminal_failures = [
        row
        for row in manifest_rows
        if (
            not row.get("request_error")
            and not row.get("stored")
            and not row.get("html_path")
        )
    ]
    registry_counts = Counter(
        registry for row in publication_rows for registry in row.get("registries") or []
    )
    registry_outcomes: dict[str, dict[str, int]] = {}
    for registry in sorted(
        {
            registry
            for candidate in candidates.values()
            for registry in candidate["registries"]
        }
    ):
        registry_rows = [
            row for row in manifest_rows if registry in set(row.get("registries") or [])
        ]
        registry_outcomes[registry] = {
            "candidate_registration_ids": len(registry_rows),
            "accepted_publications": sum(bool(row.get("stored")) for row in registry_rows),
            "strict_trial_pages": sum(
                bool(row.get("strict_trial_page")) for row in registry_rows
            ),
            "unavailable": sum(not row.get("stored") for row in registry_rows),
        }
    status_counts = Counter(
        str(row.get("http_status"))
        for row in manifest_rows
        if row.get("http_status") is not None
    )
    rejection_reason_counts = Counter(
        str(row.get("rejection_reason") or "unknown")
        for row in manifest_rows
        if not row.get("stored") and not row.get("request_error")
    )
    rejected_html_count = sum(
        bool(row.get("html_path")) and not row.get("stored")
        for row in manifest_rows
    )
    summary = {
        "trial_registration_association_filter": association_statistics,
        "acceptance_policy": {
            "matching_dedicated_record_id": True,
            "requires_public_or_scientific_title": True,
            "minimum_populated_record_fields": 4,
        },
        "raw_rejected_html_retained": True,
        "candidate_study_entity_count": len(
            {entity_id for row in candidates.values() for entity_id in row["study_entity_ids"]}
        ),
        "candidate_trial_registration_id_count": len(candidates),
        "who_publication_count": len(publication_rows),
        "locally_available_html_count": sum(
            bool(row.get("html_path")) for row in manifest_rows
        ),
        "useful_trial_page_count": len(publication_rows),
        "rejected_html_page_count": rejected_html_count,
        "empty_shell_page_count": rejection_reason_counts.get(
            "missing_trial_record", 0
        ),
        "rejection_reason_counts": dict(sorted(rejection_reason_counts.items())),
        "broad_id_match_count": sum(
            bool(row.get("contains_original_id")) for row in manifest_rows
        ),
        "study_entity_who_publication_link_count": len(link_rows),
        "strict_trial_page_count": sum(row.get("strict_trial_page", False) for row in manifest_rows),
        "unresolved_request_error_count": len(unresolved),
        "terminal_lookup_failure_count": len(terminal_failures),
        "registry_counts": dict(sorted(registry_counts.items())),
        "registry_outcomes": registry_outcomes,
        "http_status_counts": dict(sorted(status_counts.items())),
        "reused_existing_html_count": sum(
            bool(row.get("reused_existing")) and bool(row.get("html_path"))
            for row in manifest_rows
        ),
        "fetched_html_count": sum(
            bool(row.get("stored")) and not row.get("reused_existing")
            for row in manifest_rows
        ),
    }
    write_jsonl(manifest_path, sorted(manifest_rows, key=lambda row: row["trial_registration_id"]))
    write_jsonl(publication_path, sorted(publication_rows, key=lambda row: row["publication_id"]))
    write_jsonl(link_path, sorted(link_rows, key=lambda row: (row["study_entity_id"], row["publication_id"])))
    write_jsonl(excluded_association_path, excluded_associations)
    write_jsonl(
        missing_path,
        [
            {
                "trial_registration_id": row["trial_registration_id"],
                "request_error": row.get("request_error"),
                "http_status": row.get("http_status"),
                "rejection_reason": row.get("rejection_reason"),
                "contains_original_id": bool(row.get("contains_original_id")),
                "useful_trial_page": bool(row.get("useful_trial_page")),
                "html_path": row.get("html_path"),
            }
            for row in manifest_rows
            if not row.get("stored")
        ],
    )
    vector_outputs, vector_statistics = _finalize_who_vector_scope(
        config,
        output_dir,
    )
    summary.update(vector_statistics)
    write_json(summary_path, summary)
    accepted_html_names = {
        safe_filename(str(row["trial_registration_id"]), ".html")
        for row in publication_rows
    }
    rejected_html_names = {
        safe_filename(str(row["trial_registration_id"]), ".html")
        for row in manifest_rows
        if row.get("html_path") and not row.get("stored")
    }
    for path in fetched_html_dir.glob("*.html"):
        if path.name not in accepted_html_names:
            path.unlink()
    for path in rejected_html_dir.glob("*.html"):
        if path.name not in rejected_html_names:
            path.unlink()
    if context.mode == "snapshot" and unresolved and config.require_complete_snapshot:
        raise RuntimeError(
            f"Snapshot lacks {len(unresolved)} WHO TrialSearch responses"
        )
    return StageResult(
        outputs=[
            fetched_html_dir,
            rejected_html_dir,
            manifest_path,
            publication_path,
            link_path,
            excluded_association_path,
            missing_path,
            summary_path,
            *vector_outputs,
        ],
        inputs=[
            stage_dir(config, "03-normalize") / "trial_registration_evidence.jsonl",
            stage_dir(config, "04b-pdf-download") / "publications.jsonl",
            stage_dir(config, "04b-pdf-download") / "study_clusters.jsonl",
            stage_dir(config, "04b-pdf-download") / "study_publication_links.jsonl",
            config.paths.who_manifest,
            config.paths.who_html_dir,
        ],
        statistics=summary,
        external_requests={
            "mode": context.mode,
            "endpoint": TRIALSEARCH_URL,
            "missing_before_live_fetch": missing_before_live_fetch,
        },
        warnings=(
            [f"{len(unresolved)} WHO registrations are absent from the snapshot"]
            if unresolved
            else []
        ),
    )


def _scope_link_map(path: Path) -> set[tuple[str, str]]:
    return {
        (str(row["study_id"]), str(row["publication_id"]))
        for row in read_jsonl(path)
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    stream = textio.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow({field: row.get(field) for field in fieldnames})
    write_text(path, stream.getvalue())


def _legacy_publication_dataset(
    name: str,
    publications: list[dict[str, Any]],
    links: list[dict[str, Any]],
    scope: str,
) -> dict[str, Any]:
    studies_by_publication: dict[str, list[str]] = defaultdict(list)
    for link in links:
        if scope in set(link.get("scopes") or []):
            studies_by_publication[str(link["publication_id"])].append(str(link["study_id"]))
    records = []
    for publication in publications:
        publication_id = str(publication["publication_id"])
        study_ids = sorted(set(studies_by_publication.get(publication_id, [])))
        if not study_ids:
            continue
        records.append(
            {
                "dataset_record_id": publication_id,
                "publication": publication,
                "ground_truth": {
                    "study_ids": study_ids,
                    "occurrence_count": len(study_ids),
                },
            }
        )
    return {
        "metadata": {
            "dataset_name": name,
            "format_version": 2,
            "unit": "unique publication",
            "publication_types": ["pubmed_article", "who_trial_registration"],
        },
        "summary": {"record_count": len(records)},
        "records": records,
    }


def is_confirmed_no_key_pdf_endpoint(publication: dict[str, Any]) -> bool:
    if publication.get("publication_type") != "pubmed_article":
        return False
    pdf = publication.get("pdf")
    if not isinstance(pdf, dict):
        return False
    if pdf.get("verified") is not True or pdf.get("verified_by") != "pdf_signature":
        return False
    verified_url = next(
        (
            str(value)
            for value in (
                pdf.get("final_url"),
                pdf.get("requested_url"),
                pdf.get("url"),
            )
            if value
        ),
        "",
    )
    return is_no_key_pdf_url(verified_url)


def is_locally_verified_pdf_publication(publication: dict[str, Any]) -> bool:
    if publication.get("publication_type") != "pubmed_article":
        return False
    pdf = publication.get("pdf")
    if not isinstance(pdf, dict):
        return False
    local_file = pdf.get("local_file")
    if not isinstance(local_file, dict):
        return False
    return (
        local_file.get("verification_status") == "verified"
        and local_file.get("store_id")
        and local_file.get("relative_path")
        and isinstance(local_file.get("size_bytes"), int)
        and int(local_file["size_bytes"]) > 0
        and isinstance(local_file.get("page_count"), int)
        and int(local_file["page_count"]) > 0
        and bool(re.fullmatch(r"[0-9a-f]{64}", str(local_file.get("sha256") or ""), re.I))
    )


def is_confirmed_no_key_pdf_publication(publication: dict[str, Any]) -> bool:
    """Compatibility name for the final, locally verified public-PDF policy."""
    return is_locally_verified_pdf_publication(publication)


def normalized_embedding_text(publication: dict[str, Any]) -> str:
    parts = [
        " ".join(str(publication.get(field) or "").split())
        for field in ("title", "abstract")
    ]
    return "\n".join(part for part in parts if part)


def is_embeddable_publication(publication: dict[str, Any]) -> bool:
    return bool(normalized_embedding_text(publication))


def embeddable_publication_ids(
    publication_ids: Iterable[str],
    publication_by_id: dict[str, dict[str, Any]],
) -> list[str]:
    return sorted(
        {
            publication_id
            for publication_id in publication_ids
            if publication_id in publication_by_id
            and is_embeddable_publication(publication_by_id[publication_id])
        }
    )


def is_usable_vector_publication(publication: dict[str, Any]) -> bool:
    """Compatibility alias for the Meerkat-compatible embedding policy."""
    return is_embeddable_publication(publication)


def is_usable_evaluation_publication(publication: dict[str, Any]) -> bool:
    return is_usable_vector_publication(publication)


def _finalize_who_vector_scope(
    config: PipelineConfig,
    output_dir: Path,
) -> tuple[list[Path], dict[str, Any]]:
    normalized_dir = stage_dir(config, "03-normalize")
    entities = list(read_jsonl(normalized_dir / "study_entities.jsonl"))
    entity_by_id = {str(row["study_entity_id"]): row for row in entities}
    pubmed_publications, base_studies, base_links = _pre_who_vector_scope(config)
    vector_entity_ids = {
        str(entity_id)
        for row in base_studies
        for entity_id in row.get("study_entity_ids") or []
    }
    study_pmids = {
        entity_id: {
            str(publication_id).split(":", 1)[1]
            for publication_id in entity_by_id[entity_id].get("publication_ids") or []
            if str(publication_id).startswith("pmid:")
        }
        for entity_id in sorted(vector_entity_ids)
    }
    study_names = {
        entity_id: {
            str(value)
            for value in (
                entity_by_id[entity_id].get("study_short_name"),
                entity_by_id[entity_id].get("study_canonical_key"),
            )
            if value
        }
        for entity_id in vector_entity_ids
    }
    study_reviews = {
        entity_id: str(
            entity_by_id[entity_id].get("review_doi")
            or entity_by_id[entity_id].get("source_file")
            or ""
        )
        for entity_id in vector_entity_ids
    }
    who_entity_links = list(
        read_jsonl(output_dir / "study_entity_publication_links.jsonl")
    )
    verified_trials: dict[str, set[str]] = defaultdict(set)
    for row in who_entity_links:
        publication_id = str(row["publication_id"])
        verified_trials[str(row["study_entity_id"])].add(
            publication_id.split(":", 1)[1]
        )
    final_dedup = conservative_clusters(
        study_pmids,
        study_names,
        study_reviews,
        verified_trial_ids=verified_trials,
        initial_clusters=(
            [str(value) for value in row.get("study_entity_ids") or []]
            for row in base_studies
        ),
        jaccard_threshold=config.jaccard_threshold,
    )

    base_to_final: dict[str, str] = {}
    for base in base_studies:
        members = [str(value) for value in base.get("study_entity_ids") or []]
        final_ids = {final_dedup.entity_to_cluster[member] for member in members}
        if len(final_ids) != 1:
            raise ValueError(
                f"Base study split during WHO study deduplication: {base['study_id']}"
            )
        base_to_final[str(base["study_id"])] = next(iter(final_ids))

    final_link_pairs = {
        (base_to_final[str(row["study_id"])], str(row["publication_id"]))
        for row in base_links
    }
    for row in who_entity_links:
        entity_id = str(row["study_entity_id"])
        final_id = final_dedup.entity_to_cluster.get(entity_id)
        if final_id is not None:
            final_link_pairs.add((final_id, str(row["publication_id"])))
    if config.require_one_to_one_publication_links:
        final_link_pairs, ambiguous_final_publication_ids = (
            _one_to_one_publication_links(final_link_pairs)
        )
    else:
        ambiguous_final_publication_ids = set()
    retained_final_publication_ids = {
        publication_id for _, publication_id in final_link_pairs
    }
    link_rows = [
        {
            "study_id": study_id,
            "publication_id": publication_id,
            "scopes": ["vector"],
        }
        for study_id, publication_id in sorted(final_link_pairs)
    ]

    who_publications = list(read_jsonl(output_dir / "who_publications.jsonl"))
    publication_rows = sorted(
        [
            row
            for row in [*pubmed_publications, *who_publications]
            if str(row["publication_id"]) in retained_final_publication_ids
        ],
        key=lambda row: str(row["publication_id"]),
    )
    publication_by_id = {
        str(row["publication_id"]): row for row in publication_rows
    }
    links_by_study: dict[str, set[str]] = defaultdict(set)
    for study_id, publication_id in final_link_pairs:
        links_by_study[study_id].add(publication_id)

    cluster_rows = []
    for final_id, member_ids in sorted(final_dedup.clusters.items()):
        publication_ids = sorted(links_by_study.get(final_id, set()))
        if not publication_ids:
            continue
        category_ids = sorted(
            {
                str(category_id)
                for publication_id in publication_ids
                for category_id in (
                    publication_by_id[publication_id].get("category_ids") or []
                )
            }
        )
        pubmed_count = sum(
            publication_by_id[publication_id]["publication_type"]
            == "pubmed_article"
            for publication_id in publication_ids
        )
        cluster_rows.append(
            {
                "study_id": final_id,
                "study_entity_ids": member_ids,
                "study_entity_count": len(member_ids),
                "publication_ids": publication_ids,
                "publication_count": len(publication_ids),
                "pubmed_publication_count": pubmed_count,
                "who_trialsearch_publication_count": (
                    len(publication_ids) - pubmed_count
                ),
                "has_multiple_publications": len(publication_ids) > 1,
                "category_ids": category_ids,
            }
        )

    entity_path = output_dir / "study_entities.jsonl"
    cluster_path = output_dir / "study_clusters.jsonl"
    publication_path = output_dir / "publications.jsonl"
    link_path = output_dir / "study_publication_links.jsonl"
    accepted_edge_path = output_dir / "accepted_final_study_dedup_edges.jsonl"
    same_review_path = output_dir / "same_review_final_dedup_audit.jsonl"
    transitive_path = output_dir / "blocked_transitive_final_dedup_audit.jsonl"
    retained_entity_ids = {
        str(entity_id)
        for row in cluster_rows
        for entity_id in row.get("study_entity_ids") or []
    }
    write_jsonl(
        entity_path,
        sorted(
            (entity_by_id[entity_id] for entity_id in retained_entity_ids),
            key=lambda row: str(row["study_entity_id"]),
        ),
    )
    write_jsonl(cluster_path, cluster_rows)
    write_jsonl(publication_path, publication_rows)
    write_jsonl(link_path, link_rows)
    write_jsonl(accepted_edge_path, final_dedup.accepted_edges)
    write_jsonl(same_review_path, final_dedup.skipped_same_review)
    write_jsonl(transitive_path, final_dedup.blocked_transitive)

    before_summary = summarize_study_publications(
        (
            (str(row["study_id"]), str(row["publication_id"]))
            for row in base_links
        ),
        study_ids=(str(row["study_id"]) for row in base_studies),
    )
    before_summary["study_entity_count"] = len(vector_entity_ids)
    after_summary = summarize_study_publications(
        final_link_pairs,
        study_ids=(str(row["study_id"]) for row in cluster_rows),
    )
    after_summary["study_entity_count"] = len(retained_entity_ids)
    after_summary["publication_type_counts"] = dict(
        sorted(Counter(row["publication_type"] for row in publication_rows).items())
    )
    return (
        [
            entity_path,
            cluster_path,
            publication_path,
            link_path,
            accepted_edge_path,
            same_review_path,
            transitive_path,
        ],
        {
            "vector_scope_before_who": before_summary,
            "vector_scope_after_who": after_summary,
            "one_to_one_publication_link_filter": {
                "applied": config.require_one_to_one_publication_links,
                "stage": "after strict WHO publication linking",
                "publications_excluded": len(ambiguous_final_publication_ids),
                "remaining_publications_linked_to_multiple_studies": (
                    after_summary["publications_linked_to_multiple_studies"]
                ),
            },
            "study_deduplication": final_dedup.diagnostics,
            "study_reduction_from_verified_registration_ids": (
                before_summary["study_count"] - after_summary["study_count"]
            ),
            "registration_id_assisted_study_merging_enabled": False,
        },
    )


def pdf_backed_usable_publication_ids(
    publication_ids: Iterable[str],
    publication_by_id: dict[str, dict[str, Any]],
) -> list[str]:
    scoped_ids = sorted(set(publication_ids))
    pdf_ids = [
        publication_id
        for publication_id in scoped_ids
        if is_locally_verified_pdf_publication(publication_by_id[publication_id])
    ]
    if not pdf_ids:
        return []
    who_ids = [
        publication_id
        for publication_id in scoped_ids
        if publication_by_id[publication_id].get("publication_type")
        == "who_trial_registration"
    ]
    return sorted([*pdf_ids, *who_ids])


def has_openalex_api_key_route(publication: dict[str, Any]) -> bool:
    if publication.get("publication_type") != "pubmed_article":
        return False
    openalex = publication.get("openalex") or {}
    return bool(
        openalex.get("has_openalex_content_pdf")
        or openalex.get("matches_oa_content_pdf_filter")
    )


def openalex_enabled_usable_publication_ids(
    publication_ids: Iterable[str],
    publication_by_id: dict[str, dict[str, Any]],
) -> list[str]:
    scoped_ids = sorted(set(publication_ids))
    qualifying_pubmed_ids = [
        publication_id
        for publication_id in scoped_ids
        if is_locally_verified_pdf_publication(publication_by_id[publication_id])
        or has_openalex_api_key_route(publication_by_id[publication_id])
    ]
    if not qualifying_pubmed_ids:
        return []
    who_ids = [
        publication_id
        for publication_id in scoped_ids
        if publication_by_id[publication_id].get("publication_type")
        == "who_trial_registration"
    ]
    return sorted([*qualifying_pubmed_ids, *who_ids])


def openalex_api_key_route_statistics(
    *,
    study_ids: Iterable[str],
    candidate_links: Iterable[dict[str, Any]],
    downloaded_publication_ids: Iterable[str],
    publication_by_id: dict[str, dict[str, Any]],
) -> dict[str, int]:
    """Count advertised OpenAlex content routes without treating them as downloads."""
    selected_study_ids = set(study_ids)
    candidate_publication_ids = {
        str(row["publication_id"])
        for row in candidate_links
        if str(row["study_id"]) in selected_study_ids
    }
    route_ids = {
        publication_id
        for publication_id in candidate_publication_ids
        if publication_by_id[publication_id].get("publication_type")
        == "pubmed_article"
        and has_openalex_api_key_route(publication_by_id[publication_id])
    }
    downloaded_ids = set(downloaded_publication_ids)
    overlap_ids = route_ids & downloaded_ids
    return {
        "openalex_api_key_route_publication_count": len(route_ids),
        "openalex_api_key_route_already_downloaded_count": len(overlap_ids),
        "additional_openalex_api_key_publication_count": len(
            route_ids - downloaded_ids
        ),
    }


def export_stage(context: StageContext) -> StageResult:
    config = context.config
    output_dir = stage_dir(config, "07-export")
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded_dir = stage_dir(config, "04b-pdf-download")
    who_dir = stage_dir(config, "05-who")
    selected_dir = stage_dir(config, "06-select")

    entities = list(read_jsonl(who_dir / "study_entities.jsonl"))
    entity_by_id = {str(row["study_entity_id"]): row for row in entities}
    vector_base_studies = list(read_jsonl(selected_dir / "vector_studies.jsonl"))
    vector_entity_ids = {
        str(entity_id)
        for row in vector_base_studies
        for entity_id in row.get("study_entity_ids") or []
    }
    who_summary = read_json(who_dir / "summary.json")
    final_clusters = {
        str(row["study_id"]): [
            str(value) for value in row.get("study_entity_ids") or []
        ]
        for row in vector_base_studies
    }
    entity_to_final = {
        entity_id: study_id
        for study_id, member_ids in final_clusters.items()
        for entity_id in member_ids
    }
    final_dedup = SimpleNamespace(
        clusters=final_clusters,
        entity_to_cluster=entity_to_final,
        accepted_edges=list(
            read_jsonl(who_dir / "accepted_final_study_dedup_edges.jsonl")
        ),
        skipped_same_review=list(
            read_jsonl(who_dir / "same_review_final_dedup_audit.jsonl")
        ),
        blocked_transitive=list(
            read_jsonl(who_dir / "blocked_transitive_final_dedup_audit.jsonl")
        ),
        diagnostics=who_summary["study_deduplication"],
    )
    base_to_final = {
        str(row["study_id"]): str(row["study_id"])
        for row in vector_base_studies
    }

    vector_base_links = _scope_link_map(
        selected_dir / "vector_study_publication_links.jsonl"
    )
    selected_base_links = _scope_link_map(
        selected_dir / "selected_study_publication_links.jsonl"
    )
    selected_base_studies = list(
        read_jsonl(selected_dir / "selected_studies.jsonl")
    )

    scopes_by_link: dict[tuple[str, str], set[str]] = defaultdict(set)
    for base_id, publication_id in vector_base_links:
        scopes_by_link[(base_to_final[base_id], publication_id)].add("vector")
    for base_id, publication_id in selected_base_links:
        scopes_by_link[(base_to_final[base_id], publication_id)].add("selected_evaluation")
    link_rows = [
        {
            "study_id": study_id,
            "publication_id": publication_id,
            "scopes": sorted(scopes),
        }
        for (study_id, publication_id), scopes in sorted(scopes_by_link.items())
    ]
    publication_rows = list(
        read_jsonl(selected_dir / "vector_publications.jsonl")
    )
    publication_rows.sort(key=lambda row: str(row["publication_id"]))
    publication_file_rows = list(
        read_jsonl(downloaded_dir / "publication_files.jsonl")
    )
    publication_files_by_id = {
        str(row["publication_id"]): row for row in publication_file_rows
    }
    enriched_publication_rows: list[dict[str, Any]] = []
    for publication in publication_rows:
        publication_id = str(publication["publication_id"])
        file_row = publication_files_by_id.get(publication_id)
        if file_row is None:
            enriched_publication_rows.append(publication)
            continue
        pdf = dict(publication.get("pdf") or {})
        pdf["local_file"] = {
            key: file_row.get(key)
            for key in (
                "store_id",
                "relative_path",
                "sha256",
                "size_bytes",
                "page_count",
                "media_type",
                "source_type",
                "source_host",
                "transport_type",
                "verification_status",
            )
        }
        enriched_publication_rows.append({**publication, "pdf": pdf})
    publication_rows = enriched_publication_rows
    publication_by_id = {
        str(row["publication_id"]): row for row in publication_rows
    }

    categories_by_base = {
        str(row["study_id"]): set(row.get("category_ids") or [])
        for row in vector_base_studies
    }
    selected_categories_by_base = {
        str(row["study_id"]): set(row.get("category_ids") or [])
        for row in selected_base_studies
    }
    category_ids_by_final: dict[str, set[str]] = defaultdict(set)
    for base_id, category_ids in categories_by_base.items():
        category_ids_by_final[base_to_final[base_id]].update(category_ids)
    selected_category_ids_by_final: dict[str, set[str]] = defaultdict(set)
    for base_id, category_ids in selected_categories_by_base.items():
        selected_category_ids_by_final[base_to_final[base_id]].update(category_ids)

    links_by_study: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for link in link_rows:
        links_by_study[str(link["study_id"])].append(link)
    cluster_rows: list[dict[str, Any]] = []
    for final_id, member_ids in final_dedup.clusters.items():
        links = links_by_study.get(final_id, [])
        vector_publication_ids = sorted(
            str(link["publication_id"])
            for link in links
            if "vector" in set(link["scopes"])
        )
        selected_publication_ids = sorted(
            str(link["publication_id"])
            for link in links
            if "selected_evaluation" in set(link["scopes"])
        )
        vector_store_publication_ids = embeddable_publication_ids(
            vector_publication_ids,
            publication_by_id,
        )
        selected_usable_publication_ids = embeddable_publication_ids(
            selected_publication_ids,
            publication_by_id,
        )
        # Compatibility aliases: OpenAlex PDF access no longer changes embedding
        # or evaluation membership.
        vector_with_openalex_publication_ids = vector_store_publication_ids
        selected_with_openalex_publication_ids = selected_usable_publication_ids
        pubmed_count = sum(
            publication_by_id[publication_id]["publication_type"] == "pubmed_article"
            for publication_id in vector_publication_ids
        )
        who_count = len(vector_publication_ids) - pubmed_count
        cluster_rows.append(
            {
                "study_id": final_id,
                "study_entity_ids": member_ids,
                "study_entity_count": len(member_ids),
                "publication_ids": vector_publication_ids,
                "publication_count": len(vector_publication_ids),
                "pubmed_publication_count": pubmed_count,
                "who_trialsearch_publication_count": who_count,
                "vector_store_publication_ids": vector_store_publication_ids,
                "vector_store_publication_count": len(vector_store_publication_ids),
                "vector_store_with_openalex_publication_ids": (
                    vector_with_openalex_publication_ids
                ),
                "vector_store_with_openalex_publication_count": len(
                    vector_with_openalex_publication_ids
                ),
                "selected_evaluation_publication_ids": selected_publication_ids,
                "selected_evaluation_publication_count": len(selected_publication_ids),
                "selected_evaluation_usable_publication_ids": (
                    selected_usable_publication_ids
                ),
                "selected_evaluation_usable_publication_count": len(
                    selected_usable_publication_ids
                ),
                "selected_evaluation_with_openalex_publication_ids": (
                    selected_with_openalex_publication_ids
                ),
                "selected_evaluation_with_openalex_publication_count": len(
                    selected_with_openalex_publication_ids
                ),
                "evaluation_eligible": bool(selected_usable_publication_ids),
                "selected_evaluation_eligible": len(
                    selected_usable_publication_ids
                )
                > 0,
                "has_multiple_publications": len(vector_store_publication_ids) > 1,
                "selected_evaluation_has_multiple_publications": len(
                    selected_usable_publication_ids
                )
                > 1,
                "vector_store_with_openalex_has_multiple_publications": len(
                    vector_with_openalex_publication_ids
                )
                > 1,
                "selected_evaluation_with_openalex_has_multiple_publications": len(
                    selected_with_openalex_publication_ids
                )
                > 1,
                "category_ids": sorted(category_ids_by_final.get(final_id, set())),
            }
        )

    candidate_vector_studies = [row for row in cluster_rows if row["publication_ids"]]
    selected_candidate_studies = [
        row for row in cluster_rows if row["selected_evaluation_publication_ids"]
    ]
    vector_studies = [
        row for row in cluster_rows if row["vector_store_publication_ids"]
    ]
    selected_studies = [
        {
            **row,
            "category_ids": sorted(
                selected_category_ids_by_final.get(str(row["study_id"]), set())
            ),
        }
        for row in cluster_rows
        if row["selected_evaluation_usable_publication_count"] > 0
    ]
    vector_with_openalex_studies = [
        row
        for row in cluster_rows
        if row["vector_store_with_openalex_publication_count"] > 0
    ]
    selected_with_openalex_studies = [
        row
        for row in cluster_rows
        if row["selected_evaluation_with_openalex_publication_count"] > 0
    ]
    vector_dataset = [
        {
            **row,
            "scope": "vector_store",
            "access_policy": "nonempty_normalized_title_or_abstract",
            "publication_ids": row["vector_store_publication_ids"],
            "publication_count": row["vector_store_publication_count"],
            "pubmed_publication_count": sum(
                publication_by_id[publication_id]["publication_type"]
                == "pubmed_article"
                for publication_id in row["vector_store_publication_ids"]
            ),
            "who_trialsearch_publication_count": sum(
                publication_by_id[publication_id]["publication_type"]
                == "who_trial_registration"
                for publication_id in row["vector_store_publication_ids"]
            ),
            "has_multiple_publications": row["vector_store_publication_count"] > 1,
        }
        for row in sorted(vector_studies, key=lambda row: row["study_id"])
    ]
    selected_dataset = [
        {
            **row,
            "scope": "selected_evaluation",
            "access_policy": (
                "selected_mesh_study_with_one_to_one_publication_links"
            ),
            "publication_ids": row["selected_evaluation_usable_publication_ids"],
            "publication_count": row[
                "selected_evaluation_usable_publication_count"
            ],
            "pubmed_publication_count": sum(
                publication_by_id[publication_id]["publication_type"] == "pubmed_article"
                for publication_id in row[
                    "selected_evaluation_usable_publication_ids"
                ]
            ),
            "who_trialsearch_publication_count": sum(
                publication_by_id[publication_id]["publication_type"] == "who_trial_registration"
                for publication_id in row[
                    "selected_evaluation_usable_publication_ids"
                ]
            ),
            "evaluation_eligible": True,
            "has_multiple_publications": row[
                "selected_evaluation_usable_publication_count"
            ]
            > 1,
        }
        for row in sorted(selected_studies, key=lambda row: row["study_id"])
    ]
    vector_with_openalex_dataset = [
        {
            **row,
            "scope": "vector_store_with_openalex",
            "access_policy": "deprecated_alias_of_vector_store",
            "publication_ids": row["vector_store_with_openalex_publication_ids"],
            "publication_count": row[
                "vector_store_with_openalex_publication_count"
            ],
            "pubmed_publication_count": sum(
                publication_by_id[publication_id]["publication_type"]
                == "pubmed_article"
                for publication_id in row[
                    "vector_store_with_openalex_publication_ids"
                ]
            ),
            "who_trialsearch_publication_count": sum(
                publication_by_id[publication_id]["publication_type"]
                == "who_trial_registration"
                for publication_id in row[
                    "vector_store_with_openalex_publication_ids"
                ]
            ),
            "has_multiple_publications": row[
                "vector_store_with_openalex_publication_count"
            ]
            > 1,
        }
        for row in sorted(
            vector_with_openalex_studies, key=lambda row: row["study_id"]
        )
    ]
    selected_with_openalex_dataset = [
        {
            **row,
            "scope": "selected_evaluation_with_openalex",
            "access_policy": "deprecated_alias_of_selected_evaluation",
            "publication_ids": row[
                "selected_evaluation_with_openalex_publication_ids"
            ],
            "publication_count": row[
                "selected_evaluation_with_openalex_publication_count"
            ],
            "pubmed_publication_count": sum(
                publication_by_id[publication_id]["publication_type"]
                == "pubmed_article"
                for publication_id in row[
                    "selected_evaluation_with_openalex_publication_ids"
                ]
            ),
            "who_trialsearch_publication_count": sum(
                publication_by_id[publication_id]["publication_type"]
                == "who_trial_registration"
                for publication_id in row[
                    "selected_evaluation_with_openalex_publication_ids"
                ]
            ),
            "evaluation_eligible": True,
            "has_multiple_publications": row[
                "selected_evaluation_with_openalex_publication_count"
            ]
            > 1,
        }
        for row in sorted(
            selected_with_openalex_studies, key=lambda row: row["study_id"]
        )
    ]
    vector_store_ids_by_study = {
        str(row["study_id"]): set(row["vector_store_publication_ids"])
        for row in vector_studies
    }
    selected_usable_ids_by_study = {
        str(row["study_id"]): set(row["selected_evaluation_usable_publication_ids"])
        for row in selected_studies
    }
    vector_with_openalex_ids_by_study = {
        str(row["study_id"]): set(row["vector_store_with_openalex_publication_ids"])
        for row in vector_with_openalex_studies
    }
    selected_with_openalex_ids_by_study = {
        str(row["study_id"]): set(
            row["selected_evaluation_with_openalex_publication_ids"]
        )
        for row in selected_with_openalex_studies
    }

    entity_path = output_dir / "study_entities.jsonl"
    cluster_path = output_dir / "study_clusters.jsonl"
    publication_path = output_dir / "publications.jsonl"
    publication_file_path = output_dir / "publication_files.jsonl"
    link_path = output_dir / "study_publication_links.jsonl"
    vector_path = output_dir / "vector_dataset.jsonl"
    selected_path = output_dir / "selected_evaluation_dataset.jsonl"
    vector_without_openalex_path = (
        output_dir / "vector_dataset_without_openalex.jsonl"
    )
    selected_without_openalex_path = (
        output_dir / "selected_evaluation_dataset_without_openalex.jsonl"
    )
    vector_with_openalex_path = output_dir / "vector_dataset_with_openalex.jsonl"
    selected_with_openalex_path = (
        output_dir / "selected_evaluation_dataset_with_openalex.jsonl"
    )
    accepted_edge_path = output_dir / "accepted_final_study_dedup_edges.jsonl"
    same_review_path = output_dir / "same_review_final_dedup_audit.jsonl"
    transitive_audit_path = output_dir / "blocked_transitive_final_dedup_audit.jsonl"
    write_jsonl(entity_path, sorted((entity_by_id[key] for key in vector_entity_ids), key=lambda row: row["study_entity_id"]))
    write_jsonl(cluster_path, sorted(cluster_rows, key=lambda row: row["study_id"]))
    write_jsonl(publication_path, publication_rows)
    write_jsonl(
        publication_file_path,
        sorted(publication_file_rows, key=lambda row: row["publication_id"]),
    )
    write_jsonl(link_path, link_rows)
    write_jsonl(vector_path, vector_dataset)
    write_jsonl(selected_path, selected_dataset)
    write_jsonl(vector_without_openalex_path, vector_dataset)
    write_jsonl(selected_without_openalex_path, selected_dataset)
    write_jsonl(vector_with_openalex_path, vector_dataset)
    write_jsonl(selected_with_openalex_path, selected_dataset)
    write_jsonl(accepted_edge_path, final_dedup.accepted_edges)
    write_jsonl(same_review_path, final_dedup.skipped_same_review)
    write_jsonl(transitive_audit_path, final_dedup.blocked_transitive)

    vector_store_link_rows = [
        {
            "study_id": str(row["study_id"]),
            "publication_id": str(row["publication_id"]),
            "scopes": ["vector_store"],
        }
        for row in link_rows
        if str(row["publication_id"]) in vector_store_ids_by_study.get(
            str(row["study_id"]), set()
        )
    ]
    selected_evaluation_study_ids = {
        str(row["study_id"]) for row in selected_studies
    }
    selected_evaluation_link_rows = [
        {
            "study_id": str(row["study_id"]),
            "publication_id": str(row["publication_id"]),
            "scopes": ["selected_evaluation"],
        }
        for row in link_rows
        if str(row["study_id"]) in selected_evaluation_study_ids
        and "selected_evaluation" in set(row["scopes"])
        and str(row["publication_id"]) in selected_usable_ids_by_study.get(
            str(row["study_id"]), set()
        )
    ]
    vector_with_openalex_link_rows = [
        {
            "study_id": str(row["study_id"]),
            "publication_id": str(row["publication_id"]),
            "scopes": ["vector_store_with_openalex"],
        }
        for row in link_rows
        if str(row["publication_id"])
        in vector_with_openalex_ids_by_study.get(str(row["study_id"]), set())
    ]
    selected_with_openalex_study_ids = {
        str(study["study_id"]) for study in selected_with_openalex_studies
    }
    selected_with_openalex_link_rows = [
        {
            "study_id": str(row["study_id"]),
            "publication_id": str(row["publication_id"]),
            "scopes": ["selected_evaluation_with_openalex"],
        }
        for row in link_rows
        if str(row["study_id"]) in selected_with_openalex_study_ids
        and "selected_evaluation" in set(row["scopes"])
        and str(row["publication_id"])
        in selected_with_openalex_ids_by_study.get(str(row["study_id"]), set())
    ]

    legacy_dir = output_dir / "legacy"
    vector_legacy_path = legacy_dir / "pdf_available_included_studies_dataset.json"
    selected_legacy_path = legacy_dir / "selected_pdf_available_category_year_included_studies_dataset.json"
    write_json(
        vector_legacy_path,
        _legacy_publication_dataset(
            "cochrane_confirmed_no_key_pdf_publications",
            publication_rows,
            vector_store_link_rows,
            "vector_store",
        ),
    )
    write_json(
        selected_legacy_path,
        _legacy_publication_dataset(
            "cochrane_selected_evaluation_publications",
            publication_rows,
            selected_evaluation_link_rows,
            "selected_evaluation",
        ),
    )

    candidate_vector_summary = summarize_study_publications(
        (
            (str(row["study_id"]), str(row["publication_id"]))
            for row in link_rows
            if "vector" in set(row["scopes"])
        ),
        study_ids=(str(row["study_id"]) for row in candidate_vector_studies),
    )
    selected_candidate_summary = summarize_study_publications(
        (
            (str(row["study_id"]), str(row["publication_id"]))
            for row in link_rows
            if "selected_evaluation" in set(row["scopes"])
        ),
        study_ids=(str(row["study_id"]) for row in selected_candidate_studies),
    )
    vector_summary = summarize_study_publications(
        (
            (str(row["study_id"]), str(row["publication_id"]))
            for row in vector_store_link_rows
        ),
        study_ids=(str(row["study_id"]) for row in vector_studies),
    )
    selected_summary = summarize_study_publications(
        (
            (str(row["study_id"]), str(row["publication_id"]))
            for row in selected_evaluation_link_rows
        ),
        study_ids=(str(row["study_id"]) for row in selected_studies),
    )
    vector_with_openalex_summary = summarize_study_publications(
        (
            (str(row["study_id"]), str(row["publication_id"]))
            for row in vector_with_openalex_link_rows
        ),
        study_ids=(
            str(row["study_id"]) for row in vector_with_openalex_studies
        ),
    )
    selected_with_openalex_summary = summarize_study_publications(
        (
            (str(row["study_id"]), str(row["publication_id"]))
            for row in selected_with_openalex_link_rows
        ),
        study_ids=(
            str(row["study_id"]) for row in selected_with_openalex_studies
        ),
    )
    candidate_vector_publication_ids = {
        str(row["publication_id"])
        for row in link_rows
        if "vector" in set(row["scopes"])
    }
    selected_candidate_publication_ids = {
        str(row["publication_id"])
        for row in link_rows
        if "selected_evaluation" in set(row["scopes"])
    }
    vector_publication_ids = {
        str(row["publication_id"]) for row in vector_store_link_rows
    }
    selected_publication_ids = {
        str(row["publication_id"]) for row in selected_evaluation_link_rows
    }
    vector_with_openalex_publication_ids = {
        str(row["publication_id"]) for row in vector_with_openalex_link_rows
    }
    selected_with_openalex_publication_ids = {
        str(row["publication_id"])
        for row in selected_with_openalex_link_rows
    }
    for scope_summary, scope_studies, scope_publication_ids in (
        (
            candidate_vector_summary,
            candidate_vector_studies,
            candidate_vector_publication_ids,
        ),
        (
            selected_candidate_summary,
            selected_candidate_studies,
            selected_candidate_publication_ids,
        ),
        (vector_summary, vector_studies, vector_publication_ids),
        (selected_summary, selected_studies, selected_publication_ids),
        (
            vector_with_openalex_summary,
            vector_with_openalex_studies,
            vector_with_openalex_publication_ids,
        ),
        (
            selected_with_openalex_summary,
            selected_with_openalex_studies,
            selected_with_openalex_publication_ids,
        ),
    ):
        scope_publications = [
            publication_by_id[publication_id]
            for publication_id in sorted(scope_publication_ids)
        ]
        scope_summary["study_entity_count"] = len(
            {
                str(entity_id)
                for row in scope_studies
                for entity_id in row.get("study_entity_ids") or []
            }
        )
        scope_summary["publication_type_counts"] = dict(
            sorted(
                Counter(
                    str(row["publication_type"]) for row in scope_publications
                ).items()
            )
        )
        scope_summary.update(
            publication_year_statistics(
                scope_publications, config.max_publication_year
            )
        )
    vector_candidate_link_rows = [
        row for row in link_rows if "vector" in set(row["scopes"])
    ]
    selected_candidate_link_rows = [
        row for row in link_rows if "selected_evaluation" in set(row["scopes"])
    ]
    vector_summary.update(
        openalex_api_key_route_statistics(
            study_ids=(str(row["study_id"]) for row in vector_studies),
            candidate_links=vector_candidate_link_rows,
            downloaded_publication_ids=(
                publication_id
                for publication_id in vector_publication_ids
                if is_locally_verified_pdf_publication(
                    publication_by_id[publication_id]
                )
            ),
            publication_by_id=publication_by_id,
        )
    )
    selected_summary.update(
        openalex_api_key_route_statistics(
            study_ids=(str(row["study_id"]) for row in selected_studies),
            candidate_links=selected_candidate_link_rows,
            downloaded_publication_ids=(
                publication_id
                for publication_id in selected_publication_ids
                if is_locally_verified_pdf_publication(
                    publication_by_id[publication_id]
                )
            ),
            publication_by_id=publication_by_id,
        )
    )
    vector_with_openalex_summary.update(
        openalex_api_key_route_statistics(
            study_ids=(
                str(row["study_id"]) for row in vector_with_openalex_studies
            ),
            candidate_links=vector_candidate_link_rows,
            downloaded_publication_ids=(
                publication_id
                for publication_id in vector_with_openalex_publication_ids
                if is_locally_verified_pdf_publication(
                    publication_by_id[publication_id]
                )
            ),
            publication_by_id=publication_by_id,
        )
    )
    selected_with_openalex_summary.update(
        openalex_api_key_route_statistics(
            study_ids=(
                str(row["study_id"]) for row in selected_with_openalex_studies
            ),
            candidate_links=selected_candidate_link_rows,
            downloaded_publication_ids=(
                publication_id
                for publication_id in selected_with_openalex_publication_ids
                if is_locally_verified_pdf_publication(
                    publication_by_id[publication_id]
                )
            ),
            publication_by_id=publication_by_id,
        )
    )
    for scope_summary, scope_publication_ids in (
        (vector_summary, vector_publication_ids),
        (selected_summary, selected_publication_ids),
        (vector_with_openalex_summary, vector_with_openalex_publication_ids),
        (
            selected_with_openalex_summary,
            selected_with_openalex_publication_ids,
        ),
    ):
        scope_summary["downloaded_pdf_publication_count"] = sum(
            is_locally_verified_pdf_publication(publication_by_id[publication_id])
            for publication_id in scope_publication_ids
        )
    labels = {category.category_id: category.name for category in config.categories}
    category_rows = category_statistics(
        selected_studies,
        selected_evaluation_link_rows,
        labels,
        {
            publication_id: str(row["publication_type"])
            for publication_id, row in publication_by_id.items()
        },
    )
    for row in category_rows:
        type_counts = row["publication_type_counts"]
        row["pubmed_publication_count"] = type_counts.get("pubmed_article", 0)
        row["who_trialsearch_publication_count"] = type_counts.get(
            "who_trial_registration", 0
        )
        category_study_ids = {
            str(study["study_id"])
            for study in selected_studies
            if row["category_id"] in set(study.get("category_ids") or [])
        }
        category_publication_ids = {
            str(link["publication_id"])
            for link in selected_evaluation_link_rows
            if str(link["study_id"]) in category_study_ids
        }
        category_downloaded_ids = {
            publication_id
            for publication_id in category_publication_ids
            if is_locally_verified_pdf_publication(
                publication_by_id[publication_id]
            )
        }
        row["downloaded_pdf_publication_count"] = len(category_downloaded_ids)
        row.update(
            openalex_api_key_route_statistics(
                study_ids=category_study_ids,
                candidate_links=selected_candidate_link_rows,
                downloaded_publication_ids=category_downloaded_ids,
                publication_by_id=publication_by_id,
            )
        )
    candidate_category_rows = category_statistics(
        selected_candidate_studies,
        selected_candidate_link_rows,
        labels,
        {
            publication_id: str(row["publication_type"])
            for publication_id, row in publication_by_id.items()
        },
    )
    category_rows_with_openalex = category_statistics(
        selected_with_openalex_studies,
        selected_with_openalex_link_rows,
        labels,
        {
            publication_id: str(row["publication_type"])
            for publication_id, row in publication_by_id.items()
        },
    )
    for row in category_rows_with_openalex:
        type_counts = row["publication_type_counts"]
        row["pubmed_publication_count"] = type_counts.get("pubmed_article", 0)
        row["who_trialsearch_publication_count"] = type_counts.get(
            "who_trial_registration", 0
        )
        category_study_ids = {
            str(study["study_id"])
            for study in selected_with_openalex_studies
            if row["category_id"] in set(study.get("category_ids") or [])
        }
        category_publication_ids = {
            str(link["publication_id"])
            for link in selected_with_openalex_link_rows
            if str(link["study_id"]) in category_study_ids
        }
        row["downloaded_pdf_publication_count"] = sum(
            is_locally_verified_pdf_publication(publication_by_id[publication_id])
            for publication_id in category_publication_ids
        )
        row.update(
            openalex_api_key_route_statistics(
                study_ids=category_study_ids,
                candidate_links=selected_candidate_link_rows,
                downloaded_publication_ids=(
                    publication_id
                    for publication_id in category_publication_ids
                    if is_locally_verified_pdf_publication(
                        publication_by_id[publication_id]
                    )
                ),
                publication_by_id=publication_by_id,
            )
        )

    stage_summaries = {
        "parsed": read_json(stage_dir(config, "01-parse") / "summary.json"),
        "included": read_json(stage_dir(config, "02-included") / "summary.json"),
        "normalized": read_json(stage_dir(config, "03-normalize") / "summary.json"),
        "pdf_available": read_json(
            stage_dir(config, "04-pdf-verify") / "summary.json"
        ),
        "pdf_downloaded": read_json(
            stage_dir(config, "04b-pdf-download") / "summary.json"
        ),
        "who": read_json(stage_dir(config, "05-who") / "summary.json"),
        "selected": read_json(stage_dir(config, "06-select") / "summary.json"),
    }
    summary = {
        "method": {
            "execution_mode": context.mode,
            "publication_types": ["pubmed_article", "who_trial_registration"],
            "publication_deduplication": {
                "pubmed_article": "normalized PMID",
                "who_trial_registration": "normalized trial registration ID",
            },
            "candidate_pdf_inclusion_policy": "computed_openalex_has_pdf_available",
            "pdf_availability_definition_version": (
                OPENALEX_PDF_AVAILABILITY_VERSION
            ),
            "vector_store_inclusion_policy": (
                "publication has a non-empty normalized title or abstract and is "
                "linked to exactly one included, deduplicated Cochrane study"
            ),
            "selected_evaluation_publication_policy": (
                "at least one embeddable PubMed publication selects the study by "
                "configured MeSH category and year; all linked full-corpus "
                "publications are retained"
            ),
            "evaluation_eligible": (
                "selected MeSH study with at least one embeddable publication; "
                "multi-publication status is reported separately"
            ),
            "who_augmentation_requires_vector_qualified_study": True,
            "dataset_versions": {
                "canonical": "text-embeddable publications independent of PDF access",
                "legacy_openalex_aliases": (
                    "deprecated byte-identical aliases of the canonical datasets"
                ),
            },
            "openalex_api_key_route_interpretation": (
                "advertised content.openalex.org route; not requested or verified. "
                "Additional counts exclude publications already downloaded from "
                "public no-key routes"
            ),
            "mesh_category_selection": {
                "source": "PubMed MeSH descriptor assignments",
                "tree_resolution": (
                    "descriptor UI resolved through MeSH descriptor tree metadata"
                ),
                "matching_rule": (
                    "a publication matches when a descriptor tree number equals a "
                    "configured prefix or is its descendant"
                ),
                "major_topic_required": False,
                "study_assignment": (
                    "a matching publication selects its study; all full-corpus "
                    "publications already satisfy the upstream one-to-one rule and "
                    "categories are multi-label"
                ),
                    "require_one_to_one_publication_links": (
                        config.require_one_to_one_publication_links
                    ),
            },
            "categories_are_multi_label": True,
            "maximum_publication_year": config.max_publication_year,
            "selected_categories": [
                {
                    "category_id": category.category_id,
                    "name": category.name,
                    "tree_prefixes": list(category.tree_prefixes),
                }
                for category in config.categories
            ],
        },
        "stages": stage_summaries,
        "final": {
            "vector": vector_summary,
            "selected_evaluation": selected_summary,
            "vector_without_openalex": vector_summary,
            "selected_evaluation_without_openalex": selected_summary,
            "vector_with_openalex": vector_summary,
            "selected_evaluation_with_openalex": selected_summary,
            "candidate_pools": {
                "openalex_pdf_available_vector_after_who": (
                    candidate_vector_summary
                ),
                "selected_categories_after_who": selected_candidate_summary,
            },
            "study_deduplication": final_dedup.diagnostics,
            "canonical_audit_publication_type_counts": dict(
                sorted(Counter(row["publication_type"] for row in publication_rows).items())
            ),
            "category_statistics": category_rows,
            "category_statistics_without_openalex": category_rows,
            "category_statistics_with_openalex": category_rows,
            "candidate_category_statistics": candidate_category_rows,
            "selected_study_category_overlap": category_overlap_statistics(
                selected_studies
            ),
        },
    }
    summary_path = output_dir / "run_summary.json"
    write_json(summary_path, summary)
    visualization_path = output_dir / "final_dataset_comparison.svg"
    render_final_dataset_comparison(summary, visualization_path)
    selected_visualization_path = (
        output_dir / "selected_evaluation_comparison.svg"
    )
    render_selected_evaluation_comparison(summary, selected_visualization_path)
    stage_visualization_paths = render_pipeline_stage_visualizations(
        summary, output_dir / "visualizations"
    )

    funnel_rows = [
        {
            "stage": "parsed_cochrane",
            "study_entities": stage_summaries["parsed"].get("study_entity_count"),
            "studies": stage_summaries["parsed"].get("study_entity_count"),
            "publications": stage_summaries["parsed"].get("publication_record_count"),
            "study_publication_links": None,
            "studies_with_one_publication": stage_summaries["parsed"].get("studies_with_one_publication"),
            "studies_with_more_than_one_publication": stage_summaries["parsed"].get("studies_with_more_than_one_publication"),
        },
        {
            "stage": "included_only",
            "study_entities": stage_summaries["included"].get("study_entity_count"),
            "studies": stage_summaries["included"].get("study_entity_count"),
            "publications": stage_summaries["included"].get("publication_record_count"),
            "study_publication_links": None,
            "studies_with_one_publication": stage_summaries["included"].get("included_studies_with_one_publication"),
            "studies_with_more_than_one_publication": stage_summaries["included"].get("included_studies_with_more_than_one_publication"),
        },
        {
            "stage": "pmid_normalized_and_study_deduplicated",
            "study_entities": stage_summaries["normalized"].get("study_entity_count"),
            "studies": stage_summaries["normalized"].get("study_count"),
            "publications": stage_summaries["normalized"].get("unique_pmid_publication_count"),
            "study_publication_links": stage_summaries["normalized"].get("study_publication_link_count"),
            "studies_with_one_publication": stage_summaries["normalized"].get("studies_with_one_publication"),
            "studies_with_more_than_one_publication": stage_summaries["normalized"].get("studies_with_more_than_one_publication"),
        },
        {
            "stage": "embeddable_pubmed_vector",
            "study_entities": stage_summaries["who"]["vector_scope_before_who"].get("study_entity_count"),
            "studies": stage_summaries["who"]["vector_scope_before_who"].get("study_count"),
            "publications": stage_summaries["who"]["vector_scope_before_who"].get("unique_publication_count"),
            "study_publication_links": stage_summaries["who"]["vector_scope_before_who"].get("study_publication_link_count"),
            "studies_with_one_publication": stage_summaries["who"]["vector_scope_before_who"].get("studies_with_one_publication"),
            "studies_with_more_than_one_publication": stage_summaries["who"]["vector_scope_before_who"].get("studies_with_more_than_one_publication"),
        },
        {
            "stage": "who_augmented_vector",
            "study_entities": stage_summaries["who"]["vector_scope_after_who"].get("study_entity_count"),
            "studies": stage_summaries["who"]["vector_scope_after_who"].get("study_count"),
            "publications": stage_summaries["who"]["vector_scope_after_who"].get("unique_publication_count"),
            "study_publication_links": stage_summaries["who"]["vector_scope_after_who"].get("study_publication_link_count"),
            "studies_with_one_publication": stage_summaries["who"]["vector_scope_after_who"].get("studies_with_one_publication"),
            "studies_with_more_than_one_publication": stage_summaries["who"]["vector_scope_after_who"].get("studies_with_more_than_one_publication"),
        },
        {
            "stage": "downloaded_verified_public_pdfs",
            "study_entities": stage_summaries["pdf_downloaded"]["downloaded_verified_subset"].get("study_entity_count"),
            "studies": stage_summaries["pdf_downloaded"]["downloaded_verified_subset"].get("study_count"),
            "publications": stage_summaries["pdf_downloaded"]["downloaded_verified_subset"].get("unique_publication_count"),
            "study_publication_links": stage_summaries["pdf_downloaded"]["downloaded_verified_subset"].get("study_publication_link_count"),
            "studies_with_one_publication": stage_summaries["pdf_downloaded"]["downloaded_verified_subset"].get("studies_with_one_publication"),
            "studies_with_more_than_one_publication": stage_summaries["pdf_downloaded"]["downloaded_verified_subset"].get("studies_with_more_than_one_publication"),
        },
        {
            "stage": "vector_store",
            "study_entities": vector_summary["study_entity_count"],
            "studies": vector_summary["study_count"],
            "publications": vector_summary["unique_publication_count"],
            "study_publication_links": vector_summary["study_publication_link_count"],
            "studies_with_one_publication": vector_summary["studies_with_one_publication"],
            "studies_with_more_than_one_publication": vector_summary["studies_with_more_than_one_publication"],
        },
        {
            "stage": "selected_evaluation",
            "study_entities": selected_summary["study_entity_count"],
            "studies": selected_summary["study_count"],
            "publications": selected_summary["unique_publication_count"],
            "study_publication_links": selected_summary["study_publication_link_count"],
            "studies_with_one_publication": selected_summary["studies_with_one_publication"],
            "studies_with_more_than_one_publication": selected_summary["studies_with_more_than_one_publication"],
        },
    ]
    funnel_by_stage = {str(row["stage"]): row for row in funnel_rows}
    retention_bases = {
        "included_only": "parsed_cochrane",
        "pmid_normalized_and_study_deduplicated": "included_only",
        "embeddable_pubmed_vector": (
            "pmid_normalized_and_study_deduplicated"
        ),
        "downloaded_verified_public_pdfs": "embeddable_pubmed_vector",
        "who_augmented_vector": "embeddable_pubmed_vector",
        "vector_store": "who_augmented_vector",
        "selected_evaluation": "vector_store",
    }
    for row in funnel_rows:
        basis_stage = retention_bases.get(str(row["stage"]))
        basis = funnel_by_stage.get(basis_stage or "", {})
        studies = row.get("studies")
        publications = row.get("publications")
        basis_studies = basis.get("studies")
        basis_publications = basis.get("publications")
        row["retention_basis_stage"] = basis_stage
        row["study_retention_from_previous"] = (
            round(int(studies) / int(basis_studies), 6)
            if studies is not None and basis_studies
            else None
        )
        row["publication_retention_from_previous"] = (
            round(int(publications) / int(basis_publications), 6)
            if publications is not None and basis_publications
            else None
        )
    funnel_path = output_dir / "pipeline_funnel.csv"
    category_path = output_dir / "category_statistics.csv"
    category_with_openalex_path = (
        output_dir / "category_statistics_with_openalex.csv"
    )
    funnel_fields = [
        "stage",
        "study_entities",
        "studies",
        "publications",
        "study_publication_links",
        "studies_with_one_publication",
        "studies_with_more_than_one_publication",
        "retention_basis_stage",
        "study_retention_from_previous",
        "publication_retention_from_previous",
    ]
    category_fields = [
        "category_id",
        "category_name",
        "study_entity_count",
        "study_count",
        "unique_publication_count",
        "downloaded_pdf_publication_count",
        "study_publication_link_count",
        "studies_with_one_publication",
        "studies_with_more_than_one_publication",
        "pubmed_publication_count",
        "who_trialsearch_publication_count",
        "openalex_api_key_route_publication_count",
        "openalex_api_key_route_already_downloaded_count",
        "additional_openalex_api_key_publication_count",
        "publication_count_distribution",
        "publication_type_counts",
    ]
    _write_csv(funnel_path, funnel_rows, funnel_fields)
    _write_csv(category_path, category_rows, category_fields)
    _write_csv(
        category_with_openalex_path,
        category_rows,
        category_fields,
    )

    def report_value(value: Any) -> Any:
        return "" if value is None else value

    report_lines = [
        "# Cochrane Pipeline Report",
        "",
        "WHO TrialSearch HTML pages are publications throughout this report.",
        "Counts are computed from canonical deduplicated study-publication links.",
        "",
        "## Deliverable datasets",
        "",
        "| Corpus | Entities | Studies | Downloaded PDFs | Additional OpenAlex API-key routes | WHO | Publications | Study-publication links | Publications linked to >1 study | One publication | More than one |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Full retrieval corpus | {vector_summary['study_entity_count']} | {vector_summary['study_count']} | {vector_summary['downloaded_pdf_publication_count']} | {vector_summary['additional_openalex_api_key_publication_count']} | {vector_summary['publication_type_counts'].get('who_trial_registration', 0)} | {vector_summary['unique_publication_count']} | {vector_summary['study_publication_link_count']} | {vector_summary['publications_linked_to_multiple_studies']} | {vector_summary['studies_with_one_publication']} | {vector_summary['studies_with_more_than_one_publication']} |",
        f"| MeSH evaluation corpus | {selected_summary['study_entity_count']} | {selected_summary['study_count']} | {selected_summary['downloaded_pdf_publication_count']} | {selected_summary['additional_openalex_api_key_publication_count']} | {selected_summary['publication_type_counts'].get('who_trial_registration', 0)} | {selected_summary['unique_publication_count']} | {selected_summary['study_publication_link_count']} | {selected_summary['publications_linked_to_multiple_studies']} | {selected_summary['studies_with_one_publication']} | {selected_summary['studies_with_more_than_one_publication']} |",
        "",
        "PDF counts are coverage annotations only. They do not determine retrieval-corpus or MeSH-evaluation-corpus membership.",
        "",
        "## Pipeline funnel",
        "",
        "| Stage | Studies | Publications | Links | One publication | More than one |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    report_lines.extend(
        f"| {row['stage']} | {report_value(row.get('studies'))} | {report_value(row.get('publications'))} | {report_value(row.get('study_publication_links'))} | {report_value(row.get('studies_with_one_publication'))} | {report_value(row.get('studies_with_more_than_one_publication'))} |"
        for row in funnel_rows
    )
    report_lines.extend(
        [
        "",
        "## Selected categories",
        "",
            "| Category | Entities | Studies | Downloaded PDFs | WHO | Publications | Additional OpenAlex API-key routes | Study-publication links | Publications linked to >1 study | One publication | More than one |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    report_lines.extend(
        f"| {row['category_name']} | {row['study_entity_count']} | {row['study_count']} | {row['downloaded_pdf_publication_count']} | {row['who_trialsearch_publication_count']} | {row['unique_publication_count']} | {row['additional_openalex_api_key_publication_count']} | {row['study_publication_link_count']} | {row['publications_linked_to_multiple_studies']} | {row['studies_with_one_publication']} | {row['studies_with_more_than_one_publication']} |"
        for row in category_rows
    )
    report_lines.extend(
        [
            "",
            "## Method",
            "",
            "Only studies marked included by Cochrane are retained. PubMed publications are deduplicated by normalized PMID. WHO TrialSearch publications are deduplicated by normalized registration ID and accepted only when a populated TrialSearch record has a matching dedicated record ID, a title, and at least four populated fields.",
            "",
            "Studies are conservatively deduplicated across reviews using complete pre-filter PMID sets: a shared PMID with Jaccard overlap of at least the configured threshold, or a shared PMID with compatible normalized names. PMID component merges use complete-link evidence to prevent aggregate rows from bridging unrelated studies. Same-review entities are never merged automatically.",
            "",
            "Before WHO lookup, registration associations must be one-to-one in both directions: the deduplicated study must have exactly one candidate registration ID, and that ID must occur in exactly one deduplicated study. Ambiguous associations are exported for audit but cannot create a WHO publication or merge studies. The underlying studies and their PubMed publications remain in the corpus.",
            "",
            "A publication is embeddable when its normalized title or abstract is non-empty. PDF availability, downloaded files, and OpenAlex API-key routes are retained as independent coverage annotations and never determine dataset membership. Verified WHO TrialSearch publications augment embeddable studies.",
            "",
            f"The MeSH evaluation corpus is multi-label and uses MeSH prefixes {', '.join(prefix for category in config.categories for prefix in category.tree_prefixes)} with trigger publications no later than {config.max_publication_year}. PubMed MeSH descriptor UIs are resolved to descriptor tree numbers; exact prefix matches and descendants are accepted. A matching publication selects its study, after which all linked full-corpus publications are retained. The one-to-one relationship rule has already been enforced in Stages 03 and 05. One-publication and multi-publication counts are reported separately.",
        ]
    )
    report_path = output_dir / "report.md"
    write_text(report_path, "\n".join(report_lines))

    diagram_path = output_dir / "pipeline_diagram.md"
    funnel_labels = {
        str(row["stage"]): (
            f"{row.get('studies') or 0} studies<br/>{row.get('publications') or 0} publications"
        )
        for row in funnel_rows
    }
    diagram = [
        "# Generated Pipeline Diagram",
        "",
        "```mermaid",
        "flowchart TD",
        f"  A[\"Parsed Cochrane<br/>{funnel_labels['parsed_cochrane']}\"]",
        f"  B[\"Included only<br/>{funnel_labels['included_only']}\"]",
        f"  C[\"PMID and study deduplication<br/>{funnel_labels['pmid_normalized_and_study_deduplicated']}\"]",
        f"  D[\"Embeddable PubMed vector<br/>{funnel_labels['embeddable_pubmed_vector']}\"]",
        f"  E[\"Strict one-to-one WHO augmentation<br/>{funnel_labels['who_augmented_vector']}\"]",
        f"  F[\"Selected MeSH evaluation<br/>{funnel_labels['selected_evaluation']}\"]",
        f"  G[\"Optional downloaded PDFs<br/>{funnel_labels['downloaded_verified_public_pdfs']}\"]",
        "  A --> B --> C --> D",
        "  D --> E --> F",
        "  D -. coverage only .-> G",
        "```",
    ]
    write_text(diagram_path, "\n".join(diagram))

    outputs = [
        entity_path,
        cluster_path,
        publication_path,
        publication_file_path,
        link_path,
        vector_path,
        selected_path,
        vector_without_openalex_path,
        selected_without_openalex_path,
        vector_with_openalex_path,
        selected_with_openalex_path,
        accepted_edge_path,
        same_review_path,
        transitive_audit_path,
        vector_legacy_path,
        selected_legacy_path,
        summary_path,
        visualization_path,
        selected_visualization_path,
        *stage_visualization_paths,
        funnel_path,
        category_path,
        category_with_openalex_path,
        report_path,
        diagram_path,
    ]
    return StageResult(
        outputs=outputs,
        inputs=[
            who_dir / "study_entities.jsonl",
            downloaded_dir / "publication_files.jsonl",
            selected_dir / "vector_studies.jsonl",
            selected_dir / "vector_publications.jsonl",
            selected_dir / "vector_study_publication_links.jsonl",
            selected_dir / "selected_studies.jsonl",
            selected_dir / "selected_study_publication_links.jsonl",
            who_dir / "who_publications.jsonl",
            who_dir / "study_entity_publication_links.jsonl",
        ],
        statistics=summary["final"],
    )
