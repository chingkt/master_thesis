from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Any

from .config import PipelineConfig
from .io import read_jsonl
from .pdf_store import (
    load_all_publication_file_manifests,
    validate_pdf_store,
    verify_publication_file_manifest,
)
from .stages import (
    embeddable_publication_ids,
    is_embeddable_publication,
    is_usable_vector_publication,
    stage_dir,
)


def preflight(config: PipelineConfig, mode: str) -> list[str]:
    errors: list[str] = []
    if mode not in {"snapshot", "live"}:
        return [f"Unsupported mode: {mode}"]
    if mode == "snapshot":
        if not (
            config.paths.parsed_reviews_snapshot
            and config.paths.parsed_reviews_snapshot.exists()
        ) and not config.paths.input_html.exists():
            errors.append("Neither parsed review snapshot nor input HTML directory exists")
        required = {
            "PubMed abstracts": config.paths.pubmed_abstracts,
            "PubMed MeSH terms": config.paths.pubmed_mesh_terms,
            "MeSH descriptors": config.paths.mesh_descriptors,
            "OpenAlex works": config.paths.openalex_works,
            "direct PDF verification audit mapping": config.paths.verified_pdf_direct,
        }
        if config.include_high_confidence_pdf_recovery:
            required["high-confidence PDF verification audit mapping"] = (
                config.paths.verified_pdf_high
            )
        errors.extend(f"Missing {name}: {path}" for name, path in required.items() if not path.exists())
    else:
        if not config.paths.input_html.exists():
            errors.append(f"Input HTML directory does not exist: {config.paths.input_html}")
        if not (os.environ.get("NCBI_EMAIL") or os.environ.get("EMAIL")):
            errors.append("Set NCBI_EMAIL (or EMAIL) for live PubMed collection")
        if not os.environ.get("OPENALEX_API_KEY"):
            errors.append("Set OPENALEX_API_KEY for live OpenAlex collection")
    if config.max_publication_year < 1800:
        errors.append("Maximum publication year is invalid")
    return errors


def validate_final_outputs(config: PipelineConfig) -> list[str]:
    final_dir = stage_dir(config, "07-export")
    publication_path = final_dir / "publications.jsonl"
    entity_path = final_dir / "study_entities.jsonl"
    cluster_path = final_dir / "study_clusters.jsonl"
    link_path = final_dir / "study_publication_links.jsonl"
    vector_path = final_dir / "vector_dataset.jsonl"
    selected_path = final_dir / "selected_evaluation_dataset.jsonl"
    vector_without_openalex_path = final_dir / "vector_dataset_without_openalex.jsonl"
    selected_without_openalex_path = (
        final_dir / "selected_evaluation_dataset_without_openalex.jsonl"
    )
    vector_with_openalex_path = final_dir / "vector_dataset_with_openalex.jsonl"
    selected_with_openalex_path = (
        final_dir / "selected_evaluation_dataset_with_openalex.jsonl"
    )
    publication_file_path = final_dir / "publication_files.jsonl"
    visualization_path = final_dir / "final_dataset_comparison.svg"
    selected_visualization_path = (
        final_dir / "selected_evaluation_comparison.svg"
    )
    stage_visualization_paths = [
        final_dir / "visualizations" / filename
        for filename in (
            "01_parse.svg",
            "02_included_only.svg",
            "03_normalize_deduplicate.svg",
            "04_pdf_acquisition.svg",
            "05_who_augmentation.svg",
            "06_mesh_selection.svg",
            "07_final_datasets.svg",
            "pipeline_overview.svg",
            "data_model.svg",
            "03_study_deduplication_logic.svg",
            "06_mesh_selection_logic.svg",
        )
    ]
    required = [
        publication_path,
        entity_path,
        cluster_path,
        link_path,
        vector_path,
        selected_path,
        vector_without_openalex_path,
        selected_without_openalex_path,
        vector_with_openalex_path,
        selected_with_openalex_path,
        publication_file_path,
        visualization_path,
        selected_visualization_path,
        *stage_visualization_paths,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return [f"Missing final output: {path}" for path in missing]

    errors: list[str] = []
    visualization = visualization_path.read_text(encoding="utf-8")
    if not visualization.lstrip().startswith("<svg"):
        errors.append("Final dataset visualization is not an SVG document")
    for label in (
        "Final Publication Corpora",
        "Full retrieval corpus",
        "MeSH evaluation corpus",
    ):
        if label not in visualization:
            errors.append(f"Final dataset visualization lacks label: {label}")
    selected_visualization = selected_visualization_path.read_text(encoding="utf-8")
    if not selected_visualization.lstrip().startswith("<svg"):
        errors.append("MeSH evaluation visualization is not an SVG document")
    for label in (
        "MeSH Evaluation Corpus",
        "Category Breakdown",
        "Publication Years",
        "Publication Composition",
        "Dataset membership",
    ):
        if label not in selected_visualization:
            errors.append(
                f"MeSH evaluation visualization lacks label: {label}"
            )
    for stage_index, stage_visualization_path in enumerate(
        stage_visualization_paths[:7], start=1
    ):
        stage_visualization = stage_visualization_path.read_text(encoding="utf-8")
        if not stage_visualization.lstrip().startswith("<svg"):
            errors.append(
                f"Stage {stage_index:02d} visualization is not an SVG document"
            )
        if f"Stage {stage_index:02d}" not in stage_visualization:
            errors.append(
                f"Stage {stage_index:02d} visualization lacks its stage label"
            )
    overview = stage_visualization_paths[7].read_text(encoding="utf-8")
    if "Pipeline Overview" not in overview or "Study Track" not in overview:
        errors.append("Pipeline overview visualization lacks required sections")
    for index, label in (
        (8, "Dataset Units and Relationships"),
        (9, "Conservative Study Deduplication"),
        (10, "MeSH Evaluation Selection Logic"),
    ):
        content = stage_visualization_paths[index].read_text(encoding="utf-8")
        if label not in content:
            errors.append(f"Conceptual visualization lacks label: {label}")
    publications = list(read_jsonl(publication_path))
    publication_files = list(read_jsonl(publication_file_path))
    entities = list(read_jsonl(entity_path))
    studies = list(read_jsonl(cluster_path))
    links = list(read_jsonl(link_path))
    publication_ids = [str(row.get("publication_id") or "") for row in publications]
    study_ids = [str(row.get("study_id") or "") for row in studies]
    if len(publication_ids) != len(set(publication_ids)):
        errors.append("Duplicate publication_id values in publications.jsonl")
    if len(study_ids) != len(set(study_ids)):
        errors.append("Duplicate study_id values in study_clusters.jsonl")
    known_publications = set(publication_ids)
    known_studies = set(study_ids)
    entity_ids = [str(row.get("study_entity_id") or "") for row in entities]
    if len(entity_ids) != len(set(entity_ids)):
        errors.append("Duplicate study_entity_id values in study_entities.jsonl")
    known_entities = set(entity_ids)
    clustered_entities: set[str] = set()
    for row in studies:
        member_ids = [str(value) for value in row.get("study_entity_ids") or []]
        for entity_id in member_ids:
            if entity_id not in known_entities:
                errors.append(f"Study cluster references unknown entity: {entity_id}")
            if entity_id in clustered_entities:
                errors.append(f"Study entity appears in multiple clusters: {entity_id}")
            clustered_entities.add(entity_id)
    if clustered_entities != known_entities:
        errors.append("Study clusters do not partition all canonical study entities")
    link_keys: set[tuple[str, str]] = set()
    for row in links:
        key = (str(row.get("study_id") or ""), str(row.get("publication_id") or ""))
        if key in link_keys:
            errors.append(f"Duplicate study-publication link: {key}")
        link_keys.add(key)
        if key[0] not in known_studies:
            errors.append(f"Link references unknown study: {key[0]}")
        if key[1] not in known_publications:
            errors.append(f"Link references unknown publication: {key[1]}")
    publication_type_by_id = {
        str(row["publication_id"]): str(row.get("publication_type") or "")
        for row in publications
    }
    publication_by_id = {
        str(row["publication_id"]): row for row in publications
    }
    file_by_publication_id = {
        str(row.get("publication_id") or ""): row for row in publication_files
    }
    if len(file_by_publication_id) != len(publication_files):
        errors.append("Duplicate publication_id values in publication_files.jsonl")
    local_file_keys = (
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
    for publication_id, file_row in file_by_publication_id.items():
        publication = publication_by_id.get(publication_id)
        if publication is None:
            errors.append(f"Publication file references unknown publication: {publication_id}")
            continue
        local_file = (publication.get("pdf") or {}).get("local_file")
        expected = {key: file_row.get(key) for key in local_file_keys}
        if local_file != expected:
            errors.append(f"Local PDF metadata disagrees with manifest: {publication_id}")
        relative_path = Path(str(file_row.get("relative_path") or ""))
        if relative_path.is_absolute() or ".." in relative_path.parts:
            errors.append(f"Publication file path is not portable: {publication_id}")
    for publication_id, publication in publication_by_id.items():
        local_file = (publication.get("pdf") or {}).get("local_file")
        if local_file is not None and publication_id not in file_by_publication_id:
            errors.append(f"Publication has unmanifested local PDF: {publication_id}")
    links_by_study: dict[str, set[str]] = {}
    selected_links_by_study: dict[str, set[str]] = {}
    vector_candidate_links_by_study: dict[str, set[str]] = {}
    for row in links:
        study_id = str(row["study_id"])
        publication_id = str(row["publication_id"])
        links_by_study.setdefault(study_id, set()).add(publication_id)
        if "vector" in set(row.get("scopes") or []):
            vector_candidate_links_by_study.setdefault(study_id, set()).add(
                publication_id
            )
        if "selected_evaluation" in set(row.get("scopes") or []):
            selected_links_by_study.setdefault(study_id, set()).add(publication_id)
    vector_store_links_by_study = {
        study_id: set(
            embeddable_publication_ids(publication_ids, publication_by_id)
        )
        for study_id, publication_ids in vector_candidate_links_by_study.items()
    }
    selected_usable_links_by_study = {
        study_id: set(
            embeddable_publication_ids(publication_ids, publication_by_id)
        )
        for study_id, publication_ids in selected_links_by_study.items()
    }
    vector_with_openalex_links_by_study = vector_store_links_by_study
    selected_with_openalex_links_by_study = selected_usable_links_by_study
    exported_selected_links_by_study = {
        study_id: publication_ids
        for study_id, publication_ids in selected_usable_links_by_study.items()
        if publication_ids
    }
    for row in studies:
        study_id = str(row["study_id"])
        expected = links_by_study.get(study_id, set())
        recorded = set(row.get("publication_ids") or [])
        if recorded != expected:
            errors.append(f"Canonical publication_ids disagree with links for {study_id}")
        if int(row.get("publication_count") or 0) != len(recorded):
            errors.append(f"Incorrect publication_count for {study_id}")
        type_counts = Counter(publication_type_by_id[value] for value in recorded)
        if int(row.get("pubmed_publication_count") or 0) != type_counts.get(
            "pubmed_article", 0
        ):
            errors.append(f"Incorrect PubMed publication count for {study_id}")
        if int(row.get("who_trialsearch_publication_count") or 0) != type_counts.get(
            "who_trial_registration", 0
        ):
            errors.append(f"Incorrect WHO publication count for {study_id}")
        expected_vector_store = vector_store_links_by_study.get(study_id, set())
        if set(row.get("vector_store_publication_ids") or []) != expected_vector_store:
            errors.append(f"Incorrect full-corpus publication IDs for {study_id}")
        if int(row.get("vector_store_publication_count") or 0) != len(
            expected_vector_store
        ):
            errors.append(f"Incorrect full-corpus publication count for {study_id}")
        if bool(row.get("has_multiple_publications")) != (
            len(expected_vector_store) > 1
        ):
            errors.append(f"Incorrect vector multi-publication flag for {study_id}")
        expected_selected = selected_links_by_study.get(study_id, set())
        if set(row.get("selected_evaluation_publication_ids") or []) != expected_selected:
            errors.append(f"Incorrect selected candidate publication IDs for {study_id}")
        expected_usable = selected_usable_links_by_study.get(study_id, set())
        if set(
            row.get("selected_evaluation_usable_publication_ids") or []
        ) != expected_usable:
            errors.append(f"Incorrect selected usable publication IDs for {study_id}")
        if int(row.get("selected_evaluation_usable_publication_count") or 0) != len(
            expected_usable
        ):
            errors.append(f"Incorrect selected usable publication count for {study_id}")
        if bool(row.get("evaluation_eligible")) != bool(expected_usable):
            errors.append(f"Incorrect evaluation_eligible for {study_id}")
        if bool(row.get("selected_evaluation_eligible")) != bool(expected_usable):
            errors.append(f"Incorrect selected_evaluation_eligible for {study_id}")
        if bool(row.get("selected_evaluation_has_multiple_publications")) != (
            len(expected_usable) > 1
        ):
            errors.append(
                f"Incorrect selected multi-publication flag for {study_id}"
            )
        expected_vector_with_openalex = vector_with_openalex_links_by_study.get(
            study_id, set()
        )
        if set(
            row.get("vector_store_with_openalex_publication_ids") or []
        ) != expected_vector_with_openalex:
            errors.append(
                f"Incorrect OpenAlex vector publication IDs for {study_id}"
            )
        expected_selected_with_openalex = (
            selected_with_openalex_links_by_study.get(study_id, set())
        )
        if set(
            row.get("selected_evaluation_with_openalex_publication_ids") or []
        ) != expected_selected_with_openalex:
            errors.append(
                f"Incorrect OpenAlex selected publication IDs for {study_id}"
            )
    vector_dataset_study_ids: set[str] = set()
    for row in read_jsonl(vector_path):
        study_id = str(row["study_id"])
        vector_dataset_study_ids.add(study_id)
        expected = vector_store_links_by_study.get(study_id, set())
        if set(row.get("publication_ids") or []) != expected:
            errors.append(f"Full retrieval corpus links disagree for {study_id}")
        if any(
            not is_usable_vector_publication(publication_by_id[value])
            for value in row.get("publication_ids") or []
        ):
            errors.append(
                f"Full retrieval corpus contains an ineligible publication for {study_id}"
            )
    expected_vector_study_ids = {
        study_id
        for study_id, publication_ids in vector_store_links_by_study.items()
        if publication_ids
    }
    if vector_dataset_study_ids != expected_vector_study_ids:
        errors.append(
            "Full retrieval corpus does not contain exactly the eligible studies"
        )
    selected_dataset_study_ids: set[str] = set()
    for row in read_jsonl(selected_path):
        study_id = str(row["study_id"])
        selected_dataset_study_ids.add(study_id)
        publication_count = int(row.get("publication_count") or 0)
        recorded = set(row.get("publication_ids") or [])
        if recorded != exported_selected_links_by_study.get(study_id, set()):
            errors.append(f"MeSH evaluation corpus links disagree for {study_id}")
        if publication_count != len(recorded):
            errors.append(f"Incorrect selected publication_count for {study_id}")
        if bool(row.get("evaluation_eligible")) != (publication_count > 0):
            errors.append(
                f"Incorrect evaluation_eligible for study {row.get('study_id')}"
            )
        if bool(row.get("has_multiple_publications")) != (publication_count > 1):
            errors.append(
                f"Incorrect multi-publication flag for study {row.get('study_id')}"
            )
    if selected_dataset_study_ids != set(exported_selected_links_by_study):
        errors.append(
            "MeSH evaluation corpus does not contain exactly the eligible studies"
        )

    def validate_version_dataset(
        path: Path,
        expected_by_study: dict[str, set[str]],
        label: str,
    ) -> None:
        exported_study_ids: set[str] = set()
        expected_nonempty = {
            study_id
            for study_id, publication_ids in expected_by_study.items()
            if publication_ids
        }
        for dataset_row in read_jsonl(path):
            study_id = str(dataset_row["study_id"])
            exported_study_ids.add(study_id)
            recorded = set(dataset_row.get("publication_ids") or [])
            expected = expected_by_study.get(study_id, set())
            if recorded != expected:
                errors.append(f"{label} links disagree for {study_id}")
            if int(dataset_row.get("publication_count") or 0) != len(recorded):
                errors.append(f"{label} publication count disagrees for {study_id}")
            if bool(dataset_row.get("has_multiple_publications")) != (
                len(recorded) > 1
            ):
                errors.append(f"{label} multi-publication flag disagrees for {study_id}")
        if exported_study_ids != expected_nonempty:
            errors.append(f"{label} does not contain exactly the eligible studies")

    if vector_without_openalex_path.read_bytes() != vector_path.read_bytes():
        errors.append("Vector compatibility alias differs from canonical dataset")
    if selected_without_openalex_path.read_bytes() != selected_path.read_bytes():
        errors.append("Selected compatibility alias differs from canonical dataset")
    if vector_with_openalex_path.read_bytes() != vector_path.read_bytes():
        errors.append("Deprecated OpenAlex vector alias differs from canonical dataset")
    if selected_with_openalex_path.read_bytes() != selected_path.read_bytes():
        errors.append("Deprecated OpenAlex selected alias differs from canonical dataset")
    for publication in publications:
        publication_type = publication.get("publication_type")
        publication_id = str(publication.get("publication_id") or "")
        if publication_type == "pubmed_article" and not publication_id.startswith("pmid:"):
            errors.append(f"Invalid PubMed publication ID: {publication_id}")
        if publication_type == "pubmed_article":
            pdf = publication.get("pdf")
            if not isinstance(pdf, dict) or not isinstance(
                pdf.get("has_pdf_available"), bool
            ):
                errors.append(
                    f"PubMed publication lacks computed PDF availability: {publication_id}"
                )
            elif (
                pdf.get("inclusion_basis")
                != "computed_openalex_pdf_availability_annotation"
            ):
                errors.append(
                    f"PubMed publication has an invalid PDF inclusion basis: {publication_id}"
                )
            elif pdf.get("has_pdf_available") and not pdf.get(
                "availability_evidence"
            ):
                errors.append(
                    f"PubMed publication lacks PDF availability evidence: {publication_id}"
                )
        if publication_type == "who_trial_registration" and not publication_id.startswith(
            "who_trialsearch:"
        ):
            errors.append(f"Invalid WHO publication ID: {publication_id}")
        if publication_type not in {"pubmed_article", "who_trial_registration"}:
            errors.append(f"Unknown publication_type for {publication_id}: {publication_type}")
        if not is_embeddable_publication(publication):
            errors.append(f"Canonical publication is not embeddable: {publication_id}")
    linked_publications = {publication_id for _, publication_id in link_keys}
    if linked_publications != known_publications:
        errors.append("Canonical publications are not exactly the linked publications")
    publication_type_by_id = {
        str(row["publication_id"]): str(row["publication_type"])
        for row in publications
    }
    who_counts_by_study: Counter[str] = Counter(
        study_id
        for study_id, publication_id in link_keys
        if publication_type_by_id.get(publication_id)
        == "who_trial_registration"
    )
    studies_with_multiple_who = sorted(
        study_id for study_id, count in who_counts_by_study.items() if count > 1
    )
    if studies_with_multiple_who:
        errors.append(
            "Studies have multiple WHO TrialSearch publications despite the "
            f"strict association policy: {studies_with_multiple_who[:5]}"
        )
    return errors


def validate_pdf_store_outputs(config: PipelineConfig, *, full: bool) -> list[str]:
    try:
        validate_pdf_store(config)
        verify_publication_file_manifest(config, full=full)
        load_all_publication_file_manifests(config, verify_files=full)
    except (OSError, ValueError, RuntimeError) as exc:
        return [f"PDF store validation failed: {exc}"]
    return []
