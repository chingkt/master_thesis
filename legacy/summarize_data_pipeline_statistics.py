from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator


DEFAULT_BATCH_SUMMARY = Path(".cache/cochrane_study_json_data/_batch_summary.json")
DEFAULT_PMID_SUMMARY = Path(".cache/cochrane_pmid_dataset/summary.json")
DEFAULT_PMID_RECORDS = Path(".cache/cochrane_pmid_dataset/pmid_records_by_pmid.jsonl")
DEFAULT_OPENALEX_WORKS = Path(".cache/openalex_oa_status/openalex_works_by_pmid.jsonl")
DEFAULT_SELECTED_RECORDS = Path(
    ".cache/cochrane_pubmed_selected_pdf_available_analysis/"
    "selected_pdf_available_records.jsonl"
)
DEFAULT_PDF_INCLUDED_DATASET = Path(
    ".cache/cochrane_llm_dataset/pdf_available_included_studies_dataset.json"
)
DEFAULT_FINAL_DATASET = Path(
    ".cache/cochrane_llm_dataset/"
    "selected_pdf_available_category_year_included_studies_dataset.json"
)
DEFAULT_CANDIDATES = Path(
    ".cache/trial_registration_candidates/study_trial_registration_candidates.jsonl"
)
DEFAULT_LOOKUP_RESULTS = Path(
    ".cache/trial_registration_lookup/trialsearch_lookup_results.jsonl"
)
DEFAULT_HTML_MANIFEST = Path(".cache/trial_registration_lookup/html/manifest.jsonl")
DEFAULT_HTML_SUMMARY = Path(".cache/trial_registration_lookup/html/summary.json")
DEFAULT_OUTPUT_DIR = Path(".cache/data_pipeline_statistics")


CATEGORY_LABELS = {
    "cancer": "Cancer / neoplasms",
    "cardiovascular_diseases": "Cardiovascular diseases",
    "infections": "Infections",
    "mental_disorders_f03": "Mental disorders (F03)",
}


class StudyPublicationStats:
    def __init__(self) -> None:
        self.study_to_pmids: dict[str, set[str]] = defaultdict(set)
        self.unique_pmids: set[str] = set()
        self.publication_occurrence_count = 0

    def add_occurrences(
        self,
        pmid: str,
        occurrences: Iterable[dict[str, Any]],
        include_occurrence: Callable[[dict[str, Any]], bool] | None = None,
    ) -> None:
        added_pmid = False
        for occurrence in occurrences:
            if include_occurrence is not None and not include_occurrence(occurrence):
                continue
            self.publication_occurrence_count += 1
            self.study_to_pmids[occurrence_study_id(occurrence)].add(pmid)
            added_pmid = True
        if added_pmid:
            self.unique_pmids.add(pmid)

    def as_summary(self) -> dict[str, Any]:
        distribution = Counter(len(pmids) for pmids in self.study_to_pmids.values())
        return {
            "study_count": len(self.study_to_pmids),
            "unique_pmid_count": len(self.unique_pmids),
            "publication_occurrence_count": self.publication_occurrence_count,
            "studies_with_more_than_one_publication": sum(
                count for publication_count, count in distribution.items()
                if publication_count > 1
            ),
            "study_publication_count_distribution": {
                str(publication_count): count
                for publication_count, count in sorted(distribution.items())
            },
        }


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def occurrence_study_id(occurrence: dict[str, Any]) -> str:
    return "::".join(
        [
            str(occurrence.get("source_file") or ""),
            str(occurrence.get("source_section") or ""),
            str(occurrence.get("review_doi") or ""),
            str(occurrence.get("study_index") or ""),
            str(
                occurrence.get("study_canonical_key")
                or occurrence.get("study_short_name")
                or ""
            ),
        ]
    )


def load_openalex_pdf_pmids(path: Path) -> set[str]:
    return {
        str(row["pmid"])
        for row in read_jsonl(path)
        if row.get("has_pdf_available") and row.get("pmid")
    }


def load_selected_pmid_sets(path: Path) -> tuple[set[str], set[str]]:
    selected_all = set()
    selected_valid_year = set()
    for row in read_jsonl(path):
        pmid = str(row["pmid"])
        selected_all.add(pmid)
        if row.get("valid_year"):
            selected_valid_year.add(pmid)
    return selected_all, selected_valid_year


def summarize_pmid_records(
    pmid_records_path: Path,
    openalex_pdf_pmids: set[str],
    selected_all_pmids: set[str],
    selected_valid_year_pmids: set[str],
) -> dict[str, dict[str, Any]]:
    stats = {
        "pmid_any": StudyPublicationStats(),
        "pmid_included": StudyPublicationStats(),
        "pmid_excluded": StudyPublicationStats(),
        "openalex_pdf_any": StudyPublicationStats(),
        "openalex_pdf_included": StudyPublicationStats(),
        "selected_pdf_categories_any_year_any_membership": StudyPublicationStats(),
        "selected_pdf_categories_any_year_included": StudyPublicationStats(),
        "selected_pdf_categories_valid_year_any_membership": StudyPublicationStats(),
        "selected_pdf_categories_valid_year_included": StudyPublicationStats(),
    }

    for row in read_jsonl(pmid_records_path):
        pmid = str(row["pmid"])
        occurrences = row.get("occurrences") or []
        stats["pmid_any"].add_occurrences(pmid, occurrences)
        stats["pmid_included"].add_occurrences(
            pmid, occurrences, lambda occurrence: bool(occurrence.get("included_in_review"))
        )
        stats["pmid_excluded"].add_occurrences(
            pmid,
            occurrences,
            lambda occurrence: not bool(occurrence.get("included_in_review")),
        )

        if pmid in openalex_pdf_pmids:
            stats["openalex_pdf_any"].add_occurrences(pmid, occurrences)
            stats["openalex_pdf_included"].add_occurrences(
                pmid,
                occurrences,
                lambda occurrence: bool(occurrence.get("included_in_review")),
            )

        if pmid in selected_all_pmids:
            stats["selected_pdf_categories_any_year_any_membership"].add_occurrences(
                pmid, occurrences
            )
            stats["selected_pdf_categories_any_year_included"].add_occurrences(
                pmid,
                occurrences,
                lambda occurrence: bool(occurrence.get("included_in_review")),
            )

        if pmid in selected_valid_year_pmids:
            stats["selected_pdf_categories_valid_year_any_membership"].add_occurrences(
                pmid, occurrences
            )
            stats["selected_pdf_categories_valid_year_included"].add_occurrences(
                pmid,
                occurrences,
                lambda occurrence: bool(occurrence.get("included_in_review")),
            )

    return {name: stat.as_summary() for name, stat in stats.items()}


def summarize_dataset_records(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    records = payload.get("records") or []
    study_to_pmids: dict[str, set[str]] = defaultdict(set)
    study_to_categories: dict[str, set[str]] = defaultdict(set)
    membership_rows = 0
    unique_pmids = set()
    for record in records:
        pmid = str(record["publication"]["pmid"])
        unique_pmids.add(pmid)
        category_ids = set(record.get("stratification", {}).get("category_ids") or [])
        for membership in record["ground_truth"].get("cochrane_study_memberships") or []:
            study_id = membership["study_id"]
            study_to_pmids[study_id].add(pmid)
            study_to_categories[study_id].update(category_ids)
            membership_rows += 1

    distribution = Counter(len(pmids) for pmids in study_to_pmids.values())
    multi_publication_studies = {
        study_id for study_id, pmids in study_to_pmids.items() if len(pmids) > 1
    }
    return {
        "dataset_name": payload.get("metadata", {}).get("dataset_name"),
        "record_count": len(records),
        "unique_pmid_count": len(unique_pmids),
        "ground_truth_membership_rows": membership_rows,
        "study_count": len(study_to_pmids),
        "studies_with_more_than_one_publication": len(multi_publication_studies),
        "study_publication_count_distribution": {
            str(publication_count): count
            for publication_count, count in sorted(distribution.items())
        },
        "study_to_pmids": study_to_pmids,
        "study_to_categories": study_to_categories,
        "multi_publication_study_ids": multi_publication_studies,
        "summary_from_file": payload.get("summary") or {},
    }


def load_candidate_sets(path: Path) -> dict[str, Any]:
    all_candidates = set()
    good_fit_single = set()
    already_multi = set()
    trial_registration_ids = set()
    candidate_reason_counts = Counter()
    registry_counts = Counter()
    for row in read_jsonl(path):
        study_id = row["study_id"]
        all_candidates.add(study_id)
        trial_registration_ids.update(row.get("trial_registration_ids") or [])
        candidate_reason = row["candidate_reason"]
        candidate_reason_counts[candidate_reason] += 1
        registry_counts.update(row.get("registries") or [])
        if candidate_reason == "single_final_publication_with_trial_registration_id":
            good_fit_single.add(study_id)
        if candidate_reason == "already_multi_publication_in_final_dataset":
            already_multi.add(study_id)

    return {
        "all_candidate_study_ids": all_candidates,
        "good_fit_single_study_ids": good_fit_single,
        "already_multi_study_ids": already_multi,
        "trial_registration_ids": trial_registration_ids,
        "candidate_reason_counts": dict(sorted(candidate_reason_counts.items())),
        "registry_counts": dict(sorted(registry_counts.items())),
    }


def load_lookup_sets(path: Path) -> dict[str, Any]:
    requested_trial_ids = set()
    strict_trial_ids = set()
    requested_study_ids = set()
    strict_study_ids = set()
    requested_good_fit_study_ids = set()
    strict_good_fit_study_ids = set()
    status_counts = Counter()

    for row in read_jsonl(path):
        status_counts[str(row.get("http_status"))] += 1
        if row.get("worked_by_requested_contains_id_check"):
            requested_trial_ids.add(row["trial_registration_id"])
            requested_study_ids.update(row.get("study_ids") or [])
            requested_good_fit_study_ids.update(row.get("good_fit_study_ids") or [])
        if row.get("worked_by_strict_trial_page_check"):
            strict_trial_ids.add(row["trial_registration_id"])
            strict_study_ids.update(row.get("study_ids") or [])
            strict_good_fit_study_ids.update(row.get("good_fit_study_ids") or [])

    return {
        "http_status_counts": dict(sorted(status_counts.items())),
        "requested_trial_ids": requested_trial_ids,
        "strict_trial_ids": strict_trial_ids,
        "requested_study_ids": requested_study_ids,
        "strict_study_ids": strict_study_ids,
        "requested_good_fit_study_ids": requested_good_fit_study_ids,
        "strict_good_fit_study_ids": strict_good_fit_study_ids,
    }


def load_html_manifest_sets(path: Path) -> dict[str, Any]:
    stored_trial_ids = set()
    strict_trial_ids = set()
    stored_study_ids = set()
    strict_study_ids = set()
    stored_good_fit_study_ids = set()
    strict_good_fit_study_ids = set()
    stored_trial_ids_by_study: dict[str, set[str]] = defaultdict(set)
    strict_trial_ids_by_study: dict[str, set[str]] = defaultdict(set)
    stored_good_fit_trial_ids_by_study: dict[str, set[str]] = defaultdict(set)
    strict_good_fit_trial_ids_by_study: dict[str, set[str]] = defaultdict(set)
    registry_counts = Counter()

    for row in read_jsonl(path):
        if not row.get("stored") or not row.get("contains_original_id"):
            continue
        trial_id = row["trial_registration_id"]
        study_ids = row.get("study_ids") or []
        good_fit_study_ids = row.get("good_fit_study_ids") or []
        stored_trial_ids.add(trial_id)
        stored_study_ids.update(study_ids)
        stored_good_fit_study_ids.update(good_fit_study_ids)
        for study_id in study_ids:
            stored_trial_ids_by_study[study_id].add(trial_id)
        for study_id in good_fit_study_ids:
            stored_good_fit_trial_ids_by_study[study_id].add(trial_id)
        registry_counts.update(row.get("registries") or [])
        if row.get("source_lookup_strict_trial_page"):
            strict_trial_ids.add(trial_id)
            strict_study_ids.update(study_ids)
            strict_good_fit_study_ids.update(good_fit_study_ids)
            for study_id in study_ids:
                strict_trial_ids_by_study[study_id].add(trial_id)
            for study_id in good_fit_study_ids:
                strict_good_fit_trial_ids_by_study[study_id].add(trial_id)

    return {
        "stored_trial_ids": stored_trial_ids,
        "strict_trial_ids": strict_trial_ids,
        "stored_study_ids": stored_study_ids,
        "strict_study_ids": strict_study_ids,
        "stored_good_fit_study_ids": stored_good_fit_study_ids,
        "strict_good_fit_study_ids": strict_good_fit_study_ids,
        "stored_trial_ids_by_study": stored_trial_ids_by_study,
        "strict_trial_ids_by_study": strict_trial_ids_by_study,
        "stored_good_fit_trial_ids_by_study": stored_good_fit_trial_ids_by_study,
        "strict_good_fit_trial_ids_by_study": strict_good_fit_trial_ids_by_study,
        "registry_counts": dict(sorted(registry_counts.items())),
    }


def summarize_evaluation_publications(
    study_ids: set[str],
    study_to_pmids: dict[str, set[str]],
    study_to_trial_ids: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    study_to_trial_ids = study_to_trial_ids or {}
    unique_pmids = set()
    unique_trial_ids = set()
    pmid_pair_count = 0
    html_pair_count = 0
    publication_count_distribution = Counter()

    for study_id in study_ids:
        pmids = study_to_pmids.get(study_id, set())
        trial_ids = study_to_trial_ids.get(study_id, set())
        unique_pmids.update(pmids)
        unique_trial_ids.update(trial_ids)
        pmid_pair_count += len(pmids)
        html_pair_count += len(trial_ids)
        publication_count_distribution[len(pmids) + len(trial_ids)] += 1

    return {
        "study_count": len(study_ids),
        "pmid_study_publication_pair_count": pmid_pair_count,
        "trialsearch_html_study_publication_pair_count": html_pair_count,
        "evaluation_study_publication_link_count": (
            pmid_pair_count + html_pair_count
        ),
        "unique_pmid_count": len(unique_pmids),
        "unique_trialsearch_html_id_count": len(unique_trial_ids),
        "unique_publication_count": len(unique_pmids) + len(unique_trial_ids),
        "publication_count_distribution_by_study": {
            str(publication_count): count
            for publication_count, count in sorted(publication_count_distribution.items())
        },
    }


def add_stage(
    rows: list[dict[str, Any]],
    stage_id: str,
    stage_name: str,
    study_count: int | None = None,
    unique_pmid_count: int | None = None,
    publication_occurrence_count: int | None = None,
    publication_record_count: int | None = None,
    trial_registration_id_count: int | None = None,
    html_file_count: int | None = None,
    pmid_study_publication_pair_count: int | None = None,
    trialsearch_html_study_publication_pair_count: int | None = None,
    evaluation_study_publication_link_count: int | None = None,
    unique_publication_count: int | None = None,
    unique_trialsearch_html_id_count: int | None = None,
    studies_with_more_than_one_publication: int | None = None,
    study_publication_count_distribution: dict[str, int] | None = None,
    retention_base_study_count: int | None = None,
    study_count_reference: str | None = None,
    compute_retention_from_previous: bool = True,
    note: str = "",
) -> None:
    previous_study_count = retention_base_study_count
    reference_label = study_count_reference
    if previous_study_count is None and compute_retention_from_previous:
        for previous in reversed(rows):
            if previous.get("study_count") is not None:
                previous_study_count = previous["study_count"]
                reference_label = f"step {previous['step']}: {previous['stage_id']}"
                break

    percent_of_reference = None
    if study_count is not None and previous_study_count:
        percent_of_reference = round(study_count / previous_study_count * 100, 2)

    rows.append(
        {
            "step": len(rows) + 1,
            "stage_id": stage_id,
            "stage_name": stage_name,
            "study_count": study_count,
            "unique_pmid_count": unique_pmid_count,
            "publication_occurrence_count": publication_occurrence_count,
            "publication_record_count": publication_record_count,
            "trial_registration_id_count": trial_registration_id_count,
            "html_file_count": html_file_count,
            "pmid_study_publication_pair_count": pmid_study_publication_pair_count,
            "trialsearch_html_study_publication_pair_count": (
                trialsearch_html_study_publication_pair_count
            ),
            "evaluation_study_publication_link_count": (
                evaluation_study_publication_link_count
            ),
            "unique_publication_count": unique_publication_count,
            "unique_trialsearch_html_id_count": unique_trialsearch_html_id_count,
            "studies_with_more_than_one_publication": (
                studies_with_more_than_one_publication
            ),
            "study_publication_count_distribution": study_publication_count_distribution,
            "study_count_reference": reference_label,
            "study_count_percent_of_reference": percent_of_reference,
            "note": note,
        }
    )


def build_summary(args: argparse.Namespace) -> dict[str, Any]:
    started_at = time.monotonic()

    batch_summary = read_json(args.batch_summary)
    pmid_summary = read_json(args.pmid_summary)
    html_summary = read_json(args.html_summary)

    openalex_pdf_pmids = load_openalex_pdf_pmids(args.openalex_works)
    selected_all_pmids, selected_valid_year_pmids = load_selected_pmid_sets(
        args.selected_records
    )
    pmid_pipeline_stats = summarize_pmid_records(
        args.pmid_records,
        openalex_pdf_pmids,
        selected_all_pmids,
        selected_valid_year_pmids,
    )

    pdf_included_dataset = summarize_dataset_records(args.pdf_included_dataset)
    final_dataset = summarize_dataset_records(args.final_dataset)
    candidates = load_candidate_sets(args.candidates)
    lookup_sets = load_lookup_sets(args.lookup_results)
    html_sets = load_html_manifest_sets(args.html_manifest)

    existing_multi_studies = final_dataset["multi_publication_study_ids"]
    stored_good_fit_studies = html_sets["stored_good_fit_study_ids"]
    strict_good_fit_studies = html_sets["strict_good_fit_study_ids"]
    final_eval_stored_studies = existing_multi_studies | stored_good_fit_studies
    final_eval_strict_studies = existing_multi_studies | strict_good_fit_studies
    existing_multi_publications = summarize_evaluation_publications(
        existing_multi_studies,
        final_dataset["study_to_pmids"],
    )
    final_eval_stored_publications = summarize_evaluation_publications(
        final_eval_stored_studies,
        final_dataset["study_to_pmids"],
        html_sets["stored_trial_ids_by_study"],
    )
    final_eval_strict_publications = summarize_evaluation_publications(
        final_eval_strict_studies,
        final_dataset["study_to_pmids"],
        html_sets["strict_trial_ids_by_study"],
    )

    pipeline_rows: list[dict[str, Any]] = []
    add_stage(
        pipeline_rows,
        "cochrane_parsed_source",
        "Parsed Cochrane study entities",
        study_count=batch_summary["total_studies"],
        publication_record_count=batch_summary["total_publications"],
        note=(
            "Raw parsed Cochrane included/excluded study entities from "
            f"{batch_summary['succeeded']} succeeded review JSON files."
        ),
    )
    add_stage(
        pipeline_rows,
        "pmid_extracted_any_section",
        "Study entities with at least one PMID",
        **pmid_pipeline_stats["pmid_any"],
        note="Deduplicated by reconstructed Cochrane study_id; sections include included and excluded studies.",
    )
    add_stage(
        pipeline_rows,
        "pmid_extracted_included_studies",
        "Included-study entities with at least one PMID",
        **pmid_pipeline_stats["pmid_included"],
        note="Only occurrences where included_in_review is true.",
    )
    add_stage(
        pipeline_rows,
        "openalex_pdf_available_included_studies",
        "Included-study entities with an OpenAlex PDF-available PMID",
        **pmid_pipeline_stats["openalex_pdf_included"],
        note=(
            "OpenAlex has_pdf_available=true; no selected MeSH category filter. "
            "This should align with pdf_available_included_studies_dataset.json."
        ),
    )
    add_stage(
        pipeline_rows,
        "selected_categories_pdf_available_any_membership",
        "Selected-category PDF-available records with valid year",
        unique_pmid_count=pmid_pipeline_stats[
            "selected_pdf_categories_valid_year_any_membership"
        ]["unique_pmid_count"],
        publication_occurrence_count=pmid_pipeline_stats[
            "selected_pdf_categories_valid_year_any_membership"
        ]["publication_occurrence_count"],
        compute_retention_from_previous=False,
        note="Selected MeSH categories, OpenAlex PDF available, valid publication year; included and excluded memberships.",
    )
    add_stage(
        pipeline_rows,
        "selected_categories_pdf_available_included_studies",
        "Final selected-category included-study dataset",
        study_count=final_dataset["study_count"],
        unique_pmid_count=final_dataset["unique_pmid_count"],
        publication_occurrence_count=final_dataset["ground_truth_membership_rows"],
        studies_with_more_than_one_publication=final_dataset[
            "studies_with_more_than_one_publication"
        ],
        note="Final LLM dataset before TrialSearch augmentation.",
    )
    add_stage(
        pipeline_rows,
        "existing_multi_publication_final_studies",
        "Evaluation-ready studies before TrialSearch",
        study_count=len(existing_multi_studies),
        unique_pmid_count=existing_multi_publications["unique_pmid_count"],
        pmid_study_publication_pair_count=existing_multi_publications[
            "pmid_study_publication_pair_count"
        ],
        evaluation_study_publication_link_count=existing_multi_publications[
            "evaluation_study_publication_link_count"
        ],
        unique_publication_count=existing_multi_publications[
            "unique_publication_count"
        ],
        studies_with_more_than_one_publication=len(existing_multi_studies),
        note="Final studies with more than one selected PDF/PMID publication.",
    )
    add_stage(
        pipeline_rows,
        "trial_registration_id_candidates",
        "Final studies with accepted trial registration IDs",
        study_count=len(candidates["all_candidate_study_ids"]),
        trial_registration_id_count=len(candidates["trial_registration_ids"]),
        retention_base_study_count=final_dataset["study_count"],
        study_count_reference="final selected-category included-study dataset",
        note=(
            "Accepted IDs extracted from final-dataset source study entities. "
            f"Good-fit single-publication studies: {len(candidates['good_fit_single_study_ids'])}."
        ),
    )
    add_stage(
        pipeline_rows,
        "trialsearch_html_stored_all_candidates",
        "Stored WHO TrialSearch HTML pages",
        study_count=len(html_sets["stored_study_ids"]),
        trial_registration_id_count=len(html_sets["stored_trial_ids"]),
        html_file_count=html_summary["counts"]["stored_html_files"],
        trialsearch_html_study_publication_pair_count=sum(
            len(trial_ids)
            for trial_ids in html_sets["stored_trial_ids_by_study"].values()
        ),
        unique_trialsearch_html_id_count=len(html_sets["stored_trial_ids"]),
        note=(
            "Stored HTML rows whose fetched page contains the original requested ID. "
            f"Good-fit single-publication studies promoted by stored HTML: {len(stored_good_fit_studies)}."
        ),
    )
    add_stage(
        pipeline_rows,
        "final_evaluation_after_trialsearch_html",
        "Final evaluation-ready studies after TrialSearch augmentation",
        study_count=len(final_eval_stored_studies),
        unique_pmid_count=final_eval_stored_publications["unique_pmid_count"],
        pmid_study_publication_pair_count=final_eval_stored_publications[
            "pmid_study_publication_pair_count"
        ],
        trialsearch_html_study_publication_pair_count=final_eval_stored_publications[
            "trialsearch_html_study_publication_pair_count"
        ],
        evaluation_study_publication_link_count=final_eval_stored_publications[
            "evaluation_study_publication_link_count"
        ],
        unique_publication_count=final_eval_stored_publications[
            "unique_publication_count"
        ],
        unique_trialsearch_html_id_count=final_eval_stored_publications[
            "unique_trialsearch_html_id_count"
        ],
        studies_with_more_than_one_publication=len(final_eval_stored_studies),
        retention_base_study_count=final_dataset["study_count"],
        study_count_reference="final selected-category included-study dataset",
        note=(
            "Deduplicated union of existing multi-publication final studies and "
            "single-publication final studies with a stored TrialSearch HTML page."
        ),
    )

    category_rows: list[dict[str, Any]] = []
    all_final_studies = set(final_dataset["study_to_pmids"])
    for category_id in sorted(CATEGORY_LABELS):
        category_studies = {
            study_id
            for study_id, categories in final_dataset["study_to_categories"].items()
            if category_id in categories
        }
        existing_category = existing_multi_studies & category_studies
        stored_good_fit_category = stored_good_fit_studies & category_studies
        strict_good_fit_category = strict_good_fit_studies & category_studies
        final_stored_category = final_eval_stored_studies & category_studies
        final_strict_category = final_eval_strict_studies & category_studies
        existing_category_publications = summarize_evaluation_publications(
            existing_category,
            final_dataset["study_to_pmids"],
        )
        final_stored_category_publications = summarize_evaluation_publications(
            final_stored_category,
            final_dataset["study_to_pmids"],
            html_sets["stored_trial_ids_by_study"],
        )
        final_strict_category_publications = summarize_evaluation_publications(
            final_strict_category,
            final_dataset["study_to_pmids"],
            html_sets["strict_trial_ids_by_study"],
        )
        all_stored_category_publications = summarize_evaluation_publications(
            category_studies,
            final_dataset["study_to_pmids"],
            html_sets["stored_trial_ids_by_study"],
        )
        all_strict_category_publications = summarize_evaluation_publications(
            category_studies,
            final_dataset["study_to_pmids"],
            html_sets["strict_trial_ids_by_study"],
        )
        stored_more_than_one_link_category = {
            study_id
            for study_id in category_studies
            if (
                len(final_dataset["study_to_pmids"].get(study_id, set()))
                + len(html_sets["stored_trial_ids_by_study"].get(study_id, set()))
            )
            > 1
        }
        strict_more_than_one_link_category = {
            study_id
            for study_id in category_studies
            if (
                len(final_dataset["study_to_pmids"].get(study_id, set()))
                + len(html_sets["strict_trial_ids_by_study"].get(study_id, set()))
            )
            > 1
        }
        stored_one_link_category = {
            study_id
            for study_id in category_studies
            if (
                len(final_dataset["study_to_pmids"].get(study_id, set()))
                + len(html_sets["stored_trial_ids_by_study"].get(study_id, set()))
            )
            == 1
        }
        strict_one_link_category = {
            study_id
            for study_id in category_studies
            if (
                len(final_dataset["study_to_pmids"].get(study_id, set()))
                + len(html_sets["strict_trial_ids_by_study"].get(study_id, set()))
            )
            == 1
        }
        category_rows.append(
            {
                "category_id": category_id,
                "category_name": CATEGORY_LABELS[category_id],
                "final_dataset_study_count": len(category_studies),
                "existing_multi_publication_study_count": len(existing_category),
                "existing_multi_study_publication_link_count": (
                    existing_category_publications[
                        "evaluation_study_publication_link_count"
                    ]
                ),
                "stored_html_promoted_single_publication_study_count": len(
                    stored_good_fit_category
                ),
                "final_evaluation_study_count_with_stored_html": len(
                    final_stored_category
                ),
                "studies_with_more_than_one_link_with_stored_html": len(
                    stored_more_than_one_link_category
                ),
                "studies_with_one_link_with_stored_html": len(stored_one_link_category),
                "final_evaluation_study_publication_link_count_with_stored_html": (
                    final_stored_category_publications[
                        "evaluation_study_publication_link_count"
                    ]
                ),
                "all_selected_study_publication_link_count_with_stored_html": (
                    all_stored_category_publications[
                        "evaluation_study_publication_link_count"
                    ]
                ),
                "unique_publication_count_with_stored_html": (
                    all_stored_category_publications["unique_publication_count"]
                ),
                "strict_trial_page_promoted_single_publication_study_count": len(
                    strict_good_fit_category
                ),
                "final_evaluation_study_count_with_strict_trial_pages": len(
                    final_strict_category
                ),
                "studies_with_more_than_one_link_with_strict_trial_pages": len(
                    strict_more_than_one_link_category
                ),
                "studies_with_one_link_with_strict_trial_pages": len(
                    strict_one_link_category
                ),
                "final_evaluation_study_publication_link_count_with_strict_trial_pages": (
                    final_strict_category_publications[
                        "evaluation_study_publication_link_count"
                    ]
                ),
                "all_selected_study_publication_link_count_with_strict_trial_pages": (
                    all_strict_category_publications[
                        "evaluation_study_publication_link_count"
                    ]
                ),
                "unique_publication_count_with_strict_trial_pages": (
                    all_strict_category_publications["unique_publication_count"]
                ),
            }
        )

    details = {
        "source_counts": {
            "batch_summary": {
                "total_studies": batch_summary["total_studies"],
                "total_publications": batch_summary["total_publications"],
                "succeeded_review_json_files": batch_summary["succeeded"],
                "processed_review_json_files": batch_summary["processed"],
            },
            "pmid_summary_counts": pmid_summary.get("counts", {}),
        },
        "pmid_pipeline_stats": pmid_pipeline_stats,
        "dataset_cross_checks": {
            "pdf_available_included_dataset": {
                key: value
                for key, value in pdf_included_dataset.items()
                if key
                not in {
                    "study_to_pmids",
                    "study_to_categories",
                    "multi_publication_study_ids",
                }
            },
            "final_selected_included_dataset": {
                key: value
                for key, value in final_dataset.items()
                if key
                not in {
                    "study_to_pmids",
                    "study_to_categories",
                    "multi_publication_study_ids",
                }
            },
        },
        "trial_registration": {
            "candidate_reason_counts": candidates["candidate_reason_counts"],
            "candidate_registry_counts": candidates["registry_counts"],
            "candidate_study_count": len(candidates["all_candidate_study_ids"]),
            "candidate_trial_registration_id_count": len(
                candidates["trial_registration_ids"]
            ),
            "good_fit_single_publication_study_count": len(
                candidates["good_fit_single_study_ids"]
            ),
            "lookup_requested_contains_id": {
                "trial_registration_id_count": len(lookup_sets["requested_trial_ids"]),
                "study_count": len(lookup_sets["requested_study_ids"]),
                "good_fit_single_publication_study_count": len(
                    lookup_sets["requested_good_fit_study_ids"]
                ),
            },
            "lookup_strict_trial_page": {
                "trial_registration_id_count": len(lookup_sets["strict_trial_ids"]),
                "study_count": len(lookup_sets["strict_study_ids"]),
                "good_fit_single_publication_study_count": len(
                    lookup_sets["strict_good_fit_study_ids"]
                ),
            },
            "stored_html_contains_id": {
                "trial_registration_id_count": len(html_sets["stored_trial_ids"]),
                "study_count": len(html_sets["stored_study_ids"]),
                "good_fit_single_publication_study_count": len(
                    html_sets["stored_good_fit_study_ids"]
                ),
                "registry_counts": html_sets["registry_counts"],
            },
            "stored_html_strict_trial_page": {
                "trial_registration_id_count": len(html_sets["strict_trial_ids"]),
                "study_count": len(html_sets["strict_study_ids"]),
                "good_fit_single_publication_study_count": len(
                    html_sets["strict_good_fit_study_ids"]
                ),
            },
        },
        "final_evaluation": {
            "dedupe_key": "cochrane study_id",
            "existing_multi_publication_study_count": len(existing_multi_studies),
            "stored_html_promoted_single_publication_study_count": len(
                stored_good_fit_studies
            ),
            "final_evaluation_study_count_with_stored_html": len(
                final_eval_stored_studies
            ),
            "final_evaluation_publications_with_stored_html": (
                final_eval_stored_publications
            ),
            "strict_trial_page_promoted_single_publication_study_count": len(
                strict_good_fit_studies
            ),
            "final_evaluation_study_count_with_strict_trial_pages": len(
                final_eval_strict_studies
            ),
            "final_evaluation_publications_with_strict_trial_pages": (
                final_eval_strict_publications
            ),
            "existing_multi_publications": existing_multi_publications,
            "category_counts_are_multilabel": True,
            "category_distribution": category_rows,
            "all_final_study_count": len(all_final_studies),
        },
    }

    summary = {
        "created_at_epoch": int(time.time()),
        "elapsed_seconds": round(time.monotonic() - started_at, 3),
        "method": {
            "study_dedupe_key": "Cochrane study_id",
            "publication_dedupe_key": "PubMed PMID for article publications; trial_registration_id for TrialSearch HTML pages",
            "publication_count_unit": (
                "study-publication links. A globally repeated PMID is "
                "counted once per Cochrane study_id it labels."
            ),
            "final_evaluation_rule": (
                "A study is available for evaluation if it has more than one final "
                "selected PDF/PMID publication, or if it had exactly one such "
                "publication and at least one stored TrialSearch HTML page containing "
                "the requested trial registration ID."
            ),
            "category_counting": "Multi-label: a study can contribute to multiple selected categories.",
        },
        "pipeline_steps": pipeline_rows,
        "category_distribution": category_rows,
        "details": details,
        "paths": {
            "batch_summary": str(args.batch_summary),
            "pmid_records": str(args.pmid_records),
            "openalex_works": str(args.openalex_works),
            "selected_records": str(args.selected_records),
            "pdf_included_dataset": str(args.pdf_included_dataset),
            "final_dataset": str(args.final_dataset),
            "trial_registration_candidates": str(args.candidates),
            "trialsearch_lookup_results": str(args.lookup_results),
            "trialsearch_html_manifest": str(args.html_manifest),
        },
    }
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize study counts through the Cochrane/PubMed/TrialSearch pipeline."
    )
    parser.add_argument("--batch-summary", type=Path, default=DEFAULT_BATCH_SUMMARY)
    parser.add_argument("--pmid-summary", type=Path, default=DEFAULT_PMID_SUMMARY)
    parser.add_argument("--pmid-records", type=Path, default=DEFAULT_PMID_RECORDS)
    parser.add_argument("--openalex-works", type=Path, default=DEFAULT_OPENALEX_WORKS)
    parser.add_argument("--selected-records", type=Path, default=DEFAULT_SELECTED_RECORDS)
    parser.add_argument(
        "--pdf-included-dataset", type=Path, default=DEFAULT_PDF_INCLUDED_DATASET
    )
    parser.add_argument("--final-dataset", type=Path, default=DEFAULT_FINAL_DATASET)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--lookup-results", type=Path, default=DEFAULT_LOOKUP_RESULTS)
    parser.add_argument("--html-manifest", type=Path, default=DEFAULT_HTML_MANIFEST)
    parser.add_argument("--html-summary", type=Path, default=DEFAULT_HTML_SUMMARY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_summary(args)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "summary.json"
    pipeline_csv_path = output_dir / "pipeline_steps.csv"
    category_csv_path = output_dir / "category_distribution.csv"

    write_json(summary_path, summary)
    write_csv(
        pipeline_csv_path,
        summary["pipeline_steps"],
        [
            "step",
            "stage_id",
            "stage_name",
            "study_count",
            "unique_pmid_count",
            "publication_occurrence_count",
            "publication_record_count",
            "trial_registration_id_count",
            "html_file_count",
            "pmid_study_publication_pair_count",
            "trialsearch_html_study_publication_pair_count",
            "evaluation_study_publication_link_count",
            "unique_publication_count",
            "unique_trialsearch_html_id_count",
            "studies_with_more_than_one_publication",
            "study_count_reference",
            "study_count_percent_of_reference",
            "note",
        ],
    )
    write_csv(
        category_csv_path,
        summary["category_distribution"],
        [
            "category_id",
            "category_name",
            "final_dataset_study_count",
            "existing_multi_publication_study_count",
            "existing_multi_study_publication_link_count",
            "stored_html_promoted_single_publication_study_count",
            "final_evaluation_study_count_with_stored_html",
            "studies_with_more_than_one_link_with_stored_html",
            "studies_with_one_link_with_stored_html",
            "final_evaluation_study_publication_link_count_with_stored_html",
            "all_selected_study_publication_link_count_with_stored_html",
            "unique_publication_count_with_stored_html",
            "strict_trial_page_promoted_single_publication_study_count",
            "final_evaluation_study_count_with_strict_trial_pages",
            "studies_with_more_than_one_link_with_strict_trial_pages",
            "studies_with_one_link_with_strict_trial_pages",
            "final_evaluation_study_publication_link_count_with_strict_trial_pages",
            "all_selected_study_publication_link_count_with_strict_trial_pages",
            "unique_publication_count_with_strict_trial_pages",
        ],
    )

    print(json.dumps(summary["pipeline_steps"], ensure_ascii=False, indent=2))
    print(f"Wrote {summary_path}")
    print(f"Wrote {pipeline_csv_path}")
    print(f"Wrote {category_csv_path}")


if __name__ == "__main__":
    main()
