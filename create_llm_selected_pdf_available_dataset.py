from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator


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


def load_jsonl_by_pmid(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(path):
        pmid = str(record.get("pmid") or "").strip()
        if pmid:
            records[pmid] = record
    return records


def category_name_map(analysis_summary_path: Path) -> dict[str, str]:
    summary = json.loads(analysis_summary_path.read_text(encoding="utf-8"))
    return {
        str(category["category_id"]): str(category["category_name"])
        for category in summary["scope"]["selected_categories"]
    }


def normalize_publication(publication: dict[str, Any]) -> dict[str, Any]:
    return {
        "pmid": publication.get("pmid"),
        "title": publication.get("title"),
        "abstract": publication.get("abstract"),
        "authors": publication.get("authors") or [],
        "authors_raw": publication.get("authors_raw"),
        "journal": publication.get("journal"),
        "year": publication.get("year"),
        "volume": publication.get("volume"),
        "issue": publication.get("issue"),
        "pages": publication.get("pages"),
        "doi": publication.get("doi"),
        "doi_url": publication.get("doi_url"),
        "pubmed_url": publication.get("pubmed_url"),
        "google_scholar_url": publication.get("google_scholar_url"),
        "source_type": publication.get("source_type"),
    }


def stable_study_id(occurrence: dict[str, Any]) -> str:
    parts = [
        occurrence.get("source_file"),
        occurrence.get("source_section"),
        occurrence.get("review_doi"),
        occurrence.get("study_index"),
        occurrence.get("study_canonical_key"),
    ]
    return "::".join(str(part) for part in parts if part is not None and part != "")


def normalize_ground_truth_occurrence(occurrence: dict[str, Any]) -> dict[str, Any]:
    return {
        "study_id": stable_study_id(occurrence),
        "study_short_name": occurrence.get("study_short_name"),
        "study_canonical_key": occurrence.get("study_canonical_key"),
        "study_index": occurrence.get("study_index"),
        "review_doi": occurrence.get("review_doi"),
        "review_title": occurrence.get("review_title"),
        "source_file": occurrence.get("source_file"),
        "source_section": occurrence.get("source_section"),
        "included_in_review": bool(occurrence.get("included_in_review")),
        "publication_index": occurrence.get("publication_index"),
        "publication_title_in_review": occurrence.get("title"),
        "publication_year_in_review": occurrence.get("year"),
        "publication_doi_in_review": occurrence.get("doi"),
        "journal_in_review": occurrence.get("journal"),
        "source_type_in_review": occurrence.get("source_type"),
    }


def unique_values(rows: list[dict[str, Any]], key: str) -> list[Any]:
    values = {
        row.get(key)
        for row in rows
        if row.get(key) is not None and row.get(key) != ""
    }
    return sorted(values)


def make_record(
    selected_record: dict[str, Any],
    pmid_record: dict[str, Any],
    category_labels: dict[str, str],
    ground_truth_membership_mode: str,
) -> dict[str, Any] | None:
    pmid = str(selected_record["pmid"])
    publication = normalize_publication(pmid_record.get("representative_publication") or {})
    raw_occurrences = pmid_record.get("occurrences") or []
    if ground_truth_membership_mode == "included":
        raw_occurrences = [
            occurrence
            for occurrence in raw_occurrences
            if occurrence.get("included_in_review")
        ]
    occurrences = [
        normalize_ground_truth_occurrence(occurrence)
        for occurrence in raw_occurrences
    ]
    if not occurrences:
        return None

    category_ids = list(selected_record.get("category_ids") or [])
    major_category_ids = list(selected_record.get("major_category_ids") or [])
    publication_year = selected_record.get("year")
    strata = [
        {
            "stratum_id": f"{category_id}__{publication_year}",
            "category_id": category_id,
            "category_name": category_labels.get(category_id, category_id),
            "publication_year": publication_year,
        }
        for category_id in category_ids
        if publication_year is not None
    ]
    return {
        "dataset_record_id": f"pmid:{pmid}",
        "stratification": {
            "category_ids": category_ids,
            "category_names": [
                category_labels.get(category_id, category_id)
                for category_id in category_ids
            ],
            "major_category_ids": major_category_ids,
            "publication_year": publication_year,
            "publication_period": selected_record.get("period"),
            "strata": strata,
            "stratum_ids": [stratum["stratum_id"] for stratum in strata],
        },
        "publication": publication,
        "mesh": {
            "selected_descriptor_names": selected_record.get(
                "selected_descriptor_names"
            )
            or {},
            "selected_major_descriptor_names": selected_record.get(
                "selected_major_descriptor_names"
            )
            or {},
            "mesh_term_count": selected_record.get("mesh_term_count"),
            "major_descriptor_count": selected_record.get("major_descriptor_count"),
            "qualifier_count": selected_record.get("qualifier_count"),
            "major_qualifier_count": selected_record.get("major_qualifier_count"),
        },
        "pdf_availability": {
            "openalex_id": selected_record.get("openalex_id"),
            "is_open_access": bool(selected_record.get("is_oa")),
            "oa_status": selected_record.get("oa_status"),
            "has_any_pdf_url": bool(selected_record.get("has_any_pdf_url")),
            "has_public_no_key_pdf": bool(
                selected_record.get("has_public_no_key_pdf")
            ),
            "has_openalex_content_pdf": bool(
                selected_record.get("has_openalex_content_pdf")
            ),
            "public_pdf_url_type": selected_record.get("public_pdf_url_type"),
            "public_pdf_url": selected_record.get("public_pdf_url"),
            "best_oa_pdf_url": selected_record.get("best_oa_pdf_url"),
            "primary_pdf_url": selected_record.get("primary_pdf_url"),
            "content_pdf_url": selected_record.get("content_pdf_url"),
        },
        "ground_truth": {
            "task_target": (
                "Included Cochrane study/review membership for this publication. "
                "Use cochrane_study_memberships as the ground-truth labels."
            ),
            "membership_mode": ground_truth_membership_mode,
            "cochrane_study_memberships": occurrences,
            "study_ids": unique_values(occurrences, "study_id"),
            "study_short_names": unique_values(occurrences, "study_short_name"),
            "review_dois": unique_values(occurrences, "review_doi"),
            "review_titles": unique_values(occurrences, "review_title"),
            "occurrence_count": len(occurrences),
            "included_occurrence_count": sum(
                1 for occurrence in occurrences if occurrence["included_in_review"]
            ),
            "excluded_occurrence_count": sum(
                1 for occurrence in occurrences if not occurrence["included_in_review"]
            ),
            "has_included_study_membership": any(
                occurrence["included_in_review"] for occurrence in occurrences
            ),
        },
    }


def build_strata_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    strata_pmids: defaultdict[str, set[str]] = defaultdict(set)
    strata_meta: dict[str, dict[str, Any]] = {}
    public_pdf_counts = Counter()
    openalex_content_pdf_counts = Counter()
    abstract_counts = Counter()
    ground_truth_record_counts = Counter()
    occurrence_counts = Counter()

    for record in records:
        pmid = str(record["publication"]["pmid"])
        for stratum in record["stratification"]["strata"]:
            stratum_id = stratum["stratum_id"]
            strata_meta[stratum_id] = {
                "stratum_id": stratum_id,
                "category_id": stratum["category_id"],
                "category_name": stratum["category_name"],
                "publication_year": stratum["publication_year"],
            }
            strata_pmids[stratum_id].add(pmid)
            public_pdf_counts[stratum_id] += int(
                record["pdf_availability"]["has_public_no_key_pdf"]
            )
            openalex_content_pdf_counts[stratum_id] += int(
                record["pdf_availability"]["has_openalex_content_pdf"]
            )
            abstract_counts[stratum_id] += int(bool(record["publication"]["abstract"]))
            ground_truth_record_counts[stratum_id] += 1
            occurrence_counts[stratum_id] += int(
                record["ground_truth"]["occurrence_count"]
            )

    rows = []
    for stratum_id, meta in strata_meta.items():
        pmid_count = len(strata_pmids[stratum_id])
        rows.append(
            {
                **meta,
                "unique_pmid_count": pmid_count,
                "with_abstract_count": abstract_counts[stratum_id],
                "public_no_key_pdf_count": public_pdf_counts[stratum_id],
                "openalex_content_pdf_count": openalex_content_pdf_counts[stratum_id],
                "ground_truth_record_count": ground_truth_record_counts[stratum_id],
                "ground_truth_occurrence_count": occurrence_counts[stratum_id],
            }
        )
    return sorted(
        rows,
        key=lambda row: (
            row["category_id"],
            row["publication_year"] if row["publication_year"] is not None else -1,
        ),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create an LLM-ready JSON dataset from selected MeSH categories with "
            "OpenAlex PDF availability."
        ),
    )
    parser.add_argument(
        "--selected-records",
        type=Path,
        default=Path(
            ".cache/cochrane_pubmed_selected_pdf_available_analysis/"
            "selected_pdf_available_records.jsonl"
        ),
    )
    parser.add_argument(
        "--pmid-records",
        type=Path,
        default=Path(".cache/cochrane_pmid_dataset/pmid_records_by_pmid.jsonl"),
    )
    parser.add_argument(
        "--analysis-summary",
        type=Path,
        default=Path(".cache/cochrane_pubmed_selected_pdf_available_analysis/summary.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            ".cache/cochrane_llm_dataset/"
            "selected_pdf_available_category_year_included_studies_dataset.json"
        ),
    )
    parser.add_argument(
        "--ground-truth-membership-mode",
        choices=["included", "all"],
        default="included",
        help=(
            "Use only included-study memberships by default. Use 'all' to include "
            "both included_studies and excluded_studies occurrences."
        ),
    )
    parser.add_argument(
        "--require-valid-year",
        action="store_true",
        help="Keep only records with a usable publication year.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    started_at = time.monotonic()

    category_labels = category_name_map(args.analysis_summary)
    selected_by_pmid = load_jsonl_by_pmid(args.selected_records)
    pmid_records = load_jsonl_by_pmid(args.pmid_records)

    records = []
    missing_pmid_records = []
    missing_year = 0
    skipped_no_ground_truth = 0
    for pmid, selected_record in sorted(selected_by_pmid.items()):
        if args.require_valid_year and not selected_record.get("valid_year"):
            missing_year += 1
            continue
        pmid_record = pmid_records.get(pmid)
        if not pmid_record:
            missing_pmid_records.append(pmid)
            continue
        record = make_record(
            selected_record,
            pmid_record,
            category_labels,
            args.ground_truth_membership_mode,
        )
        if record is None:
            skipped_no_ground_truth += 1
            continue
        records.append(record)

    category_counts = Counter()
    category_year_counts = Counter()
    period_counts = Counter()
    public_pdf_count = 0
    openalex_content_pdf_count = 0
    total_ground_truth_occurrences = 0

    for record in records:
        public_pdf_count += int(record["pdf_availability"]["has_public_no_key_pdf"])
        openalex_content_pdf_count += int(
            record["pdf_availability"]["has_openalex_content_pdf"]
        )
        total_ground_truth_occurrences += int(
            record["ground_truth"]["occurrence_count"]
        )
        period_counts[record["stratification"]["publication_period"] or "missing"] += 1
        for category_id in record["stratification"]["category_ids"]:
            category_counts[category_id] += 1
            category_year_counts[
                (
                    category_id,
                    record["stratification"]["publication_year"],
                )
            ] += 1

    payload = {
        "metadata": {
            "created_at_epoch": int(time.time()),
            "elapsed_seconds": round(time.monotonic() - started_at, 3),
            "dataset_name": "cochrane_selected_pdf_available_category_year_llm_dataset",
            "format_version": 1,
            "unit": "unique PubMed PMID publication",
            "description": (
                "LLM-ready publication dataset restricted to selected MeSH categories "
                "and OpenAlex PDF-available records. Ground truth is included "
                "Cochrane study/review membership extracted from the source "
                "Cochrane JSON."
            ),
            "ground_truth_membership_mode": args.ground_truth_membership_mode,
            "pdf_available_definition": (
                "Rows come from selected_pdf_available_records.jsonl, which is "
                "restricted to OpenAlex has_pdf_available=true. A subset has a "
                "verified public no-key PDF URL."
            ),
            "stratification": {
                "primary_dimensions": ["selected_mesh_category", "publication_year"],
                "category_counting": (
                    "Multi-label. A publication can belong to multiple selected "
                    "MeSH categories and therefore multiple category-year strata."
                ),
            },
            "paths": {
                "selected_records": str(args.selected_records),
                "pmid_records": str(args.pmid_records),
                "analysis_summary": str(args.analysis_summary),
                "output": str(args.output),
            },
            "selected_categories": [
                {
                    "category_id": category_id,
                    "category_name": category_name,
                }
                for category_id, category_name in category_labels.items()
            ],
        },
        "summary": {
            "record_count": len(records),
            "source_selected_record_count": len(selected_by_pmid),
            "missing_pmid_record_count": len(missing_pmid_records),
            "skipped_missing_year_count": missing_year,
            "skipped_no_ground_truth_membership_count": skipped_no_ground_truth,
            "category_counts": dict(category_counts),
            "period_counts": dict(sorted(period_counts.items())),
            "category_year_stratum_count": len(category_year_counts),
            "public_no_key_pdf_count": public_pdf_count,
            "openalex_content_pdf_count": openalex_content_pdf_count,
            "record_with_ground_truth_count": len(records),
            "ground_truth_occurrence_count": total_ground_truth_occurrences,
        },
        "strata_summary": build_strata_summary(records),
        "records": records,
    }
    write_json(args.output, payload)

    print(f"wrote={args.output}")
    print(f"record_count={len(records)}")
    print(f"category_year_stratum_count={len(category_year_counts)}")
    print(f"ground_truth_occurrence_count={total_ground_truth_occurrences}")


if __name__ == "__main__":
    main()
