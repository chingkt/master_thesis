from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

from analyze_cochrane_pubmed_dataset import (
    is_valid_publication_year,
    parse_year,
    period_label,
)
from create_llm_selected_pdf_available_dataset import (
    normalize_ground_truth_occurrence,
    normalize_publication,
    unique_values,
)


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


def load_openalex_pdf_available(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    records_seen = 0
    matched_records_seen = 0
    for record in read_jsonl(path):
        records_seen += 1
        pmid = str(record.get("pmid") or "").strip()
        if not pmid:
            continue
        if record.get("matched"):
            matched_records_seen += 1
        if record.get("has_pdf_available"):
            records[pmid] = record
    return records, {
        "openalex_records_seen": records_seen,
        "openalex_matched_records_seen": matched_records_seen,
        "openalex_pdf_available_pmids": len(records),
    }


def load_public_pdf_mapping(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    mapping: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(path):
        pmid = str(record.get("pmid") or "").strip()
        if pmid:
            mapping[pmid] = record
    return mapping


def make_record(
    pmid_record: dict[str, Any],
    openalex_record: dict[str, Any],
    public_pdf_record: dict[str, Any] | None,
    max_valid_year: int,
) -> dict[str, Any] | None:
    pmid = str(pmid_record.get("pmid") or "").strip()
    publication = normalize_publication(pmid_record.get("representative_publication") or {})
    year = parse_year(publication.get("year"))
    valid_year = is_valid_publication_year(year, max_valid_year)
    included_memberships = [
        normalize_ground_truth_occurrence(occurrence)
        for occurrence in pmid_record.get("occurrences") or []
        if occurrence.get("included_in_review")
    ]
    if not included_memberships:
        return None

    publication["year"] = year
    return {
        "dataset_record_id": f"pmid:{pmid}",
        "publication": publication,
        "stratification": {
            "publication_year": year,
            "publication_year_is_valid": valid_year,
            "publication_period": period_label(year) if valid_year else None,
        },
        "pdf_availability": {
            "openalex_id": openalex_record.get("openalex_id"),
            "is_open_access": bool(openalex_record.get("is_oa")),
            "oa_status": openalex_record.get("oa_status"),
            "has_any_pdf_url": bool(openalex_record.get("has_any_pdf_url")),
            "has_public_no_key_pdf": public_pdf_record is not None,
            "has_openalex_content_pdf": bool(
                openalex_record.get("has_openalex_content_pdf")
                or openalex_record.get("matches_oa_content_pdf_filter")
            ),
            "public_pdf_url_type": (
                public_pdf_record.get("successful_url_type")
                if public_pdf_record
                else None
            ),
            "public_pdf_url": (
                public_pdf_record.get("successful_url")
                if public_pdf_record
                else None
            ),
            "best_oa_pdf_url": openalex_record.get("best_oa_pdf_url"),
            "primary_pdf_url": openalex_record.get("primary_pdf_url"),
            "content_pdf_url": openalex_record.get("content_pdf_url"),
            "pdf_urls": openalex_record.get("pdf_urls") or [],
        },
        "ground_truth": {
            "task_target": (
                "Included Cochrane study/review membership for this publication. "
                "Use cochrane_study_memberships as the ground-truth labels."
            ),
            "membership_mode": "included",
            "cochrane_study_memberships": included_memberships,
            "study_ids": unique_values(included_memberships, "study_id"),
            "study_short_names": unique_values(included_memberships, "study_short_name"),
            "review_dois": unique_values(included_memberships, "review_doi"),
            "review_titles": unique_values(included_memberships, "review_title"),
            "occurrence_count": len(included_memberships),
        },
    }


def build_period_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique_counts = Counter()
    occurrence_counts = Counter()
    public_counts = Counter()
    openalex_content_counts = Counter()
    abstract_counts = Counter()
    for record in records:
        period = record["stratification"]["publication_period"] or "missing_or_invalid"
        unique_counts[period] += 1
        occurrence_counts[period] += int(record["ground_truth"]["occurrence_count"])
        public_counts[period] += int(record["pdf_availability"]["has_public_no_key_pdf"])
        openalex_content_counts[period] += int(
            record["pdf_availability"]["has_openalex_content_pdf"]
        )
        abstract_counts[period] += int(bool(record["publication"].get("abstract")))
    return [
        {
            "period": period,
            "unique_pmid_count": unique_counts[period],
            "included_occurrence_count": occurrence_counts[period],
            "with_abstract_count": abstract_counts[period],
            "public_no_key_pdf_count": public_counts[period],
            "openalex_content_pdf_count": openalex_content_counts[period],
        }
        for period in sorted(unique_counts)
    ]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create an LLM-ready JSON dataset for all PDF-available PMID records "
            "that appear in Cochrane included_studies, without selected-category "
            "filtering."
        ),
    )
    parser.add_argument(
        "--pmid-records",
        type=Path,
        default=Path(".cache/cochrane_pmid_dataset/pmid_records_by_pmid.jsonl"),
    )
    parser.add_argument(
        "--openalex-works",
        type=Path,
        default=Path(".cache/openalex_oa_status/openalex_works_by_pmid.jsonl"),
    )
    parser.add_argument(
        "--public-pdf-mapping",
        type=Path,
        default=Path(".cache/openalex_pdf_public_url_probe/pdf_file_mapping.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            ".cache/cochrane_llm_dataset/pdf_available_included_studies_dataset.json"
        ),
    )
    parser.add_argument("--max-valid-year", type=int, default=2026)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    started_at = time.monotonic()

    openalex_pdf_available, openalex_stats = load_openalex_pdf_available(
        args.openalex_works
    )
    public_pdf_mapping = load_public_pdf_mapping(args.public_pdf_mapping)
    records = []
    pmid_records_seen = 0
    pmid_records_pdf_available = 0
    skipped_no_included_membership = 0

    for pmid_record in read_jsonl(args.pmid_records):
        pmid_records_seen += 1
        pmid = str(pmid_record.get("pmid") or "").strip()
        openalex_record = openalex_pdf_available.get(pmid)
        if openalex_record is None:
            continue
        pmid_records_pdf_available += 1
        record = make_record(
            pmid_record,
            openalex_record,
            public_pdf_mapping.get(pmid),
            args.max_valid_year,
        )
        if record is None:
            skipped_no_included_membership += 1
            continue
        records.append(record)

    period_counts = Counter(
        record["stratification"]["publication_period"] or "missing_or_invalid"
        for record in records
    )
    year_counts = Counter(
        record["stratification"]["publication_year"]
        for record in records
        if record["stratification"]["publication_year_is_valid"]
    )
    oa_status_counts = Counter(
        record["pdf_availability"]["oa_status"] or "unknown"
        for record in records
    )
    included_occurrence_count = sum(
        int(record["ground_truth"]["occurrence_count"])
        for record in records
    )

    payload = {
        "metadata": {
            "created_at_epoch": int(time.time()),
            "elapsed_seconds": round(time.monotonic() - started_at, 3),
            "dataset_name": "cochrane_pdf_available_included_studies_llm_dataset",
            "format_version": 1,
            "unit": "unique PubMed PMID publication",
            "description": (
                "LLM-ready publication dataset restricted to records with OpenAlex "
                "PDF availability and at least one Cochrane included_studies "
                "membership. No MeSH category filter is applied."
            ),
            "pdf_available_definition": (
                "OpenAlex work rows where has_pdf_available is true. This includes "
                "public OA PDF URLs and OpenAlex content PDFs; not all are verified "
                "publicly downloadable without an API key."
            ),
            "ground_truth_membership_mode": "included",
            "paths": {
                "pmid_records": str(args.pmid_records),
                "openalex_works": str(args.openalex_works),
                "public_pdf_mapping": str(args.public_pdf_mapping),
                "output": str(args.output),
            },
        },
        "summary": {
            **openalex_stats,
            "pmid_records_seen": pmid_records_seen,
            "pmid_records_with_openalex_pdf_available": pmid_records_pdf_available,
            "skipped_no_included_study_membership_count": skipped_no_included_membership,
            "record_count": len(records),
            "included_ground_truth_occurrence_count": included_occurrence_count,
            "valid_publication_year_count": sum(
                1
                for record in records
                if record["stratification"]["publication_year_is_valid"]
            ),
            "missing_or_invalid_publication_year_count": sum(
                1
                for record in records
                if not record["stratification"]["publication_year_is_valid"]
            ),
            "with_abstract_count": sum(
                1 for record in records if record["publication"].get("abstract")
            ),
            "public_no_key_pdf_count": sum(
                1
                for record in records
                if record["pdf_availability"]["has_public_no_key_pdf"]
            ),
            "openalex_content_pdf_count": sum(
                1
                for record in records
                if record["pdf_availability"]["has_openalex_content_pdf"]
            ),
            "period_counts": dict(sorted(period_counts.items())),
            "year_min": min(year_counts) if year_counts else None,
            "year_max": max(year_counts) if year_counts else None,
            "oa_status_counts": dict(oa_status_counts.most_common()),
        },
        "period_summary": build_period_summary(records),
        "records": records,
    }
    write_json(args.output, payload)

    print(f"wrote={args.output}")
    print(f"record_count={len(records)}")
    print(f"included_ground_truth_occurrence_count={included_occurrence_count}")
    print(
        "skipped_no_included_study_membership_count="
        f"{skipped_no_included_membership}"
    )


if __name__ == "__main__":
    main()
