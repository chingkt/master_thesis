from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator


PMID_RE = re.compile(r"\d+")


def iter_review_json_files(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.glob("*.json")
        if path.name != "_batch_summary.json"
    )


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def clean_pmid(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if PMID_RE.fullmatch(text):
        return text
    match = PMID_RE.search(text)
    return match.group(0) if match else None


def publication_identity(publication: dict[str, Any]) -> dict[str, Any]:
    return {
        "title": publication.get("title"),
        "authors_raw": publication.get("authors_raw"),
        "authors": publication.get("authors") or [],
        "journal": publication.get("journal"),
        "year": publication.get("year"),
        "volume": publication.get("volume"),
        "issue": publication.get("issue"),
        "pages": publication.get("pages"),
        "doi": publication.get("doi"),
        "pmid": clean_pmid(publication.get("pmid")),
        "source_type": publication.get("source_type"),
        "pubmed_url": publication.get("pubmed_url"),
        "doi_url": publication.get("doi_url"),
        "google_scholar_url": publication.get("google_scholar_url"),
        "abstract": publication.get("abstract"),
    }


def study_context(study: dict[str, Any], study_index: int) -> dict[str, Any]:
    return {
        "study_index": study_index,
        "short_name": study.get("short_name"),
        "canonical_key": study.get("canonical_key"),
        "source_section": study.get("source_section"),
        "included_in_review": study.get("included_in_review"),
        "relationship_type": study.get("relationship_type"),
        "status_of_study": study.get("status_of_study"),
        "comparison": study.get("comparison"),
        "number_of_participants": study.get("number_of_participants"),
        "countries": study.get("countries"),
        "duration": study.get("duration"),
        "trial_registration_id": study.get("trial_registration_id"),
        "isrctn": study.get("isrctn"),
    }


def review_context(review: dict[str, Any], source_file: str) -> dict[str, Any]:
    return {
        "source_file": source_file,
        "review_title": review.get("title"),
        "review_doi": review.get("doi"),
        "source_html_file": review.get("source_html_file"),
    }


def compact_occurrence(record: dict[str, Any]) -> dict[str, Any]:
    publication = record["publication"]
    return {
        "source_file": record["review"]["source_file"],
        "review_doi": record["review"].get("review_doi"),
        "review_title": record["review"].get("review_title"),
        "study_index": record["study"].get("study_index"),
        "study_short_name": record["study"].get("short_name"),
        "study_canonical_key": record["study"].get("canonical_key"),
        "source_section": record["study"].get("source_section"),
        "included_in_review": record["study"].get("included_in_review"),
        "publication_index": record["publication_index"],
        "source_type": publication.get("source_type"),
        "title": publication.get("title"),
        "journal": publication.get("journal"),
        "year": publication.get("year"),
        "doi": publication.get("doi"),
    }


def iter_pmid_publication_occurrences(input_dir: Path) -> Iterator[dict[str, Any]]:
    for path in iter_review_json_files(input_dir):
        data = read_json(path)
        review = review_context(data.get("review") or {}, path.name)
        for study_index, study in enumerate(data.get("studies") or []):
            study_info = study_context(study, study_index)
            for publication_index, publication in enumerate(
                study.get("publications") or []
            ):
                pmid = clean_pmid(publication.get("pmid"))
                if not pmid:
                    continue
                publication_copy = dict(publication)
                publication_copy["pmid"] = pmid
                yield {
                    "pmid": pmid,
                    "review": review,
                    "study": study_info,
                    "publication_index": publication_index,
                    "publication": publication_copy,
                }


def build_outputs(
    input_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    start = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)

    occurrence_path = output_dir / "pmid_publication_occurrences.jsonl"
    by_pmid_path = output_dir / "pmid_records_by_pmid.jsonl"
    summary_path = output_dir / "summary.json"

    records_by_pmid: dict[str, dict[str, Any]] = {}
    stats = Counter()
    review_files_with_pmid = set()
    source_type_counts = Counter()
    source_section_counts = Counter()
    included_counts = Counter()
    duplicate_occurrence_counts = Counter()

    with occurrence_path.open("w", encoding="utf-8") as occurrences_handle:
        for record in iter_pmid_publication_occurrences(input_dir):
            pmid = record["pmid"]
            stats["publication_occurrences_with_pmid"] += 1
            review_files_with_pmid.add(record["review"]["source_file"])
            source_type_counts[record["publication"].get("source_type") or "(missing)"] += 1
            source_section_counts[
                record["study"].get("source_section") or "(missing)"
            ] += 1
            included_counts[str(record["study"].get("included_in_review"))] += 1

            occurrences_handle.write(
                json.dumps(record, ensure_ascii=False, sort_keys=True)
            )
            occurrences_handle.write("\n")

            entry = records_by_pmid.setdefault(
                pmid,
                {
                    "pmid": pmid,
                    "occurrence_count": 0,
                    "representative_publication": publication_identity(
                        record["publication"]
                    ),
                    "occurrences": [],
                },
            )
            entry["occurrence_count"] += 1
            entry["occurrences"].append(compact_occurrence(record))

    for entry in records_by_pmid.values():
        duplicate_occurrence_counts[entry["occurrence_count"]] += 1

    write_jsonl(
        by_pmid_path,
        sorted(records_by_pmid.values(), key=lambda record: int(record["pmid"])),
    )

    source_files = iter_review_json_files(input_dir)
    batch_summary_path = input_dir / "_batch_summary.json"
    batch_summary = read_json(batch_summary_path) if batch_summary_path.exists() else {}
    total_publications = batch_summary.get("total_publications")
    total_studies = batch_summary.get("total_studies")

    summary = {
        "created_at_epoch": int(time.time()),
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "paths": {
            "input_dir": str(input_dir),
            "occurrence_jsonl": str(occurrence_path),
            "by_pmid_jsonl": str(by_pmid_path),
            "summary": str(summary_path),
        },
        "counts": {
            "review_json_files": len(source_files),
            "review_json_files_with_pmid": len(review_files_with_pmid),
            "source_total_studies": total_studies,
            "source_total_publication_records": total_publications,
            "publication_occurrences_with_pmid": stats[
                "publication_occurrences_with_pmid"
            ],
            "unique_pmids": len(records_by_pmid),
            "duplicate_pmid_occurrences": (
                stats["publication_occurrences_with_pmid"] - len(records_by_pmid)
            ),
        },
        "source_type_counts": dict(source_type_counts.most_common()),
        "source_section_counts": dict(source_section_counts.most_common()),
        "included_in_review_counts": dict(included_counts.most_common()),
        "occurrence_count_distribution_by_unique_pmid": {
            str(count): unique_pmids
            for count, unique_pmids in sorted(duplicate_occurrence_counts.items())
        },
        "notes": {
            "occurrence_jsonl": (
                "One row per Cochrane publication occurrence with a PMID. This keeps "
                "review, study, and publication context."
            ),
            "by_pmid_jsonl": (
                "One row per unique PMID. Occurrences are compact references back to "
                "the Cochrane review/study/publication positions."
            ),
            "pmid_cleaning": (
                "PMIDs are normalized to the digit sequence from the publication PMID field."
            ),
        },
    }
    write_json(summary_path, summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract a PMID-only dataset from parsed Cochrane study JSON files.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(".cache/cochrane_study_json_data"),
        help="Directory containing parsed Cochrane review JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".cache/cochrane_pmid_dataset"),
        help="Directory to write the PMID-only dataset.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    summary = build_outputs(args.input_dir, args.output_dir)
    print(f"wrote={summary['paths']['occurrence_jsonl']}")
    print(f"wrote={summary['paths']['by_pmid_jsonl']}")
    print(f"wrote={summary['paths']['summary']}")
    for key, value in summary["counts"].items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
