from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from count_selected_mesh_category_public_pdfs import (
    DEFAULT_CATEGORIES,
    load_descriptor_tree_numbers,
    load_openalex_content_pdf_pmids,
    load_public_pdf_mapping,
    load_occurrence_counts,
    matching_category_ids,
    percentage,
    read_jsonl,
    write_json,
)


def load_baseline_counts(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def baseline_category_index(payload: dict[str, Any]) -> dict[str, dict[str, int]]:
    rows = {}
    for row in payload.get("categories", []):
        category_id = row.get("id")
        if not category_id:
            continue
        rows[str(category_id)] = {
            "any_public_pdf_count": int(
                row.get("any_mesh_assignment", {}).get(
                    "public_pdf_verified_pmid_count",
                    row.get("public_no_api_key_pdf_count", 0),
                )
            ),
            "major_public_pdf_count": int(
                row.get("major_topic_assignment", {}).get(
                    "public_pdf_verified_pmid_count",
                    row.get("major_topic_public_no_api_key_pdf_count", 0),
                )
            ),
        }
    return rows


def build_category_pmid_sets(
    mesh_terms_path: Path,
    mesh_descriptors_path: Path,
) -> tuple[
    dict[str, set[str]],
    dict[str, set[str]],
    Counter[str],
    Counter[str],
    int,
    int,
]:
    descriptor_tree_numbers = load_descriptor_tree_numbers(mesh_descriptors_path)
    category_prefixes = {
        category["id"]: category["tree_prefixes"] for category in DEFAULT_CATEGORIES
    }
    category_pmids = {category["id"]: set() for category in DEFAULT_CATEGORIES}
    major_category_pmids = {category["id"]: set() for category in DEFAULT_CATEGORIES}
    category_assignment_counts: Counter[str] = Counter()
    major_category_assignment_counts: Counter[str] = Counter()

    mesh_records_seen = 0
    mesh_records_with_terms = 0

    for record in read_jsonl(mesh_terms_path):
        mesh_records_seen += 1
        pmid = str(record.get("pmid") or "").strip()
        if not pmid:
            continue

        mesh_terms = record.get("mesh_terms") or []
        if mesh_terms:
            mesh_records_with_terms += 1

        record_category_ids = set()
        record_major_category_ids = set()
        for mesh_term in mesh_terms:
            descriptor_ui = str(mesh_term.get("descriptor_ui") or "")
            tree_numbers = descriptor_tree_numbers.get(descriptor_ui, [])
            term_category_ids = matching_category_ids(tree_numbers, category_prefixes)
            for category_id in term_category_ids:
                category_assignment_counts[category_id] += 1
                record_category_ids.add(category_id)
                if mesh_term.get("major_topic"):
                    major_category_assignment_counts[category_id] += 1
                    record_major_category_ids.add(category_id)

        for category_id in record_category_ids:
            category_pmids[category_id].add(pmid)
        for category_id in record_major_category_ids:
            major_category_pmids[category_id].add(pmid)

    return (
        category_pmids,
        major_category_pmids,
        category_assignment_counts,
        major_category_assignment_counts,
        mesh_records_seen,
        mesh_records_with_terms,
    )


def pmid_set_from_mapping(path: Path) -> set[str]:
    return set(load_public_pdf_mapping(path))


def sum_occurrences(pmids: set[str], occurrence_counts: dict[str, int]) -> int:
    return sum(occurrence_counts.get(pmid, 0) for pmid in pmids)


def count_row(
    pmids: set[str],
    baseline_count: int | None,
    current_public_pmids: set[str],
    high_candidate_new_pmids: set[str],
    medium_candidate_new_pmids: set[str],
    combined_candidate_pmids: set[str],
    openalex_content_pdf_pmids: set[str],
    occurrence_counts: dict[str, int],
) -> dict[str, Any]:
    current_public = pmids & current_public_pmids
    high_new = pmids & high_candidate_new_pmids
    medium_new = pmids & medium_candidate_new_pmids
    combined = pmids & combined_candidate_pmids
    openalex_api_key = pmids & openalex_content_pdf_pmids
    candidate_new_count = len(combined) - len(current_public)
    delta_current = (
        len(current_public) - baseline_count
        if baseline_count is not None
        else None
    )
    delta_combined = (
        len(combined) - baseline_count
        if baseline_count is not None
        else None
    )

    return {
        "category_pmid_count": len(pmids),
        "category_publication_row_count": sum_occurrences(pmids, occurrence_counts),
        "baseline_public_pdf_count": baseline_count,
        "current_public_pdf_count": len(current_public),
        "delta_current_public_vs_baseline": delta_current,
        "candidate_high_new_pdf_count": len(high_new),
        "candidate_medium_new_pdf_count": len(medium_new),
        "candidate_new_pdf_count": candidate_new_count,
        "combined_public_plus_candidates_pdf_count": len(combined),
        "delta_combined_vs_current_public": candidate_new_count,
        "delta_combined_vs_baseline": delta_combined,
        "current_public_pdf_percent": percentage(len(current_public), len(pmids)),
        "combined_public_plus_candidates_pdf_percent": percentage(
            len(combined),
            len(pmids),
        ),
        "openalex_api_key_pdf_count": len(openalex_api_key),
        "current_public_pdf_publication_row_count": sum_occurrences(
            current_public,
            occurrence_counts,
        ),
        "combined_public_plus_candidates_publication_row_count": sum_occurrences(
            combined,
            occurrence_counts,
        ),
        "openalex_api_key_pdf_publication_row_count": sum_occurrences(
            openalex_api_key,
            occurrence_counts,
        ),
    }


def selected_summary_row(
    pmids: set[str],
    baseline_count: int | None,
    current_public_pmids: set[str],
    high_candidate_new_pmids: set[str],
    medium_candidate_new_pmids: set[str],
    combined_candidate_pmids: set[str],
    openalex_content_pdf_pmids: set[str],
) -> dict[str, Any]:
    current_public = pmids & current_public_pmids
    high_new = pmids & high_candidate_new_pmids
    medium_new = pmids & medium_candidate_new_pmids
    combined = pmids & combined_candidate_pmids
    openalex_api_key = pmids & openalex_content_pdf_pmids
    candidate_new_count = len(combined) - len(current_public)
    delta_current = (
        len(current_public) - baseline_count
        if baseline_count is not None
        else None
    )
    delta_combined = (
        len(combined) - baseline_count
        if baseline_count is not None
        else None
    )

    return {
        "selected_unique_pmid_count": len(pmids),
        "baseline_public_pdf_unique_pmid_count": baseline_count,
        "current_public_pdf_unique_pmid_count": len(current_public),
        "delta_current_public_vs_baseline": delta_current,
        "candidate_high_new_unique_pmid_count": len(high_new),
        "candidate_medium_new_unique_pmid_count": len(medium_new),
        "candidate_new_unique_pmid_count": candidate_new_count,
        "combined_public_plus_candidates_unique_pmid_count": len(combined),
        "delta_combined_vs_current_public": candidate_new_count,
        "delta_combined_vs_baseline": delta_combined,
        "current_public_pdf_percent": percentage(len(current_public), len(pmids)),
        "combined_public_plus_candidates_pdf_percent": percentage(
            len(combined),
            len(pmids),
        ),
        "openalex_api_key_pdf_unique_pmid_count": len(openalex_api_key),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare selected MeSH category PDF counts before and after public "
            "probe improvements and extracted-candidate probes."
        ),
    )
    parser.add_argument(
        "--baseline-counts",
        type=Path,
        default=Path(
            ".cache/pubmed_mesh_tree_categories/"
            "selected_category_public_pdf_counts.json"
        ),
        help="Previous selected-category count file to use as the baseline.",
    )
    parser.add_argument(
        "--mesh-terms",
        type=Path,
        default=Path(".cache/pubmed_mesh_terms/mesh_terms_by_pmid.jsonl"),
    )
    parser.add_argument(
        "--mesh-descriptors",
        type=Path,
        default=Path(".cache/pubmed_mesh_terms/mesh_descriptors.jsonl"),
    )
    parser.add_argument(
        "--pmid-index",
        type=Path,
        default=Path(".cache/pubmed_mesh_terms/pmid_publication_index.jsonl"),
    )
    parser.add_argument(
        "--current-public-pdf-mapping",
        type=Path,
        default=Path(".cache/openalex_pdf_public_url_probe/pdf_file_mapping.jsonl"),
    )
    parser.add_argument(
        "--candidate-high-pdf-mapping",
        type=Path,
        default=Path(".cache/openalex_pdf_candidate_probe/pdf_file_mapping.jsonl"),
    )
    parser.add_argument(
        "--candidate-medium-pdf-mapping",
        type=Path,
        default=Path(".cache/openalex_pdf_candidate_probe_medium/pdf_file_mapping.jsonl"),
    )
    parser.add_argument(
        "--openalex-works",
        type=Path,
        default=Path(".cache/openalex_oa_status/openalex_works_by_pmid.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            ".cache/pubmed_mesh_tree_categories/"
            "selected_category_pdf_count_changes.json"
        ),
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    baseline_payload = load_baseline_counts(args.baseline_counts)
    baseline_categories = baseline_category_index(baseline_payload)
    (
        category_pmids,
        major_category_pmids,
        category_assignment_counts,
        major_category_assignment_counts,
        mesh_records_seen,
        mesh_records_with_terms,
    ) = build_category_pmid_sets(args.mesh_terms, args.mesh_descriptors)
    occurrence_counts = load_occurrence_counts(args.pmid_index)

    current_public_pmids = pmid_set_from_mapping(args.current_public_pdf_mapping)
    high_candidate_pmids = pmid_set_from_mapping(args.candidate_high_pdf_mapping)
    medium_candidate_pmids = pmid_set_from_mapping(args.candidate_medium_pdf_mapping)
    openalex_content_pdf_pmids = load_openalex_content_pdf_pmids(args.openalex_works)

    high_candidate_new_pmids = high_candidate_pmids - current_public_pmids
    medium_candidate_new_pmids = (
        medium_candidate_pmids - current_public_pmids - high_candidate_pmids
    )
    combined_candidate_pmids = (
        current_public_pmids | high_candidate_pmids | medium_candidate_pmids
    )

    category_rows = []
    all_selected_pmids = set()
    all_selected_major_pmids = set()
    missing_baseline_category_ids = []
    for category in DEFAULT_CATEGORIES:
        category_id = category["id"]
        pmids = category_pmids[category_id]
        major_pmids = major_category_pmids[category_id]
        baseline = baseline_categories.get(category_id, {})
        if category_id not in baseline_categories:
            missing_baseline_category_ids.append(category_id)

        all_selected_pmids.update(pmids)
        all_selected_major_pmids.update(major_pmids)
        baseline_any_count = baseline.get("any_public_pdf_count")
        baseline_major_count = baseline.get("major_public_pdf_count")

        category_rows.append(
            {
                "id": category_id,
                "label": category["label"],
                "tree_prefixes": category["tree_prefixes"],
                "any_mesh_assignment": {
                    "descriptor_assignment_count": category_assignment_counts[
                        category_id
                    ],
                    **count_row(
                        pmids,
                        int(baseline_any_count)
                        if baseline_any_count is not None
                        else None,
                        current_public_pmids,
                        high_candidate_new_pmids,
                        medium_candidate_new_pmids,
                        combined_candidate_pmids,
                        openalex_content_pdf_pmids,
                        occurrence_counts,
                    ),
                },
                "major_topic_assignment": {
                    "descriptor_assignment_count": (
                        major_category_assignment_counts[category_id]
                    ),
                    **count_row(
                        major_pmids,
                        int(baseline_major_count)
                        if baseline_major_count is not None
                        else None,
                        current_public_pmids,
                        high_candidate_new_pmids,
                        medium_candidate_new_pmids,
                        combined_candidate_pmids,
                        openalex_content_pdf_pmids,
                        occurrence_counts,
                    ),
                },
            }
        )

    baseline_summary = baseline_payload.get("selected_categories_summary", {})
    baseline_any_summary = baseline_summary.get("any_mesh_assignment", {})
    baseline_major_summary = baseline_summary.get("major_topic_assignment", {})
    baseline_any_unique_count = (
        None
        if missing_baseline_category_ids
        else int(baseline_any_summary.get("public_pdf_verified_unique_pmid_count", 0))
    )
    baseline_major_unique_count = (
        None
        if missing_baseline_category_ids
        else int(baseline_major_summary.get("public_pdf_verified_unique_pmid_count", 0))
    )

    payload = {
        "created_at_epoch": int(time.time()),
        "paths": {
            "baseline_counts": str(args.baseline_counts),
            "mesh_terms": str(args.mesh_terms),
            "mesh_descriptors": str(args.mesh_descriptors),
            "pmid_index": str(args.pmid_index),
            "current_public_pdf_mapping": str(args.current_public_pdf_mapping),
            "candidate_high_pdf_mapping": str(args.candidate_high_pdf_mapping),
            "candidate_medium_pdf_mapping": str(args.candidate_medium_pdf_mapping),
            "openalex_works": str(args.openalex_works),
            "output": str(args.output),
        },
        "source_counts": {
            "baseline_public_pdf_pmids_loaded": baseline_payload.get(
                "source_counts",
                {},
            ).get("public_pdf_verified_pmids_loaded"),
            "current_public_pdf_pmids_loaded": len(current_public_pmids),
            "candidate_high_pdf_pmids_loaded": len(high_candidate_pmids),
            "candidate_high_new_vs_current_public": len(high_candidate_new_pmids),
            "candidate_medium_pdf_pmids_loaded": len(medium_candidate_pmids),
            "candidate_medium_new_vs_current_public_and_high": len(
                medium_candidate_new_pmids
            ),
            "combined_public_plus_candidates_pmids": len(combined_candidate_pmids),
            "openalex_api_key_pdf_pmids_loaded": len(openalex_content_pdf_pmids),
            "mesh_records_seen": mesh_records_seen,
            "mesh_records_with_terms": mesh_records_with_terms,
            "pmid_occurrence_counts_loaded": len(occurrence_counts),
        },
        "baseline_coverage": {
            "missing_category_ids": missing_baseline_category_ids,
            "selected_summary_baseline_is_comparable": (
                not missing_baseline_category_ids
            ),
        },
        "selected_categories_summary": {
            "category_count": len(DEFAULT_CATEGORIES),
            "any_mesh_assignment": selected_summary_row(
                all_selected_pmids,
                baseline_any_unique_count,
                current_public_pmids,
                high_candidate_new_pmids,
                medium_candidate_new_pmids,
                combined_candidate_pmids,
                openalex_content_pdf_pmids,
            ),
            "major_topic_assignment": selected_summary_row(
                all_selected_major_pmids,
                baseline_major_unique_count,
                current_public_pmids,
                high_candidate_new_pmids,
                medium_candidate_new_pmids,
                combined_candidate_pmids,
                openalex_content_pdf_pmids,
            ),
        },
        "categories": category_rows,
        "notes": {
            "baseline_public_pdf_count": (
                "The count stored in the previous selected-category JSON. In this "
                "workspace that file was based on the initial 16,262 public PDF mapping. "
                "Categories that were not present in that baseline have null baseline "
                "and null baseline deltas."
            ),
            "current_public_pdf_count": (
                "The count from the refreshed public/no-API-key mapping after safer "
                "headers, HTML redirects, and 429 cleanup."
            ),
            "candidate_counts": (
                "High/medium extracted HTML candidate successes are counted separately "
                "and should remain provisional until false-positive filtering."
            ),
            "category_overlap": (
                "Category rows are independent. A PMID can appear in multiple selected "
                "MeSH categories."
            ),
        },
    }

    write_json(args.output, payload)
    print(f"wrote={args.output}")
    print(
        "source_counts="
        f"baseline={payload['source_counts']['baseline_public_pdf_pmids_loaded']} "
        f"current={len(current_public_pmids)} "
        f"high_new={len(high_candidate_new_pmids)} "
        f"medium_new={len(medium_candidate_new_pmids)} "
        f"combined={len(combined_candidate_pmids)}"
    )
    for row in category_rows:
        any_counts = row["any_mesh_assignment"]
        print(
            f"{row['id']}: "
            f"{any_counts['baseline_public_pdf_count']} -> "
            f"{any_counts['current_public_pdf_count']} -> "
            f"{any_counts['combined_public_plus_candidates_pdf_count']} "
            f"(delta_current={any_counts['delta_current_public_vs_baseline']}, "
            f"candidate={any_counts['candidate_new_pdf_count']})"
        )


if __name__ == "__main__":
    main()
