from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator


DEFAULT_CATEGORIES = [
    {
        "id": "mental_disorders_f03",
        "label": "Mental disorders (F03)",
        "tree_prefixes": ["F03"],
    },
    {
        "id": "cancer",
        "label": "Cancer / neoplasms",
        "tree_prefixes": ["C04"],
    },
    {
        "id": "cardiovascular_diseases",
        "label": "Cardiovascular diseases",
        "tree_prefixes": ["C14"],
    },
    {
        "id": "infections",
        "label": "Infections",
        "tree_prefixes": ["C01"],
    },
]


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


def load_descriptor_tree_numbers(path: Path) -> dict[str, list[str]]:
    descriptor_tree_numbers: dict[str, list[str]] = {}
    for record in read_jsonl(path):
        descriptor_ui = record.get("descriptor_ui")
        if not descriptor_ui or record.get("fetch_error"):
            continue
        descriptor_tree_numbers[str(descriptor_ui)] = [
            str(tree_number)
            for tree_number in record.get("tree_numbers", [])
            if tree_number
        ]
    return descriptor_tree_numbers


def load_public_pdf_mapping(path: Path) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(path):
        pmid = str(record.get("pmid") or "").strip()
        if not pmid:
            continue
        mapping[pmid] = record
    return mapping


def load_openalex_content_pdf_pmids(path: Path) -> set[str]:
    pmids = set()
    for record in read_jsonl(path):
        pmid = str(record.get("pmid") or "").strip()
        if not pmid:
            continue
        if record.get("has_openalex_content_pdf") or record.get("matches_oa_content_pdf_filter"):
            pmids.add(pmid)
    return pmids


def load_occurrence_counts(path: Path) -> dict[str, int]:
    occurrence_counts: dict[str, int] = {}
    for record in read_jsonl(path):
        pmid = str(record.get("pmid") or "").strip()
        if not pmid:
            continue
        occurrence_counts[pmid] = int(record.get("occurrence_count") or 0)
    return occurrence_counts


def tree_matches_prefix(tree_number: str, prefix: str) -> bool:
    return tree_number == prefix or tree_number.startswith(f"{prefix}.")


def matching_category_ids(
    tree_numbers: Iterable[str],
    category_prefixes: dict[str, list[str]],
) -> set[str]:
    matched = set()
    for tree_number in tree_numbers:
        for category_id, prefixes in category_prefixes.items():
            if any(tree_matches_prefix(tree_number, prefix) for prefix in prefixes):
                matched.add(category_id)
    return matched


def percentage(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator * 100, 2)


def summarize_url_types(
    pmids: set[str],
    public_pdf_mapping: dict[str, dict[str, Any]],
) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for pmid in pmids:
        record = public_pdf_mapping.get(pmid)
        if not record:
            continue
        url_type = record.get("successful_url_type") or "unknown"
        counter[str(url_type)] += 1
    return dict(sorted(counter.items()))


def summarize_hosts(
    pmids: set[str],
    public_pdf_mapping: dict[str, dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    counter: Counter[str] = Counter()
    for pmid in pmids:
        record = public_pdf_mapping.get(pmid)
        if not record:
            continue
        url = str(record.get("successful_url") or "")
        host = url.split("/", 3)[2] if "://" in url else "unknown"
        counter[host] += 1
    return [
        {"host": host, "count": count}
        for host, count in counter.most_common(limit)
    ]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Count verified public-PDF availability for selected MeSH tree subcategories."
        ),
    )
    parser.add_argument(
        "--mesh-terms",
        type=Path,
        default=Path(".cache/pubmed_mesh_terms/mesh_terms_by_pmid.jsonl"),
        help="PubMed MeSH terms by PMID.",
    )
    parser.add_argument(
        "--mesh-descriptors",
        type=Path,
        default=Path(".cache/pubmed_mesh_terms/mesh_descriptors.jsonl"),
        help="MeSH descriptor metadata with tree numbers.",
    )
    parser.add_argument(
        "--pmid-index",
        type=Path,
        default=Path(".cache/pubmed_mesh_terms/pmid_publication_index.jsonl"),
        help="PMID publication index with occurrence_count.",
    )
    parser.add_argument(
        "--public-pdf-mapping",
        type=Path,
        default=Path(".cache/openalex_pdf_public_url_probe/pdf_file_mapping.jsonl"),
        help="Verified public PDF mapping from download_openalex_pdfs.py --probe-only.",
    )
    parser.add_argument(
        "--openalex-works",
        type=Path,
        default=Path(".cache/openalex_oa_status/openalex_works_by_pmid.jsonl"),
        help="OpenAlex work metadata JSONL with has_openalex_content_pdf.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            ".cache/pubmed_mesh_tree_categories/"
            "selected_category_public_pdf_counts.json"
        ),
        help="Output JSON file.",
    )
    parser.add_argument(
        "--simple-output",
        type=Path,
        default=Path(
            ".cache/pubmed_mesh_tree_categories/"
            "selected_category_pdf_availability_counts.json"
        ),
        help="Compact JSON with only selected categories and public/OpenAlex PDF counts.",
    )
    parser.add_argument(
        "--host-examples",
        type=int,
        default=10,
        help="Number of top verified public PDF hosts to include per category.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    descriptor_tree_numbers = load_descriptor_tree_numbers(args.mesh_descriptors)
    public_pdf_mapping = load_public_pdf_mapping(args.public_pdf_mapping)
    public_pdf_pmids = set(public_pdf_mapping)
    openalex_content_pdf_pmids = load_openalex_content_pdf_pmids(args.openalex_works)
    occurrence_counts = load_occurrence_counts(args.pmid_index)

    category_prefixes = {
        category["id"]: category["tree_prefixes"]
        for category in DEFAULT_CATEGORIES
    }

    category_pmids: dict[str, set[str]] = {
        category["id"]: set()
        for category in DEFAULT_CATEGORIES
    }
    major_category_pmids: dict[str, set[str]] = {
        category["id"]: set()
        for category in DEFAULT_CATEGORIES
    }
    category_assignment_counts: Counter[str] = Counter()
    major_category_assignment_counts: Counter[str] = Counter()

    mesh_records_seen = 0
    mesh_records_with_terms = 0
    descriptors_missing_tree_metadata = Counter()

    for record in read_jsonl(args.mesh_terms):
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
            descriptor_ui = mesh_term.get("descriptor_ui")
            tree_numbers = descriptor_tree_numbers.get(str(descriptor_ui), [])
            if descriptor_ui and not tree_numbers:
                descriptors_missing_tree_metadata[str(descriptor_ui)] += 1

            term_category_ids = matching_category_ids(tree_numbers, category_prefixes)
            if not term_category_ids:
                continue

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

    category_rows = []
    all_selected_pmids = set()
    all_selected_public_pdf_pmids = set()
    all_selected_major_pmids = set()
    all_selected_major_public_pdf_pmids = set()

    for category in DEFAULT_CATEGORIES:
        category_id = category["id"]
        pmids = category_pmids[category_id]
        major_pmids = major_category_pmids[category_id]
        public_pmids = pmids & public_pdf_pmids
        major_public_pmids = major_pmids & public_pdf_pmids
        openalex_content_pmids = pmids & openalex_content_pdf_pmids
        major_openalex_content_pmids = major_pmids & openalex_content_pdf_pmids

        all_selected_pmids.update(pmids)
        all_selected_public_pdf_pmids.update(public_pmids)
        all_selected_major_pmids.update(major_pmids)
        all_selected_major_public_pdf_pmids.update(major_public_pmids)

        category_rows.append(
            {
                "id": category_id,
                "label": category["label"],
                "tree_prefixes": category["tree_prefixes"],
                "any_mesh_assignment": {
                    "pmid_count": len(pmids),
                    "publication_row_count": sum(
                        occurrence_counts.get(pmid, 0)
                        for pmid in pmids
                    ),
                    "descriptor_assignment_count": category_assignment_counts[category_id],
                    "public_pdf_verified_pmid_count": len(public_pmids),
                    "openalex_api_key_pdf_pmid_count": len(openalex_content_pmids),
                    "public_pdf_verified_publication_row_count": sum(
                        occurrence_counts.get(pmid, 0)
                        for pmid in public_pmids
                    ),
                    "openalex_api_key_pdf_publication_row_count": sum(
                        occurrence_counts.get(pmid, 0)
                        for pmid in openalex_content_pmids
                    ),
                    "public_pdf_verified_percent_of_category_pmids": percentage(
                        len(public_pmids),
                        len(pmids),
                    ),
                    "public_pdf_url_type_counts": summarize_url_types(
                        public_pmids,
                        public_pdf_mapping,
                    ),
                    "top_public_pdf_hosts": summarize_hosts(
                        public_pmids,
                        public_pdf_mapping,
                        args.host_examples,
                    ),
                },
                "major_topic_assignment": {
                    "pmid_count": len(major_pmids),
                    "publication_row_count": sum(
                        occurrence_counts.get(pmid, 0)
                        for pmid in major_pmids
                    ),
                    "descriptor_assignment_count": (
                        major_category_assignment_counts[category_id]
                    ),
                    "public_pdf_verified_pmid_count": len(major_public_pmids),
                    "openalex_api_key_pdf_pmid_count": len(major_openalex_content_pmids),
                    "public_pdf_verified_publication_row_count": sum(
                        occurrence_counts.get(pmid, 0)
                        for pmid in major_public_pmids
                    ),
                    "openalex_api_key_pdf_publication_row_count": sum(
                        occurrence_counts.get(pmid, 0)
                        for pmid in major_openalex_content_pmids
                    ),
                    "public_pdf_verified_percent_of_category_pmids": percentage(
                        len(major_public_pmids),
                        len(major_pmids),
                    ),
                    "public_pdf_url_type_counts": summarize_url_types(
                        major_public_pmids,
                        public_pdf_mapping,
                    ),
                    "top_public_pdf_hosts": summarize_hosts(
                        major_public_pmids,
                        public_pdf_mapping,
                        args.host_examples,
                    ),
                },
            }
        )

    payload = {
        "created_at_epoch": int(time.time()),
        "paths": {
            "mesh_terms": str(args.mesh_terms),
            "mesh_descriptors": str(args.mesh_descriptors),
            "pmid_index": str(args.pmid_index),
            "public_pdf_mapping": str(args.public_pdf_mapping),
            "openalex_works": str(args.openalex_works),
            "output": str(args.output),
            "simple_output": str(args.simple_output),
        },
        "source_counts": {
            "mesh_records_seen": mesh_records_seen,
            "mesh_records_with_terms": mesh_records_with_terms,
            "descriptor_tree_metadata_loaded": len(descriptor_tree_numbers),
            "public_pdf_verified_pmids_loaded": len(public_pdf_pmids),
            "openalex_api_key_pdf_pmids_loaded": len(openalex_content_pdf_pmids),
            "pmid_occurrence_counts_loaded": len(occurrence_counts),
        },
        "selected_categories_summary": {
            "category_count": len(DEFAULT_CATEGORIES),
            "any_mesh_assignment": {
                "unique_pmid_count": len(all_selected_pmids),
                "public_pdf_verified_unique_pmid_count": len(all_selected_public_pdf_pmids),
                "public_pdf_verified_percent": percentage(
                    len(all_selected_public_pdf_pmids),
                    len(all_selected_pmids),
                ),
            },
            "major_topic_assignment": {
                "unique_pmid_count": len(all_selected_major_pmids),
                "public_pdf_verified_unique_pmid_count": (
                    len(all_selected_major_public_pdf_pmids)
                ),
                "public_pdf_verified_percent": percentage(
                    len(all_selected_major_public_pdf_pmids),
                    len(all_selected_major_pmids),
                ),
            },
        },
        "categories": category_rows,
        "notes": {
            "public_pdf_definition": (
                "PMID appears in the verified public PDF mapping produced by "
                "download_openalex_pdfs.py with --public-urls-only --probe-only. "
                "No OpenAlex content/API-key URLs are counted."
            ),
            "category_overlap": (
                "Categories are counted independently. A PMID may appear in multiple "
                "categories when its MeSH descriptors have multiple relevant tree placements."
            ),
            "tree_prefix_matching": (
                "A descriptor is assigned to a category when any of its MeSH tree numbers "
                "equals the configured prefix or is under that prefix."
            ),
        },
        "descriptor_uis_missing_tree_metadata_top": [
            {"descriptor_ui": descriptor_ui, "assignment_count": count}
            for descriptor_ui, count in descriptors_missing_tree_metadata.most_common(20)
        ],
    }
    write_json(args.output, payload)

    simple_payload = {
        "created_at_epoch": payload["created_at_epoch"],
        "paths": {
            "public_pdf_mapping": str(args.public_pdf_mapping),
            "openalex_works": str(args.openalex_works),
            "output": str(args.simple_output),
        },
        "notes": {
            "public_no_api_key_pdf_count": (
                "Count of category PMIDs verified downloadable via public PDF URLs "
                "using --public-urls-only --probe-only."
            ),
            "openalex_api_key_pdf_count": (
                "Count of category PMIDs with has_openalex_content_pdf/matches_oa_content_pdf_filter "
                "in the fetched OpenAlex metadata. Downloading those URLs requires an OpenAlex API key."
            ),
            "openalex_metadata_coverage": (
                "OpenAlex metadata fetch is currently partial because the earlier run stopped at quota."
            ),
        },
        "categories": [
            {
                "id": row["id"],
                "label": row["label"],
                "tree_prefixes": row["tree_prefixes"],
                "public_no_api_key_pdf_count": row["any_mesh_assignment"][
                    "public_pdf_verified_pmid_count"
                ],
                "openalex_api_key_pdf_count": row["any_mesh_assignment"][
                    "openalex_api_key_pdf_pmid_count"
                ],
                "major_topic_public_no_api_key_pdf_count": row["major_topic_assignment"][
                    "public_pdf_verified_pmid_count"
                ],
                "major_topic_openalex_api_key_pdf_count": row["major_topic_assignment"][
                    "openalex_api_key_pdf_pmid_count"
                ],
            }
            for row in category_rows
        ],
    }
    write_json(args.simple_output, simple_payload)

    print(f"wrote={args.output}")
    print(f"wrote_simple={args.simple_output}")
    for row in category_rows:
        any_counts = row["any_mesh_assignment"]
        major_counts = row["major_topic_assignment"]
        print(
            f"{row['id']}: "
            f"public_pdf_pmids={any_counts['public_pdf_verified_pmid_count']} "
            f"openalex_api_key_pdf_pmids={any_counts['openalex_api_key_pdf_pmid_count']}; "
            f"major_public_pdf_pmids={major_counts['public_pdf_verified_pmid_count']} "
            f"major_openalex_api_key_pdf_pmids={major_counts['openalex_api_key_pdf_pmid_count']}"
        )


if __name__ == "__main__":
    main()
