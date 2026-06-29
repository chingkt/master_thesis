from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator

from analyze_cochrane_pubmed_dataset import (
    DEFAULT_TIME_PERIODS,
    is_valid_publication_year,
    parse_year,
    period_label,
    period_sort_key,
    percentage,
)
from count_selected_mesh_category_public_pdfs import (
    DEFAULT_CATEGORIES as SELECTED_CATEGORIES,
    tree_matches_prefix,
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


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def words(text: str | None) -> list[str]:
    if not text:
        return []
    return [part for part in str(text).split() if part.strip()]


def summarize_numbers(values: Iterable[int | float]) -> dict[str, Any]:
    values = sorted(values)
    if not values:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "q1": None,
            "q3": None,
        }
    return {
        "count": len(values),
        "min": values[0],
        "max": values[-1],
        "mean": round(statistics.mean(values), 2),
        "median": round(statistics.median(values), 2),
        "q1": values[round((len(values) - 1) * 0.25)],
        "q3": values[round((len(values) - 1) * 0.75)],
    }


def load_descriptor_tree_numbers(path: Path) -> dict[str, list[str]]:
    descriptor_tree_numbers: dict[str, list[str]] = {}
    for record in read_jsonl(path):
        descriptor_ui = str(record.get("descriptor_ui") or "")
        if not descriptor_ui or record.get("fetch_error"):
            continue
        descriptor_tree_numbers[descriptor_ui] = [
            str(tree_number)
            for tree_number in record.get("tree_numbers", [])
            if tree_number
        ]
    return descriptor_tree_numbers


def load_openalex_pdf_available(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    records_seen = 0
    matched = 0
    for record in read_jsonl(path):
        records_seen += 1
        pmid = str(record.get("pmid") or "").strip()
        if not pmid:
            continue
        if record.get("matched"):
            matched += 1
        if record.get("has_pdf_available"):
            records[pmid] = record
    return records, {
        "openalex_records_seen": records_seen,
        "openalex_matched_records_seen": matched,
        "openalex_pdf_available_pmids": len(records),
    }


def load_public_pdf_mapping(path: Path) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return mapping
    for record in read_jsonl(path):
        pmid = str(record.get("pmid") or "").strip()
        if pmid:
            mapping[pmid] = record
    return mapping


def load_pmid_records(
    path: Path,
    allowed_pmids: set[str],
    max_valid_year: int,
) -> dict[str, dict[str, Any]]:
    pmid_info: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(path):
        pmid = str(record.get("pmid") or "").strip()
        if pmid not in allowed_pmids:
            continue
        publication = record.get("representative_publication") or {}
        occurrences = record.get("occurrences") or []
        year = parse_year(publication.get("year"))
        abstract = publication.get("abstract")
        review_dois = {
            str(occurrence.get("review_doi"))
            for occurrence in occurrences
            if occurrence.get("review_doi")
        }
        included_occurrence_count = sum(
            1 for occurrence in occurrences if occurrence.get("included_in_review")
        )
        pmid_info[pmid] = {
            "pmid": pmid,
            "year": year,
            "valid_year": is_valid_publication_year(year, max_valid_year),
            "period": period_label(year) if is_valid_publication_year(year, max_valid_year) else None,
            "has_abstract": bool(abstract),
            "abstract_word_count": len(words(abstract)),
            "occurrence_count": int(record.get("occurrence_count") or 0),
            "included_occurrence_count": included_occurrence_count,
            "excluded_occurrence_count": len(occurrences) - included_occurrence_count,
            "review_count": len(review_dois),
            "title": publication.get("title"),
            "journal": publication.get("journal"),
            "doi": publication.get("doi"),
            "source_type": publication.get("source_type"),
        }
    return pmid_info


def matching_categories(
    tree_numbers: Iterable[str],
    category_prefixes: dict[str, list[str]],
) -> set[str]:
    matches = set()
    for tree_number in tree_numbers:
        for category_id, prefixes in category_prefixes.items():
            if any(tree_matches_prefix(tree_number, prefix) for prefix in prefixes):
                matches.add(category_id)
    return matches


def load_mesh_category_profiles(
    mesh_terms_path: Path,
    mesh_descriptors_path: Path,
    allowed_pmids: set[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    descriptor_tree_numbers = load_descriptor_tree_numbers(mesh_descriptors_path)
    category_prefixes = {
        category["id"]: category["tree_prefixes"]
        for category in SELECTED_CATEGORIES
    }
    profiles: dict[str, dict[str, Any]] = {}
    records_seen = 0
    allowed_records_seen = 0
    missing_descriptor_tree_metadata = Counter()

    for record in read_jsonl(mesh_terms_path):
        records_seen += 1
        pmid = str(record.get("pmid") or "").strip()
        if pmid not in allowed_pmids:
            continue
        allowed_records_seen += 1
        any_categories = set()
        major_categories = set()
        selected_descriptor_names: defaultdict[str, set[str]] = defaultdict(set)
        selected_major_descriptor_names: defaultdict[str, set[str]] = defaultdict(set)
        mesh_terms = record.get("mesh_terms") or []
        qualifier_count = 0
        major_qualifier_count = 0
        major_descriptor_count = 0

        for mesh_term in mesh_terms:
            descriptor_ui = str(mesh_term.get("descriptor_ui") or "")
            descriptor_name = str(mesh_term.get("descriptor_name") or descriptor_ui)
            tree_numbers = descriptor_tree_numbers.get(descriptor_ui, [])
            if descriptor_ui and not tree_numbers:
                missing_descriptor_tree_metadata[descriptor_ui] += 1
            term_categories = matching_categories(tree_numbers, category_prefixes)
            is_major = bool(mesh_term.get("major_topic"))
            qualifiers = mesh_term.get("qualifiers") or []
            qualifier_count += len(qualifiers)
            major_qualifier_count += sum(
                1 for qualifier in qualifiers if qualifier.get("major_topic")
            )
            major_descriptor_count += int(is_major)
            any_categories.update(term_categories)
            if is_major:
                major_categories.update(term_categories)
            for category_id in term_categories:
                selected_descriptor_names[category_id].add(descriptor_name)
                if is_major:
                    selected_major_descriptor_names[category_id].add(descriptor_name)

        profiles[pmid] = {
            "category_ids": sorted(any_categories),
            "major_category_ids": sorted(major_categories),
            "mesh_term_count": len(mesh_terms),
            "major_descriptor_count": major_descriptor_count,
            "qualifier_count": qualifier_count,
            "major_qualifier_count": major_qualifier_count,
            "selected_descriptor_names": {
                category_id: sorted(names)
                for category_id, names in selected_descriptor_names.items()
            },
            "selected_major_descriptor_names": {
                category_id: sorted(names)
                for category_id, names in selected_major_descriptor_names.items()
            },
        }

    return profiles, {
        "descriptor_tree_metadata_loaded": len(descriptor_tree_numbers),
        "mesh_records_seen": records_seen,
        "mesh_records_seen_in_pdf_available_subset": allowed_records_seen,
        "missing_descriptor_tree_metadata_top": [
            {"descriptor_ui": descriptor_ui, "count": count}
            for descriptor_ui, count in missing_descriptor_tree_metadata.most_common(20)
        ],
    }


def category_rows(
    selected_records: list[dict[str, Any]],
    category_labels: dict[str, str],
) -> list[dict[str, Any]]:
    rows = []
    for category_id, category_label in category_labels.items():
        records = [
            record
            for record in selected_records
            if category_id in record["category_ids"]
        ]
        major_records = [
            record
            for record in selected_records
            if category_id in record["major_category_ids"]
        ]
        valid_years = [record["year"] for record in records if record["valid_year"]]
        abstract_word_counts = [
            record["abstract_word_count"]
            for record in records
            if record["has_abstract"]
        ]
        occurrence_counts = [record["occurrence_count"] for record in records]
        public_count = sum(1 for record in records if record["has_public_no_key_pdf"])
        content_count = sum(1 for record in records if record["has_openalex_content_pdf"])
        rows.append(
            {
                "category_id": category_id,
                "category_name": category_label,
                "unique_pmid_count": len(records),
                "major_topic_unique_pmid_count": len(major_records),
                "valid_year_count": len(valid_years),
                "year_min": min(valid_years) if valid_years else None,
                "year_median": round(statistics.median(valid_years), 2) if valid_years else None,
                "year_max": max(valid_years) if valid_years else None,
                "with_abstract_count": sum(1 for record in records if record["has_abstract"]),
                "abstract_coverage_percent": percentage(
                    sum(1 for record in records if record["has_abstract"]),
                    len(records),
                ),
                "abstract_word_count_median": (
                    round(statistics.median(abstract_word_counts), 2)
                    if abstract_word_counts
                    else None
                ),
                "occurrence_weighted_count": sum(occurrence_counts),
                "median_occurrence_count": (
                    round(statistics.median(occurrence_counts), 2)
                    if occurrence_counts
                    else None
                ),
                "multi_category_pmid_count": sum(
                    1 for record in records if len(record["category_ids"]) > 1
                ),
                "multi_category_percent": percentage(
                    sum(1 for record in records if len(record["category_ids"]) > 1),
                    len(records),
                ),
                "open_access_count": sum(1 for record in records if record["is_oa"]),
                "open_access_percent": percentage(
                    sum(1 for record in records if record["is_oa"]),
                    len(records),
                ),
                "openalex_content_pdf_count": content_count,
                "openalex_content_pdf_percent": percentage(content_count, len(records)),
                "public_no_key_pdf_count": public_count,
                "public_no_key_pdf_percent": percentage(public_count, len(records)),
                "public_no_key_and_openalex_content_pdf_count": sum(
                    1
                    for record in records
                    if record["has_public_no_key_pdf"]
                    and record["has_openalex_content_pdf"]
                ),
            }
        )
    return rows


def period_rows(
    selected_records: list[dict[str, Any]],
    category_labels: dict[str, str],
) -> list[dict[str, Any]]:
    valid_records = [record for record in selected_records if record["valid_year"]]
    selected_period_totals = Counter(record["period"] for record in valid_records)
    category_totals = Counter()
    category_period_counts: defaultdict[tuple[str, str], int] = defaultdict(int)
    for record in valid_records:
        for category_id in record["category_ids"]:
            category_totals[category_id] += 1
            category_period_counts[(record["period"], category_id)] += 1

    rows = []
    for period in sorted(selected_period_totals, key=period_sort_key):
        for category_id, category_name in category_labels.items():
            count = category_period_counts.get((period, category_id), 0)
            rows.append(
                {
                    "period": period,
                    "category_id": category_id,
                    "category_name": category_name,
                    "unique_pmid_count": count,
                    "percent_of_selected_period_pmids": percentage(
                        count,
                        selected_period_totals[period],
                    ),
                    "percent_of_category_pmids": percentage(
                        count,
                        category_totals[category_id],
                    ),
                    "selected_period_total_unique_pmids": selected_period_totals[period],
                    "category_total_unique_pmids": category_totals[category_id],
                }
            )
    return rows


def overlap_rows(
    selected_records: list[dict[str, Any]],
    category_labels: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    category_pmids = {
        category_id: {
            record["pmid"]
            for record in selected_records
            if category_id in record["category_ids"]
        }
        for category_id in category_labels
    }
    matrix_rows = []
    pair_rows = []
    for row_category_id, row_category_name in category_labels.items():
        row = {
            "category_id": row_category_id,
            "category_name": row_category_name,
        }
        row_pmids = category_pmids[row_category_id]
        for column_category_id in category_labels:
            row[column_category_id] = len(row_pmids & category_pmids[column_category_id])
        matrix_rows.append(row)

    category_ids = list(category_labels)
    for index, left_id in enumerate(category_ids):
        for right_id in category_ids[index + 1 :]:
            left = category_pmids[left_id]
            right = category_pmids[right_id]
            intersection = len(left & right)
            union = len(left | right)
            pair_rows.append(
                {
                    "left_category_id": left_id,
                    "left_category_name": category_labels[left_id],
                    "right_category_id": right_id,
                    "right_category_name": category_labels[right_id],
                    "intersection_unique_pmid_count": intersection,
                    "union_unique_pmid_count": union,
                    "jaccard_percent": percentage(intersection, union),
                    "percent_of_left": percentage(intersection, len(left)),
                    "percent_of_right": percentage(intersection, len(right)),
                }
            )
    return matrix_rows, pair_rows


def top_rows_by_counter(
    counter: Counter[str],
    key_name: str,
    count_name: str,
    limit: int,
) -> list[dict[str, Any]]:
    return [
        {key_name: key, count_name: count}
        for key, count in counter.most_common(limit)
    ]


def descriptor_rows(
    selected_records: list[dict[str, Any]],
    category_labels: dict[str, str],
    limit_per_category: int,
) -> list[dict[str, Any]]:
    counters: dict[str, Counter[str]] = {
        category_id: Counter()
        for category_id in category_labels
    }
    major_counters: dict[str, Counter[str]] = {
        category_id: Counter()
        for category_id in category_labels
    }
    for record in selected_records:
        for category_id, descriptor_names in record["selected_descriptor_names"].items():
            counters[category_id].update(descriptor_names)
        for category_id, descriptor_names in record[
            "selected_major_descriptor_names"
        ].items():
            major_counters[category_id].update(descriptor_names)

    rows = []
    for category_id, category_name in category_labels.items():
        top_descriptor_names = {
            descriptor_name
            for descriptor_name, _count in counters[category_id].most_common(
                limit_per_category
            )
        }
        top_descriptor_names.update(
            descriptor_name
            for descriptor_name, _count in major_counters[category_id].most_common(
                limit_per_category
            )
        )
        for descriptor_name in sorted(
            top_descriptor_names,
            key=lambda value: (
                -counters[category_id][value],
                value.lower(),
            ),
        ):
            rows.append(
                {
                    "category_id": category_id,
                    "category_name": category_name,
                    "descriptor_name": descriptor_name,
                    "unique_pmid_count": counters[category_id][descriptor_name],
                    "major_topic_unique_pmid_count": major_counters[category_id][
                        descriptor_name
                    ],
                }
            )
    return rows


def make_record_rows(
    pmid_info: dict[str, dict[str, Any]],
    mesh_profiles: dict[str, dict[str, Any]],
    openalex_records: dict[str, dict[str, Any]],
    public_pdf_mapping: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for pmid, profile in mesh_profiles.items():
        category_ids = profile["category_ids"]
        if not category_ids:
            continue
        info = pmid_info.get(pmid)
        openalex_record = openalex_records.get(pmid)
        if not info or not openalex_record:
            continue
        public_pdf_record = public_pdf_mapping.get(pmid)
        rows.append(
            {
                **info,
                "category_ids": category_ids,
                "major_category_ids": profile["major_category_ids"],
                "mesh_term_count": profile["mesh_term_count"],
                "major_descriptor_count": profile["major_descriptor_count"],
                "qualifier_count": profile["qualifier_count"],
                "major_qualifier_count": profile["major_qualifier_count"],
                "selected_descriptor_names": profile["selected_descriptor_names"],
                "selected_major_descriptor_names": profile[
                    "selected_major_descriptor_names"
                ],
                "openalex_id": openalex_record.get("openalex_id"),
                "is_oa": bool(openalex_record.get("is_oa")),
                "oa_status": openalex_record.get("oa_status"),
                "has_openalex_content_pdf": bool(
                    openalex_record.get("has_openalex_content_pdf")
                    or openalex_record.get("matches_oa_content_pdf_filter")
                ),
                "has_any_pdf_url": bool(openalex_record.get("has_any_pdf_url")),
                "has_public_no_key_pdf": pmid in public_pdf_mapping,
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
                "content_pdf_url": openalex_record.get("content_pdf_url"),
                "primary_pdf_url": openalex_record.get("primary_pdf_url"),
            }
        )
    return sorted(rows, key=lambda row: row["pmid"])


def category_axis_labels() -> dict[str, str]:
    labels = {}
    for category in SELECTED_CATEGORIES:
        category_id = str(category["id"])
        label = str(category["label"])
        prefixes = category.get("tree_prefixes") or []
        if len(prefixes) == 1:
            suffix = f" ({prefixes[0]})"
            label = f"{label.removesuffix(suffix)}{suffix}"
        labels[category_id] = label
    return labels


def plot_category_period_heatmap(
    path: Path,
    rows: list[dict[str, Any]],
    category_labels: dict[str, str],
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", ".cache/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    periods = sorted({row["period"] for row in rows}, key=period_sort_key)
    categories = list(category_labels)
    axis_labels = category_axis_labels()
    lookup = {
        (row["period"], row["category_id"]): int(row["unique_pmid_count"])
        for row in rows
    }
    matrix = [
        [lookup.get((period, category_id), 0) for period in periods]
        for category_id in categories
    ]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    image = ax.imshow(matrix, aspect="auto", cmap="YlGnBu")
    ax.set_title("Selected PDF-Available PMIDs by Category and Period")
    ax.set_xticks(range(len(periods)), labels=periods, rotation=45, ha="right")
    ax.set_yticks(
        range(len(categories)),
        labels=[
            axis_labels.get(category_id, category_labels[category_id])
            for category_id in categories
        ],
    )
    for y, matrix_row in enumerate(matrix):
        for x, value in enumerate(matrix_row):
            if value:
                ax.text(x, y, str(value), ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="Unique PMID count")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_category_year_lines(
    path: Path,
    selected_records: list[dict[str, Any]],
    category_labels: dict[str, str],
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", ".cache/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counters: dict[str, Counter[int]] = {
        category_id: Counter()
        for category_id in category_labels
    }
    for record in selected_records:
        if not record["valid_year"]:
            continue
        for category_id in record["category_ids"]:
            counters[category_id][record["year"]] += 1

    fig, ax = plt.subplots(figsize=(14, 5))
    for category_id, category_name in category_labels.items():
        years = sorted(counters[category_id])
        values = [counters[category_id][year] for year in years]
        ax.plot(years, values, label=category_name, linewidth=1.8)
    ax.set_title("Selected PDF-Available PMIDs by Publication Year")
    ax.set_xlabel("Publication year")
    ax.set_ylabel("Unique PMID count")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Focused analysis for selected MeSH categories restricted to PMIDs "
            "with OpenAlex PDF availability."
        ),
    )
    parser.add_argument(
        "--pmid-records",
        type=Path,
        default=Path(".cache/cochrane_pmid_dataset/pmid_records_by_pmid.jsonl"),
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
        "--output-dir",
        type=Path,
        default=Path(".cache/cochrane_pubmed_selected_pdf_available_analysis"),
    )
    parser.add_argument("--max-valid-year", type=int, default=2026)
    parser.add_argument("--top-descriptors-per-category", type=int, default=25)
    parser.add_argument("--top-journals-per-category", type=int, default=15)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    started_at = time.monotonic()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    category_labels = {
        category["id"]: category["label"]
        for category in SELECTED_CATEGORIES
    }
    openalex_records, openalex_stats = load_openalex_pdf_available(args.openalex_works)
    pdf_available_pmids = set(openalex_records)
    public_pdf_mapping = load_public_pdf_mapping(args.public_pdf_mapping)
    pmid_info = load_pmid_records(
        args.pmid_records,
        pdf_available_pmids,
        args.max_valid_year,
    )
    mesh_profiles, mesh_stats = load_mesh_category_profiles(
        args.mesh_terms,
        args.mesh_descriptors,
        pdf_available_pmids,
    )
    selected_records = make_record_rows(
        pmid_info,
        mesh_profiles,
        openalex_records,
        public_pdf_mapping,
    )
    selected_pmids = {record["pmid"] for record in selected_records}
    selected_valid_records = [
        record for record in selected_records if record["valid_year"]
    ]

    categories = category_rows(selected_records, category_labels)
    periods = period_rows(selected_records, category_labels)
    overlap_matrix, overlap_pairs = overlap_rows(selected_records, category_labels)
    descriptors = descriptor_rows(
        selected_records,
        category_labels,
        args.top_descriptors_per_category,
    )
    journal_rows = []
    for category_id, category_name in category_labels.items():
        counter = Counter(
            record["journal"] or "unknown"
            for record in selected_records
            if category_id in record["category_ids"]
        )
        for journal, count in counter.most_common(args.top_journals_per_category):
            journal_rows.append(
                {
                    "category_id": category_id,
                    "category_name": category_name,
                    "journal": journal,
                    "unique_pmid_count": count,
                }
            )

    public_url_type_counts = Counter(
        record["public_pdf_url_type"] or "not_public_no_key"
        for record in selected_records
    )
    oa_status_counts = Counter(
        record["oa_status"] or "unknown"
        for record in selected_records
    )
    category_count_distribution = Counter(
        str(len(record["category_ids"]))
        for record in selected_records
    )

    record_index_path = args.output_dir / "selected_pdf_available_records.jsonl"
    write_jsonl(record_index_path, selected_records)
    write_csv(
        args.output_dir / "category_summary.csv",
        categories,
        [
            "category_id",
            "category_name",
            "unique_pmid_count",
            "major_topic_unique_pmid_count",
            "valid_year_count",
            "year_min",
            "year_median",
            "year_max",
            "with_abstract_count",
            "abstract_coverage_percent",
            "abstract_word_count_median",
            "occurrence_weighted_count",
            "median_occurrence_count",
            "multi_category_pmid_count",
            "multi_category_percent",
            "open_access_count",
            "open_access_percent",
            "openalex_content_pdf_count",
            "openalex_content_pdf_percent",
            "public_no_key_pdf_count",
            "public_no_key_pdf_percent",
            "public_no_key_and_openalex_content_pdf_count",
        ],
    )
    write_csv(
        args.output_dir / "category_by_period.csv",
        periods,
        [
            "period",
            "category_id",
            "category_name",
            "unique_pmid_count",
            "percent_of_selected_period_pmids",
            "percent_of_category_pmids",
            "selected_period_total_unique_pmids",
            "category_total_unique_pmids",
        ],
    )
    write_csv(
        args.output_dir / "category_overlap_matrix.csv",
        overlap_matrix,
        ["category_id", "category_name", *category_labels.keys()],
    )
    write_csv(
        args.output_dir / "category_overlap_pairs.csv",
        overlap_pairs,
        [
            "left_category_id",
            "left_category_name",
            "right_category_id",
            "right_category_name",
            "intersection_unique_pmid_count",
            "union_unique_pmid_count",
            "jaccard_percent",
            "percent_of_left",
            "percent_of_right",
        ],
    )
    write_csv(
        args.output_dir / "top_mesh_descriptors_by_category.csv",
        descriptors,
        [
            "category_id",
            "category_name",
            "descriptor_name",
            "unique_pmid_count",
            "major_topic_unique_pmid_count",
        ],
    )
    write_csv(
        args.output_dir / "top_journals_by_category.csv",
        journal_rows,
        ["category_id", "category_name", "journal", "unique_pmid_count"],
    )
    plot_category_period_heatmap(
        args.output_dir / "category_by_period_heatmap.png",
        periods,
        category_labels,
    )
    plot_category_year_lines(
        args.output_dir / "category_year_lines.png",
        selected_records,
        category_labels,
    )

    summary = {
        "created_at_epoch": int(time.time()),
        "elapsed_seconds": round(time.monotonic() - started_at, 3),
        "paths": {
            "pmid_records": str(args.pmid_records),
            "mesh_terms": str(args.mesh_terms),
            "mesh_descriptors": str(args.mesh_descriptors),
            "openalex_works": str(args.openalex_works),
            "public_pdf_mapping": str(args.public_pdf_mapping),
            "output_dir": str(args.output_dir),
            "record_index": str(record_index_path),
        },
        "scope": {
            "pdf_available_definition": (
                "OpenAlex work rows where has_pdf_available is true. This includes "
                "public OA PDF URLs and OpenAlex content PDFs; not all are verified "
                "publicly downloadable without an API key."
            ),
            "selected_categories": [
                {
                    "category_id": category["id"],
                    "category_name": category["label"],
                    "tree_prefixes": category["tree_prefixes"],
                }
                for category in SELECTED_CATEGORIES
            ],
            "category_counting": (
                "Selected categories are multi-label. A PMID can count in more than "
                "one category; union counts are deduplicated by PMID."
            ),
        },
        "counts": {
            **openalex_stats,
            **mesh_stats,
            "pmid_records_loaded_in_pdf_available_subset": len(pmid_info),
            "selected_pdf_available_unique_pmids": len(selected_records),
            "selected_pdf_available_valid_year_pmids": len(selected_valid_records),
            "selected_pdf_available_with_abstract_pmids": sum(
                1 for record in selected_records if record["has_abstract"]
            ),
            "selected_pdf_available_public_no_key_pmids": sum(
                1 for record in selected_records if record["has_public_no_key_pdf"]
            ),
            "selected_pdf_available_openalex_content_pdf_pmids": sum(
                1 for record in selected_records if record["has_openalex_content_pdf"]
            ),
            "selected_pdf_available_open_access_pmids": sum(
                1 for record in selected_records if record["is_oa"]
            ),
            "selected_pdf_available_occurrence_weighted_count": sum(
                record["occurrence_count"] for record in selected_records
            ),
            "selected_pdf_available_missing_year_pmids": sum(
                1 for record in selected_records if not record["valid_year"]
            ),
        },
        "coverage": {
            "selected_as_percent_of_pdf_available_pmids": percentage(
                len(selected_records),
                len(pdf_available_pmids),
            ),
            "abstract_coverage_percent": percentage(
                sum(1 for record in selected_records if record["has_abstract"]),
                len(selected_records),
            ),
            "public_no_key_pdf_percent": percentage(
                sum(1 for record in selected_records if record["has_public_no_key_pdf"]),
                len(selected_records),
            ),
            "openalex_content_pdf_percent": percentage(
                sum(
                    1
                    for record in selected_records
                    if record["has_openalex_content_pdf"]
                ),
                len(selected_records),
            ),
            "open_access_percent": percentage(
                sum(1 for record in selected_records if record["is_oa"]),
                len(selected_records),
            ),
        },
        "time_periods": DEFAULT_TIME_PERIODS,
        "publication_year_statistics": summarize_numbers(
            record["year"] for record in selected_valid_records
        ),
        "abstract_word_count_statistics": summarize_numbers(
            record["abstract_word_count"]
            for record in selected_records
            if record["has_abstract"]
        ),
        "occurrence_count_statistics": summarize_numbers(
            record["occurrence_count"] for record in selected_records
        ),
        "mesh_complexity_statistics": {
            "mesh_term_count": summarize_numbers(
                record["mesh_term_count"] for record in selected_records
            ),
            "major_descriptor_count": summarize_numbers(
                record["major_descriptor_count"] for record in selected_records
            ),
            "qualifier_count": summarize_numbers(
                record["qualifier_count"] for record in selected_records
            ),
            "major_qualifier_count": summarize_numbers(
                record["major_qualifier_count"] for record in selected_records
            ),
        },
        "category_summary": categories,
        "category_overlap_pairs": overlap_pairs,
        "category_count_distribution": dict(
            sorted(category_count_distribution.items(), key=lambda row: int(row[0]))
        ),
        "oa_status_counts": dict(oa_status_counts.most_common()),
        "public_url_type_counts": dict(public_url_type_counts.most_common()),
        "top_public_url_types": top_rows_by_counter(
            public_url_type_counts,
            "url_type",
            "unique_pmid_count",
            20,
        ),
        "suggested_stratification": {
            "primary": (
                "Use category x publication period cells from category_by_period.csv. "
                "Because categories are multi-label, draw samples by PMID and track "
                "all category memberships."
            ),
            "pdf_route": (
                "Within each category/time cell, preserve the mix of public-no-key "
                "PDFs and OpenAlex-content PDFs when possible."
            ),
            "leakage_control": (
                "Split on unique PMID first. If using review context, additionally "
                "check review_doi overlap through the occurrence metadata."
            ),
        },
    }
    write_json(args.output_dir / "summary.json", summary)

    print(f"wrote_dir={args.output_dir}")
    print(f"selected_pdf_available_unique_pmids={len(selected_records)}")
    print(f"selected_pdf_available_valid_year_pmids={len(selected_valid_records)}")
    print(
        "selected_pdf_available_public_no_key_pmids="
        f"{summary['counts']['selected_pdf_available_public_no_key_pmids']}"
    )
    print(
        "selected_pdf_available_openalex_content_pdf_pmids="
        f"{summary['counts']['selected_pdf_available_openalex_content_pdf_pmids']}"
    )


if __name__ == "__main__":
    main()
