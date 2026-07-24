from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator

from count_selected_mesh_category_public_pdfs import (
    DEFAULT_CATEGORIES as SELECTED_CATEGORIES,
    tree_matches_prefix,
)


MESH_TOP_LEVEL_CATEGORIES = {
    "A": "Anatomy",
    "B": "Organisms",
    "C": "Diseases",
    "D": "Chemicals and Drugs",
    "E": "Analytical, Diagnostic and Therapeutic Techniques and Equipment",
    "F": "Psychiatry and Psychology",
    "G": "Phenomena and Processes",
    "H": "Disciplines and Occupations",
    "I": "Anthropology, Education, Sociology and Social Phenomena",
    "J": "Technology, Industry, and Agriculture",
    "K": "Humanities",
    "L": "Information Science",
    "M": "Named Groups",
    "N": "Health Care",
    "V": "Publication Characteristics",
    "X": "Check Tags",
    "Z": "Geographicals",
}

DEFAULT_TIME_PERIODS = [
    ("pre_1980", None, 1979),
    ("1980_1989", 1980, 1989),
    ("1990_1999", 1990, 1999),
    ("2000_2004", 2000, 2004),
    ("2005_2009", 2005, 2009),
    ("2010_2014", 2010, 2014),
    ("2015_2019", 2015, 2019),
    ("2020_2026", 2020, 2026),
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


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_year(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not text:
        return None
    match = re.search(r"\d{4}", text)
    return int(match.group(0)) if match else None


def is_valid_publication_year(year: int | None, max_year: int) -> bool:
    return year is not None and 1800 <= year <= max_year


def decade_label(year: int) -> str:
    start = year // 10 * 10
    return f"{start}s"


def period_label(year: int) -> str:
    for label, start, end in DEFAULT_TIME_PERIODS:
        if start is None and year <= end:
            return label
        if end is None and year >= start:
            return label
        if start is not None and end is not None and start <= year <= end:
            return label
    return f"post_{DEFAULT_TIME_PERIODS[-1][2]}"


def period_sort_key(label: str) -> int:
    labels = [row[0] for row in DEFAULT_TIME_PERIODS]
    if label in labels:
        return labels.index(label)
    if label.endswith("s") and label[:-1].isdigit():
        return int(label[:-1])
    return 9999


def percentage(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator * 100, 2)


def weighted_mean(counter: Counter[int]) -> float | None:
    total_weight = sum(counter.values())
    if total_weight == 0:
        return None
    return round(sum(year * count for year, count in counter.items()) / total_weight, 2)


def weighted_percentile(counter: Counter[int], fraction: float) -> int | None:
    total_weight = sum(counter.values())
    if total_weight == 0:
        return None
    threshold = total_weight * fraction
    cumulative = 0
    for year, count in sorted(counter.items()):
        cumulative += count
        if cumulative >= threshold:
            return year
    return max(counter)


def summarize_years(years: list[int], weighted_counter: Counter[int]) -> dict[str, Any]:
    if not years:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "q1": None,
            "q3": None,
            "weighted_mean": None,
            "weighted_median": None,
            "weighted_q1": None,
            "weighted_q3": None,
        }
    sorted_years = sorted(years)
    return {
        "count": len(years),
        "min": min(sorted_years),
        "max": max(sorted_years),
        "mean": round(statistics.mean(sorted_years), 2),
        "median": int(statistics.median(sorted_years)),
        "q1": sorted_years[round((len(sorted_years) - 1) * 0.25)],
        "q3": sorted_years[round((len(sorted_years) - 1) * 0.75)],
        "weighted_mean": weighted_mean(weighted_counter),
        "weighted_median": weighted_percentile(weighted_counter, 0.5),
        "weighted_q1": weighted_percentile(weighted_counter, 0.25),
        "weighted_q3": weighted_percentile(weighted_counter, 0.75),
    }


def load_pmid_years(
    path: Path,
    max_year: int,
    allowed_pmids: set[str] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    pmids: dict[str, dict[str, Any]] = {}
    invalid_examples = []
    missing_year = 0
    invalid_past = 0
    invalid_future = 0
    skipped_by_filter = 0
    for record in read_jsonl(path):
        pmid = str(record.get("pmid") or "").strip()
        if allowed_pmids is not None and pmid not in allowed_pmids:
            skipped_by_filter += 1
            continue
        publication = record.get("representative_publication") or {}
        year = parse_year(publication.get("year"))
        occurrence_count = int(record.get("occurrence_count") or 0)
        valid_year = is_valid_publication_year(year, max_year)
        if not valid_year:
            if year is None:
                missing_year += 1
            elif year < 1800:
                invalid_past += 1
            else:
                invalid_future += 1
            if len(invalid_examples) < 20:
                invalid_examples.append(
                    {
                        "pmid": pmid,
                        "year": year,
                        "title": publication.get("title"),
                    }
                )
        pmids[pmid] = {
            "pmid": pmid,
            "year": year,
            "valid_year": valid_year,
            "occurrence_count": occurrence_count,
            "has_abstract": bool(publication.get("abstract")),
            "title": publication.get("title"),
            "doi": publication.get("doi"),
            "journal": publication.get("journal"),
        }
    return pmids, {
        "skipped_by_pmid_filter": skipped_by_filter,
        "missing_year": missing_year,
        "invalid_past_year": invalid_past,
        "invalid_future_year": invalid_future,
        "invalid_year_examples": invalid_examples,
    }


def load_allowed_pmids(
    path: Path | None,
    field: str,
) -> tuple[set[str] | None, dict[str, Any]]:
    if path is None:
        return None, {
            "pmid_filter_path": None,
            "pmid_filter_field": None,
            "pmid_filter_records_seen": None,
            "pmids_allowed": None,
        }
    allowed = set()
    records_seen = 0
    for record in read_jsonl(path):
        records_seen += 1
        pmid = str(record.get("pmid") or "").strip()
        if not pmid:
            continue
        if record.get(field):
            allowed.add(pmid)
    return allowed, {
        "pmid_filter_path": str(path),
        "pmid_filter_field": field,
        "pmid_filter_records_seen": records_seen,
        "pmids_allowed": len(allowed),
    }


def make_year_count_rows(
    unique_counter: Counter[int],
    occurrence_counter: Counter[int],
) -> list[dict[str, Any]]:
    years = sorted(set(unique_counter) | set(occurrence_counter))
    return [
        {
            "publication_year": year,
            "unique_pmid_count": unique_counter.get(year, 0),
            "occurrence_weighted_count": occurrence_counter.get(year, 0),
        }
        for year in years
    ]


def make_period_count_rows(
    pmids: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    period_unique = Counter()
    period_occurrence = Counter()
    period_with_abstract = Counter()
    for info in pmids.values():
        if not info["valid_year"]:
            continue
        label = period_label(info["year"])
        period_unique[label] += 1
        period_occurrence[label] += info["occurrence_count"]
        period_with_abstract[label] += int(info["has_abstract"])
    rows = []
    for label in sorted(period_unique, key=period_sort_key):
        rows.append(
            {
                "period": label,
                "unique_pmid_count": period_unique[label],
                "occurrence_weighted_count": period_occurrence[label],
                "unique_pmids_with_abstract": period_with_abstract[label],
                "abstract_coverage_percent": percentage(
                    period_with_abstract[label],
                    period_unique[label],
                ),
            }
        )
    return rows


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


def selected_category_matches(
    tree_numbers: Iterable[str],
    selected_prefixes: dict[str, list[str]],
) -> set[str]:
    matched = set()
    for tree_number in tree_numbers:
        for category_id, prefixes in selected_prefixes.items():
            if any(tree_matches_prefix(tree_number, prefix) for prefix in prefixes):
                matched.add(category_id)
    return matched


def add_count(
    counter: dict[tuple[str, str], int],
    period: str,
    category: str,
    value: int,
) -> None:
    counter[(period, category)] += value


def build_category_rows(
    counter: dict[tuple[str, str], int],
    period_totals: Counter[str],
    categories: dict[str, str],
    category_key_name: str,
) -> list[dict[str, Any]]:
    rows = []
    for period in sorted(period_totals, key=period_sort_key):
        for category_id, category_name in sorted(categories.items()):
            count = counter.get((period, category_id), 0)
            rows.append(
                {
                    "period": period,
                    category_key_name: category_id,
                    "category_name": category_name,
                    "unique_pmid_count": count,
                    "percent_of_period_pmids": percentage(
                        count,
                        period_totals[period],
                    ),
                    "period_total_unique_pmids": period_totals[period],
                }
            )
    return rows


def analyze_top_level_and_second_level_categories(
    tree_category_counts_path: Path,
    pmid_info: dict[str, dict[str, Any]],
    top_n_second_level: int,
) -> dict[str, Any]:
    period_totals = Counter()
    top_any_counts: defaultdict[tuple[str, str], int] = defaultdict(int)
    top_major_counts: defaultdict[tuple[str, str], int] = defaultdict(int)
    second_any_counts: defaultdict[tuple[str, str], int] = defaultdict(int)
    second_major_counts: defaultdict[tuple[str, str], int] = defaultdict(int)
    top_overall = Counter()
    second_overall = Counter()
    second_names: dict[str, str] = {}
    top_names = dict(MESH_TOP_LEVEL_CATEGORIES)
    records_seen = 0
    records_with_valid_year = 0
    records_with_mesh = 0

    for record in read_jsonl(tree_category_counts_path):
        records_seen += 1
        pmid = str(record.get("pmid") or "").strip()
        info = pmid_info.get(pmid)
        if not info or not info["valid_year"]:
            continue
        records_with_valid_year += 1
        period = period_label(info["year"])
        period_totals[period] += 1

        top_categories = record.get("tree_categories") or []
        second_categories = record.get("tree_second_level_categories") or []
        if top_categories or second_categories:
            records_with_mesh += 1

        for category in top_categories:
            code = str(category.get("category_code") or "")
            if not code:
                continue
            top_names.setdefault(code, category.get("category_name") or code)
            add_count(top_any_counts, period, code, 1)
            top_overall[code] += 1
            if int(category.get("major_topic_assignment_count") or 0) > 0:
                add_count(top_major_counts, period, code, 1)

        for category in second_categories:
            code = str(category.get("second_level_code") or "")
            if not code:
                continue
            second_names.setdefault(
                code,
                f"{code} ({category.get('top_category_name') or category.get('top_category_code')})",
            )
            add_count(second_any_counts, period, code, 1)
            second_overall[code] += 1
            if int(category.get("major_topic_assignment_count") or 0) > 0:
                add_count(second_major_counts, period, code, 1)

    top_second = {
        code: second_names.get(code, code)
        for code, _count in second_overall.most_common(top_n_second_level)
    }
    return {
        "period_totals": period_totals,
        "top_level_any_rows": build_category_rows(
            top_any_counts,
            period_totals,
            top_names,
            "category_code",
        ),
        "top_level_major_rows": build_category_rows(
            top_major_counts,
            period_totals,
            top_names,
            "category_code",
        ),
        "second_level_any_rows": build_category_rows(
            second_any_counts,
            period_totals,
            top_second,
            "second_level_code",
        ),
        "second_level_major_rows": build_category_rows(
            second_major_counts,
            period_totals,
            top_second,
            "second_level_code",
        ),
        "top_level_overall": [
            {
                "category_code": code,
                "category_name": top_names.get(code, code),
                "unique_pmid_count": count,
            }
            for code, count in top_overall.most_common()
        ],
        "second_level_overall_top": [
            {
                "second_level_code": code,
                "category_name": second_names.get(code, code),
                "unique_pmid_count": count,
            }
            for code, count in second_overall.most_common(top_n_second_level)
        ],
        "source_counts": {
            "mesh_category_records_seen": records_seen,
            "records_with_valid_year": records_with_valid_year,
            "records_with_mesh_or_tree_category": records_with_mesh,
        },
    }


def analyze_selected_categories(
    mesh_terms_path: Path,
    mesh_descriptors_path: Path,
    pmid_info: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    descriptor_tree_numbers = load_descriptor_tree_numbers(mesh_descriptors_path)
    selected_prefixes = {
        category["id"]: category["tree_prefixes"]
        for category in SELECTED_CATEGORIES
    }
    selected_names = {
        category["id"]: category["label"]
        for category in SELECTED_CATEGORIES
    }
    period_totals = Counter(
        period_label(info["year"])
        for info in pmid_info.values()
        if info["valid_year"]
    )
    any_counts: defaultdict[tuple[str, str], int] = defaultdict(int)
    major_counts: defaultdict[tuple[str, str], int] = defaultdict(int)
    overall_any = Counter()
    overall_major = Counter()
    records_seen = 0
    records_with_valid_year = 0

    for record in read_jsonl(mesh_terms_path):
        records_seen += 1
        pmid = str(record.get("pmid") or "").strip()
        info = pmid_info.get(pmid)
        if not info or not info["valid_year"]:
            continue
        records_with_valid_year += 1
        period = period_label(info["year"])
        record_any_matches = set()
        record_major_matches = set()
        for mesh_term in record.get("mesh_terms") or []:
            descriptor_ui = str(mesh_term.get("descriptor_ui") or "")
            tree_numbers = descriptor_tree_numbers.get(descriptor_ui, [])
            term_matches = selected_category_matches(tree_numbers, selected_prefixes)
            record_any_matches.update(term_matches)
            if mesh_term.get("major_topic"):
                record_major_matches.update(term_matches)
        for category_id in record_any_matches:
            add_count(any_counts, period, category_id, 1)
            overall_any[category_id] += 1
        for category_id in record_major_matches:
            add_count(major_counts, period, category_id, 1)
            overall_major[category_id] += 1

    return {
        "selected_any_rows": build_category_rows(
            any_counts,
            period_totals,
            selected_names,
            "category_id",
        ),
        "selected_major_rows": build_category_rows(
            major_counts,
            period_totals,
            selected_names,
            "category_id",
        ),
        "selected_overall": [
            {
                "category_id": category_id,
                "category_name": selected_names.get(category_id, category_id),
                "any_mesh_unique_pmid_count": overall_any.get(category_id, 0),
                "major_topic_unique_pmid_count": overall_major.get(category_id, 0),
            }
            for category_id in selected_names
        ],
        "source_counts": {
            "mesh_term_records_seen": records_seen,
            "records_with_valid_year": records_with_valid_year,
            "descriptor_tree_metadata_loaded": len(descriptor_tree_numbers),
        },
    }


def plot_year_histogram(
    path: Path,
    year_counts: Counter[int],
    title: str,
    ylabel: str,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", ".cache/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    years = sorted(year_counts)
    values = [year_counts[year] for year in years]
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(years, values, width=0.9, color="#2563eb")
    ax.set_title(title)
    ax.set_xlabel("Publication year")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def matrix_from_rows(
    rows: list[dict[str, Any]],
    category_key: str,
) -> tuple[list[str], list[str], list[list[int]]]:
    periods = sorted({row["period"] for row in rows}, key=period_sort_key)
    categories = sorted({row[category_key] for row in rows})
    lookup = {
        (row["period"], row[category_key]): int(row["unique_pmid_count"])
        for row in rows
    }
    matrix = [
        [lookup.get((period, category), 0) for period in periods]
        for category in categories
    ]
    return periods, categories, matrix


def plot_heatmap(
    path: Path,
    rows: list[dict[str, Any]],
    category_key: str,
    title: str,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", ".cache/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    periods, categories, matrix = matrix_from_rows(rows, category_key)
    fig_height = max(5, min(14, len(categories) * 0.35))
    fig, ax = plt.subplots(figsize=(12, fig_height))
    image = ax.imshow(matrix, aspect="auto", cmap="Blues")
    ax.set_title(title)
    ax.set_xticks(range(len(periods)), labels=periods, rotation=45, ha="right")
    ax.set_yticks(range(len(categories)), labels=categories)
    for y, row in enumerate(matrix):
        for x, value in enumerate(row):
            if value:
                ax.text(x, y, str(value), ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax, label="Unique PMID count")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze publication-year distribution and category/time strata for the "
            "Cochrane PMID dataset."
        ),
    )
    parser.add_argument(
        "--pmid-records",
        type=Path,
        default=Path(".cache/cochrane_pmid_dataset/pmid_records_by_pmid.jsonl"),
    )
    parser.add_argument(
        "--tree-category-counts",
        type=Path,
        default=Path(".cache/pubmed_mesh_tree_categories/pmid_tree_category_counts.jsonl"),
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
        "--output-dir",
        type=Path,
        default=Path(".cache/cochrane_pubmed_dataset_analysis"),
    )
    parser.add_argument(
        "--pmid-filter-jsonl",
        type=Path,
        default=None,
        help=(
            "Optional JSONL file with pmid plus a boolean field used to restrict "
            "the analysis to a subset."
        ),
    )
    parser.add_argument(
        "--pmid-filter-field",
        default="has_pdf_available",
        help="Boolean field in --pmid-filter-jsonl used to keep PMIDs.",
    )
    parser.add_argument("--max-valid-year", type=int, default=2026)
    parser.add_argument("--top-n-second-level", type=int, default=30)
    parser.add_argument(
        "--skip-selected-categories",
        action="store_true",
        help="Skip deep selected-category stratification from MeSH descriptors.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    started_at = time.monotonic()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    allowed_pmids, filter_stats = load_allowed_pmids(
        args.pmid_filter_jsonl,
        args.pmid_filter_field,
    )

    pmid_info, invalid_year_stats = load_pmid_years(
        args.pmid_records,
        args.max_valid_year,
        allowed_pmids,
    )
    unique_year_counts = Counter()
    occurrence_year_counts = Counter()
    abstract_year_counts = Counter()
    valid_years = []
    valid_occurrence_counter = Counter()
    for info in pmid_info.values():
        if not info["valid_year"]:
            continue
        year = info["year"]
        unique_year_counts[year] += 1
        occurrence_year_counts[year] += info["occurrence_count"]
        valid_occurrence_counter[year] += info["occurrence_count"]
        abstract_year_counts[year] += int(info["has_abstract"])
        valid_years.append(year)

    year_count_rows = make_year_count_rows(unique_year_counts, occurrence_year_counts)
    period_rows = make_period_count_rows(pmid_info)
    write_csv(
        args.output_dir / "publication_year_counts.csv",
        year_count_rows,
        [
            "publication_year",
            "unique_pmid_count",
            "occurrence_weighted_count",
        ],
    )
    write_csv(
        args.output_dir / "publication_period_counts.csv",
        period_rows,
        [
            "period",
            "unique_pmid_count",
            "occurrence_weighted_count",
            "unique_pmids_with_abstract",
            "abstract_coverage_percent",
        ],
    )

    plot_year_histogram(
        args.output_dir / "publication_year_histogram_unique_pmids.png",
        unique_year_counts,
        "Cochrane PMID Dataset: Publication Years (Unique PMIDs)",
        "Unique PMID count",
    )
    plot_year_histogram(
        args.output_dir / "publication_year_histogram_occurrence_weighted.png",
        occurrence_year_counts,
        "Cochrane PMID Dataset: Publication Years (Occurrence Weighted)",
        "Publication occurrence count",
    )

    category_analysis = analyze_top_level_and_second_level_categories(
        args.tree_category_counts,
        pmid_info,
        args.top_n_second_level,
    )
    write_csv(
        args.output_dir / "mesh_top_level_by_period_any.csv",
        category_analysis["top_level_any_rows"],
        [
            "period",
            "category_code",
            "category_name",
            "unique_pmid_count",
            "percent_of_period_pmids",
            "period_total_unique_pmids",
        ],
    )
    write_csv(
        args.output_dir / "mesh_top_level_by_period_major.csv",
        category_analysis["top_level_major_rows"],
        [
            "period",
            "category_code",
            "category_name",
            "unique_pmid_count",
            "percent_of_period_pmids",
            "period_total_unique_pmids",
        ],
    )
    write_csv(
        args.output_dir / "mesh_second_level_top30_by_period_any.csv",
        category_analysis["second_level_any_rows"],
        [
            "period",
            "second_level_code",
            "category_name",
            "unique_pmid_count",
            "percent_of_period_pmids",
            "period_total_unique_pmids",
        ],
    )
    write_csv(
        args.output_dir / "mesh_second_level_top30_by_period_major.csv",
        category_analysis["second_level_major_rows"],
        [
            "period",
            "second_level_code",
            "category_name",
            "unique_pmid_count",
            "percent_of_period_pmids",
            "period_total_unique_pmids",
        ],
    )
    plot_heatmap(
        args.output_dir / "mesh_top_level_by_period_any_heatmap.png",
        category_analysis["top_level_any_rows"],
        "category_code",
        "MeSH Top-Level Categories by Publication Period",
    )

    selected_analysis: dict[str, Any] | None = None
    if not args.skip_selected_categories:
        selected_analysis = analyze_selected_categories(
            args.mesh_terms,
            args.mesh_descriptors,
            pmid_info,
        )
        write_csv(
            args.output_dir / "selected_categories_by_period_any.csv",
            selected_analysis["selected_any_rows"],
            [
                "period",
                "category_id",
                "category_name",
                "unique_pmid_count",
                "percent_of_period_pmids",
                "period_total_unique_pmids",
            ],
        )
        write_csv(
            args.output_dir / "selected_categories_by_period_major.csv",
            selected_analysis["selected_major_rows"],
            [
                "period",
                "category_id",
                "category_name",
                "unique_pmid_count",
                "percent_of_period_pmids",
                "period_total_unique_pmids",
            ],
        )
        plot_heatmap(
            args.output_dir / "selected_categories_by_period_any_heatmap.png",
            selected_analysis["selected_any_rows"],
            "category_id",
            "Selected MeSH Categories by Publication Period",
        )

    summary = {
        "created_at_epoch": int(time.time()),
        "elapsed_seconds": round(time.monotonic() - started_at, 3),
        "paths": {
            "pmid_records": str(args.pmid_records),
            "tree_category_counts": str(args.tree_category_counts),
            "mesh_terms": str(args.mesh_terms),
            "mesh_descriptors": str(args.mesh_descriptors),
            "pmid_filter_jsonl": (
                str(args.pmid_filter_jsonl) if args.pmid_filter_jsonl else None
            ),
            "output_dir": str(args.output_dir),
        },
        "counts": {
            "unique_pmids_total": len(pmid_info),
            **filter_stats,
            "unique_pmids_with_valid_publication_year": len(valid_years),
            "unique_pmids_with_abstract": sum(
                1 for info in pmid_info.values() if info["has_abstract"]
            ),
            "occurrence_weighted_valid_publications": sum(
                occurrence_year_counts.values()
            ),
            **invalid_year_stats,
        },
        "publication_year_statistics": summarize_years(
            valid_years,
            valid_occurrence_counter,
        ),
        "time_periods": DEFAULT_TIME_PERIODS,
        "period_counts": period_rows,
        "category_source_counts": category_analysis["source_counts"],
        "mesh_top_level_overall": category_analysis["top_level_overall"],
        "mesh_second_level_overall_top": category_analysis["second_level_overall_top"],
        "selected_category_source_counts": (
            selected_analysis["source_counts"] if selected_analysis else None
        ),
        "selected_categories_overall": (
            selected_analysis["selected_overall"] if selected_analysis else None
        ),
        "stratification_guidance": {
            "recommended_unit": (
                "Use unique PMID rows for publication-level evaluation. Use "
                "occurrence-weighted counts only when measuring Cochrane review "
                "coverage, because one PMID can appear in multiple reviews/studies."
            ),
            "time_strata": (
                "Use publication period bins for analysis and temporal holdouts. "
                "For modern-agent evaluation, keep a recent-period holdout such as "
                "2020_2026, or use 2015_2019 for validation and 2020_2026 for test."
            ),
            "category_strata": (
                "Use MeSH categories as multi-label strata. A PMID can count in "
                "multiple MeSH categories. Report both any MeSH assignment and "
                "major-topic counts; any-assignment is broad coverage, major-topic "
                "is stricter but smaller."
            ),
            "balancing": (
                "For balanced evaluation sets, sample within category x time-period "
                "cells, cap very large cells, and keep rare cells with minimum-count "
                "rules instead of forcing equal sizes everywhere."
            ),
        },
    }
    write_json(args.output_dir / "publication_year_summary.json", summary)

    print(f"wrote_dir={args.output_dir}")
    print(f"unique_pmids_total={len(pmid_info)}")
    print(f"unique_pmids_with_valid_publication_year={len(valid_years)}")
    print(f"occurrence_weighted_valid_publications={sum(occurrence_year_counts.values())}")
    print(
        "year_range="
        f"{summary['publication_year_statistics']['min']}-"
        f"{summary['publication_year_statistics']['max']}"
    )
    print(f"median_year={summary['publication_year_statistics']['median']}")
    print(f"weighted_median_year={summary['publication_year_statistics']['weighted_median']}")


if __name__ == "__main__":
    main()
