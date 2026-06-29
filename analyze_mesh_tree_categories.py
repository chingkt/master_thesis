from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Iterator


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


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )


def load_descriptors(path: Path) -> dict[str, dict[str, Any]]:
    descriptors = {}
    for record in read_jsonl(path):
        descriptor_ui = record.get("descriptor_ui")
        if not descriptor_ui:
            continue
        if record.get("fetch_error"):
            continue
        descriptors[descriptor_ui] = record
    return descriptors


def top_category_code(tree_number: str) -> str:
    return tree_number[0] if tree_number else "?"


def second_level_code(tree_number: str) -> str:
    return tree_number.split(".", 1)[0] if tree_number else "?"


def tree_depth(tree_number: str) -> int:
    return len(tree_number.split(".")) if tree_number else 0


def summarize_counter(counter: Counter[str], names: dict[str, str] | None = None) -> list[dict[str, Any]]:
    rows = []
    for key, count in counter.most_common():
        row = {"key": key, "count": count}
        if names and key in names:
            row["name"] = names[key]
        rows.append(row)
    return rows


def category_rows(
    category_pmids: dict[str, set[str]],
    category_descriptors: dict[str, set[str]],
    category_tree_numbers: dict[str, set[str]],
    category_assignment_counts: Counter[str],
    category_major_assignment_counts: Counter[str],
) -> list[dict[str, Any]]:
    rows = []
    category_codes = sorted(
        set(category_pmids)
        | set(category_descriptors)
        | set(category_tree_numbers)
        | set(category_assignment_counts)
    )
    for code in category_codes:
        rows.append(
            {
                "category_code": code,
                "category_name": MESH_TOP_LEVEL_CATEGORIES.get(code, "Unknown"),
                "pmid_count": len(category_pmids.get(code, set())),
                "descriptor_count": len(category_descriptors.get(code, set())),
                "tree_number_count": len(category_tree_numbers.get(code, set())),
                "assignment_count": category_assignment_counts.get(code, 0),
                "major_topic_assignment_count": category_major_assignment_counts.get(code, 0),
            }
        )
    return sorted(rows, key=lambda row: row["assignment_count"], reverse=True)


def second_level_rows(
    prefix_pmids: dict[str, set[str]],
    prefix_descriptors: dict[str, set[str]],
    prefix_tree_numbers: dict[str, set[str]],
    prefix_assignment_counts: Counter[str],
    prefix_major_assignment_counts: Counter[str],
) -> list[dict[str, Any]]:
    rows = []
    prefix_codes = sorted(
        set(prefix_pmids)
        | set(prefix_descriptors)
        | set(prefix_tree_numbers)
        | set(prefix_assignment_counts)
    )
    for code in prefix_codes:
        top_code = top_category_code(code)
        rows.append(
            {
                "second_level_code": code,
                "top_category_code": top_code,
                "top_category_name": MESH_TOP_LEVEL_CATEGORIES.get(top_code, "Unknown"),
                "pmid_count": len(prefix_pmids.get(code, set())),
                "descriptor_count": len(prefix_descriptors.get(code, set())),
                "tree_number_count": len(prefix_tree_numbers.get(code, set())),
                "assignment_count": prefix_assignment_counts.get(code, 0),
                "major_topic_assignment_count": prefix_major_assignment_counts.get(code, 0),
            }
        )
    return sorted(rows, key=lambda row: row["assignment_count"], reverse=True)


def percentile(sorted_values: list[int], fraction: float) -> int | None:
    if not sorted_values:
        return None
    index = round((len(sorted_values) - 1) * fraction)
    return sorted_values[index]


def make_pmid_category_record(
    record: dict[str, Any],
    descriptors: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    pmid = str(record.get("pmid") or "")
    mesh_terms = record.get("mesh_terms") or []
    category_counts: Counter[str] = Counter()
    major_category_counts: Counter[str] = Counter()
    second_level_counts: Counter[str] = Counter()
    major_second_level_counts: Counter[str] = Counter()
    major_only_category_counts: Counter[str] = Counter()
    major_only_second_level_counts: Counter[str] = Counter()
    unique_tree_numbers = set()
    unique_categories = set()
    unique_second_level_codes = set()
    unique_major_only_categories = set()
    unique_major_only_second_level_codes = set()
    unique_descriptors = set()
    enriched_terms = []
    missing_descriptor_uis = set()

    for mesh_term in mesh_terms:
        descriptor_ui = mesh_term.get("descriptor_ui")
        descriptor = descriptors.get(descriptor_ui)
        if descriptor_ui:
            unique_descriptors.add(descriptor_ui)
        if not descriptor:
            if descriptor_ui:
                missing_descriptor_uis.add(descriptor_ui)
            tree_numbers = []
        else:
            tree_numbers = descriptor.get("tree_numbers") or []

        term_category_codes = sorted({top_category_code(tree_number) for tree_number in tree_numbers})
        term_second_level_codes = sorted({second_level_code(tree_number) for tree_number in tree_numbers})
        for category_code in term_category_codes:
            category_counts[category_code] += 1
            unique_categories.add(category_code)
            if mesh_term.get("major_topic"):
                major_category_counts[category_code] += 1
                major_only_category_counts[category_code] += 1
                unique_major_only_categories.add(category_code)
        for prefix_code in term_second_level_codes:
            second_level_counts[prefix_code] += 1
            unique_second_level_codes.add(prefix_code)
            if mesh_term.get("major_topic"):
                major_second_level_counts[prefix_code] += 1
                major_only_second_level_counts[prefix_code] += 1
                unique_major_only_second_level_codes.add(prefix_code)
        unique_tree_numbers.update(tree_numbers)

        enriched_terms.append(
            {
                "descriptor_ui": descriptor_ui,
                "descriptor_name": mesh_term.get("descriptor_name"),
                "major_topic": bool(mesh_term.get("major_topic")),
                "qualifiers": mesh_term.get("qualifiers") or [],
                "tree_numbers": tree_numbers,
                "tree_categories": [
                    {
                        "category_code": code,
                        "category_name": MESH_TOP_LEVEL_CATEGORIES.get(code, "Unknown"),
                        "tree_numbers": [
                            tree_number
                            for tree_number in tree_numbers
                            if top_category_code(tree_number) == code
                        ],
                    }
                    for code in term_category_codes
                ],
                "tree_second_level_categories": [
                    {
                        "second_level_code": code,
                        "top_category_code": top_category_code(code),
                        "top_category_name": MESH_TOP_LEVEL_CATEGORIES.get(
                            top_category_code(code),
                            "Unknown",
                        ),
                        "tree_numbers": [
                            tree_number
                            for tree_number in tree_numbers
                            if second_level_code(tree_number) == code
                        ],
                    }
                    for code in term_second_level_codes
                ],
            }
        )

    output_record = {
        "pmid": pmid,
        "citation_status": record.get("citation_status"),
        "has_mesh_terms": bool(record.get("has_mesh_terms")),
        "fetch_error": record.get("fetch_error"),
        "mesh_assignment_count": len(mesh_terms),
        "major_topic_assignment_count": sum(
            1 for mesh_term in mesh_terms if mesh_term.get("major_topic")
        ),
        "descriptor_count": len(unique_descriptors),
        "tree_number_count": len(unique_tree_numbers),
        "tree_category_count": len(unique_categories),
        "tree_second_level_category_count": len(unique_second_level_codes),
        "major_topic_tree_category_count": len(unique_major_only_categories),
        "major_topic_tree_second_level_category_count": len(unique_major_only_second_level_codes),
        "tree_categories": [
            {
                "category_code": code,
                "category_name": MESH_TOP_LEVEL_CATEGORIES.get(code, "Unknown"),
                "assignment_count": category_counts[code],
                "major_topic_assignment_count": major_category_counts[code],
            }
            for code in sorted(unique_categories)
        ],
        "tree_second_level_categories": [
            {
                "second_level_code": code,
                "top_category_code": top_category_code(code),
                "top_category_name": MESH_TOP_LEVEL_CATEGORIES.get(
                    top_category_code(code),
                    "Unknown",
                ),
                "assignment_count": second_level_counts[code],
                "major_topic_assignment_count": major_second_level_counts[code],
            }
            for code in sorted(unique_second_level_codes)
        ],
        "major_topic_tree_categories": [
            {
                "category_code": code,
                "category_name": MESH_TOP_LEVEL_CATEGORIES.get(code, "Unknown"),
                "assignment_count": major_only_category_counts[code],
            }
            for code in sorted(unique_major_only_categories)
        ],
        "major_topic_tree_second_level_categories": [
            {
                "second_level_code": code,
                "top_category_code": top_category_code(code),
                "top_category_name": MESH_TOP_LEVEL_CATEGORIES.get(
                    top_category_code(code),
                    "Unknown",
                ),
                "assignment_count": major_only_second_level_counts[code],
            }
            for code in sorted(unique_major_only_second_level_codes)
        ],
        "mesh_terms": enriched_terms,
    }

    stats = {
        "pmid": pmid,
        "category_counts": category_counts,
        "major_category_counts": major_category_counts,
        "second_level_counts": second_level_counts,
        "major_second_level_counts": major_second_level_counts,
        "major_only_category_counts": major_only_category_counts,
        "major_only_second_level_counts": major_only_second_level_counts,
        "unique_categories": unique_categories,
        "unique_second_level_codes": unique_second_level_codes,
        "unique_major_only_categories": unique_major_only_categories,
        "unique_major_only_second_level_codes": unique_major_only_second_level_codes,
        "unique_tree_numbers": unique_tree_numbers,
        "unique_descriptors": unique_descriptors,
        "missing_descriptor_uis": missing_descriptor_uis,
    }
    return output_record, stats


def analyze(
    mesh_terms_path: Path,
    descriptors_path: Path,
    output_dir: Path,
    write_pmid_records: bool,
) -> dict[str, Any]:
    descriptors = load_descriptors(descriptors_path)

    descriptor_tree_number_counts = Counter(
        str(len(descriptor.get("tree_numbers") or []))
        for descriptor in descriptors.values()
    )
    descriptor_depth_counts: Counter[str] = Counter()
    descriptor_top_category_counts: Counter[str] = Counter()
    descriptor_second_level_counts: Counter[str] = Counter()
    unique_tree_numbers = set()
    for descriptor in descriptors.values():
        descriptor_categories = set()
        descriptor_second_level_codes = set()
        for tree_number in descriptor.get("tree_numbers") or []:
            unique_tree_numbers.add(tree_number)
            descriptor_depth_counts[str(tree_depth(tree_number))] += 1
            descriptor_categories.add(top_category_code(tree_number))
            descriptor_second_level_codes.add(second_level_code(tree_number))
        descriptor_top_category_counts.update(descriptor_categories)
        descriptor_second_level_counts.update(descriptor_second_level_codes)

    pmid_records = 0
    pmid_records_with_mesh = 0
    pmid_records_without_mesh = 0
    pmid_records_with_fetch_error = 0
    mesh_assignments = 0
    major_topic_assignments = 0
    qualifier_assignments = 0
    major_qualifier_assignments = 0
    descriptor_assignment_counts: Counter[str] = Counter()
    tree_depth_assignment_counts: Counter[str] = Counter()
    tree_number_assignment_counts: Counter[str] = Counter()
    category_assignment_counts: Counter[str] = Counter()
    category_major_assignment_counts: Counter[str] = Counter()
    second_level_assignment_counts: Counter[str] = Counter()
    second_level_major_assignment_counts: Counter[str] = Counter()
    major_only_category_assignment_counts: Counter[str] = Counter()
    major_only_second_level_assignment_counts: Counter[str] = Counter()
    pmid_category_count_distribution: Counter[str] = Counter()
    pmid_second_level_count_distribution: Counter[str] = Counter()
    pmid_major_topic_category_count_distribution: Counter[str] = Counter()
    pmid_major_topic_second_level_count_distribution: Counter[str] = Counter()
    pmid_tree_number_count_distribution: Counter[str] = Counter()
    mesh_terms_per_pmid_values: list[int] = []
    category_pmids: defaultdict[str, set[str]] = defaultdict(set)
    category_descriptors: defaultdict[str, set[str]] = defaultdict(set)
    category_tree_numbers: defaultdict[str, set[str]] = defaultdict(set)
    second_level_pmids: defaultdict[str, set[str]] = defaultdict(set)
    second_level_descriptors: defaultdict[str, set[str]] = defaultdict(set)
    second_level_tree_numbers: defaultdict[str, set[str]] = defaultdict(set)
    major_only_category_pmids: defaultdict[str, set[str]] = defaultdict(set)
    major_only_second_level_pmids: defaultdict[str, set[str]] = defaultdict(set)
    missing_descriptor_uis = set()

    output_path = output_dir / "pmid_tree_categories.jsonl"
    compact_output_path = output_dir / "pmid_tree_category_counts.jsonl"
    output_handle = None
    compact_output_handle = None
    if write_pmid_records:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_handle = output_path.open("w", encoding="utf-8")
        compact_output_handle = compact_output_path.open("w", encoding="utf-8")

    try:
        for record in read_jsonl(mesh_terms_path):
            pmid_records += 1
            pmid = str(record.get("pmid") or "")
            if record.get("fetch_error"):
                pmid_records_with_fetch_error += 1
            elif record.get("has_mesh_terms"):
                pmid_records_with_mesh += 1
            else:
                pmid_records_without_mesh += 1

            output_record, stats = make_pmid_category_record(record, descriptors)
            if output_handle:
                output_handle.write(json.dumps(output_record, ensure_ascii=False, sort_keys=True))
                output_handle.write("\n")
            if compact_output_handle:
                compact_record = {key: value for key, value in output_record.items() if key != "mesh_terms"}
                compact_output_handle.write(
                    json.dumps(compact_record, ensure_ascii=False, sort_keys=True)
                )
                compact_output_handle.write("\n")

            mesh_terms = record.get("mesh_terms") or []
            mesh_assignments += len(mesh_terms)
            mesh_terms_per_pmid_values.append(len(mesh_terms))
            major_topic_assignments += output_record["major_topic_assignment_count"]
            pmid_category_count_distribution[str(output_record["tree_category_count"])] += 1
            pmid_second_level_count_distribution[
                str(output_record["tree_second_level_category_count"])
            ] += 1
            pmid_major_topic_category_count_distribution[
                str(output_record["major_topic_tree_category_count"])
            ] += 1
            pmid_major_topic_second_level_count_distribution[
                str(output_record["major_topic_tree_second_level_category_count"])
            ] += 1
            pmid_tree_number_count_distribution[str(output_record["tree_number_count"])] += 1
            missing_descriptor_uis.update(stats["missing_descriptor_uis"])

            for mesh_term in mesh_terms:
                descriptor_ui = mesh_term.get("descriptor_ui")
                if descriptor_ui:
                    descriptor_assignment_counts[descriptor_ui] += 1
                qualifiers = mesh_term.get("qualifiers") or []
                qualifier_assignments += len(qualifiers)
                major_qualifier_assignments += sum(
                    1 for qualifier in qualifiers if qualifier.get("major_topic")
                )

            for category_code, count in stats["category_counts"].items():
                category_assignment_counts[category_code] += count
                category_pmids[category_code].add(pmid)
            for category_code, count in stats["major_category_counts"].items():
                category_major_assignment_counts[category_code] += count
            for prefix_code, count in stats["second_level_counts"].items():
                second_level_assignment_counts[prefix_code] += count
                second_level_pmids[prefix_code].add(pmid)
            for prefix_code, count in stats["major_second_level_counts"].items():
                second_level_major_assignment_counts[prefix_code] += count
            for category_code, count in stats["major_only_category_counts"].items():
                major_only_category_assignment_counts[category_code] += count
                major_only_category_pmids[category_code].add(pmid)
            for prefix_code, count in stats["major_only_second_level_counts"].items():
                major_only_second_level_assignment_counts[prefix_code] += count
                major_only_second_level_pmids[prefix_code].add(pmid)
            for descriptor_ui in stats["unique_descriptors"]:
                descriptor = descriptors.get(descriptor_ui)
                if not descriptor:
                    continue
                for tree_number in descriptor.get("tree_numbers") or []:
                    category_code = top_category_code(tree_number)
                    prefix_code = second_level_code(tree_number)
                    category_descriptors[category_code].add(descriptor_ui)
                    category_tree_numbers[category_code].add(tree_number)
                    second_level_descriptors[prefix_code].add(descriptor_ui)
                    second_level_tree_numbers[prefix_code].add(tree_number)
            for tree_number in stats["unique_tree_numbers"]:
                tree_number_assignment_counts[tree_number] += 1
                tree_depth_assignment_counts[str(tree_depth(tree_number))] += 1
    finally:
        if output_handle:
            output_handle.close()
        if compact_output_handle:
            compact_output_handle.close()

    mesh_terms_per_pmid_values.sort()
    summary = {
        "inputs": {
            "mesh_terms_by_pmid": str(mesh_terms_path),
            "mesh_descriptors": str(descriptors_path),
        },
        "outputs": {
            "pmid_tree_categories": str(output_path) if write_pmid_records else None,
            "pmid_tree_category_counts": str(compact_output_path) if write_pmid_records else None,
            "summary": str(output_dir / "tree_category_summary.json"),
        },
        "record_counts": {
            "pmid_records": pmid_records,
            "pmid_records_with_mesh_terms": pmid_records_with_mesh,
            "pmid_records_without_mesh_terms": pmid_records_without_mesh,
            "pmid_records_with_fetch_error": pmid_records_with_fetch_error,
            "mesh_assignments": mesh_assignments,
            "major_topic_assignments": major_topic_assignments,
            "qualifier_assignments": qualifier_assignments,
            "major_qualifier_assignments": major_qualifier_assignments,
            "descriptor_summaries_loaded": len(descriptors),
            "unique_descriptor_uis_assigned": len(descriptor_assignment_counts),
            "missing_descriptor_uis": len(missing_descriptor_uis),
            "unique_tree_numbers": len(unique_tree_numbers),
        },
        "mesh_terms_per_pmid": {
            "min": mesh_terms_per_pmid_values[0] if mesh_terms_per_pmid_values else None,
            "max": mesh_terms_per_pmid_values[-1] if mesh_terms_per_pmid_values else None,
            "mean": round(mean(mesh_terms_per_pmid_values), 3) if mesh_terms_per_pmid_values else None,
            "p50": percentile(mesh_terms_per_pmid_values, 0.50),
            "p90": percentile(mesh_terms_per_pmid_values, 0.90),
            "p99": percentile(mesh_terms_per_pmid_values, 0.99),
        },
        "top_level_categories": category_rows(
            category_pmids,
            category_descriptors,
            category_tree_numbers,
            category_assignment_counts,
            category_major_assignment_counts,
        ),
        "major_topic_top_level_categories": [
            {
                "category_code": code,
                "category_name": MESH_TOP_LEVEL_CATEGORIES.get(code, "Unknown"),
                "pmid_count": len(major_only_category_pmids.get(code, set())),
                "assignment_count": major_only_category_assignment_counts.get(code, 0),
            }
            for code, _ in major_only_category_assignment_counts.most_common()
        ],
        "second_level_categories": second_level_rows(
            second_level_pmids,
            second_level_descriptors,
            second_level_tree_numbers,
            second_level_assignment_counts,
            second_level_major_assignment_counts,
        ),
        "major_topic_second_level_categories": [
            {
                "second_level_code": code,
                "top_category_code": top_category_code(code),
                "top_category_name": MESH_TOP_LEVEL_CATEGORIES.get(
                    top_category_code(code),
                    "Unknown",
                ),
                "pmid_count": len(major_only_second_level_pmids.get(code, set())),
                "assignment_count": major_only_second_level_assignment_counts.get(code, 0),
            }
            for code, _ in major_only_second_level_assignment_counts.most_common()
        ],
        "descriptor_characteristics": {
            "tree_numbers_per_descriptor_distribution": summarize_counter(
                descriptor_tree_number_counts
            ),
            "descriptor_top_level_category_counts": summarize_counter(
                descriptor_top_category_counts,
                MESH_TOP_LEVEL_CATEGORIES,
            ),
            "descriptor_second_level_category_counts_top_100": summarize_counter(
                descriptor_second_level_counts
            )[:100],
            "tree_number_depth_distribution": summarize_counter(descriptor_depth_counts),
        },
        "assignment_characteristics": {
            "pmid_category_count_distribution": summarize_counter(
                pmid_category_count_distribution
            ),
            "pmid_second_level_category_count_distribution": summarize_counter(
                pmid_second_level_count_distribution
            ),
            "pmid_major_topic_category_count_distribution": summarize_counter(
                pmid_major_topic_category_count_distribution
            ),
            "pmid_major_topic_second_level_category_count_distribution": summarize_counter(
                pmid_major_topic_second_level_count_distribution
            ),
            "pmid_tree_number_count_distribution_top_50": summarize_counter(
                pmid_tree_number_count_distribution
            )[:50],
            "tree_number_depth_assignment_distribution": summarize_counter(
                tree_depth_assignment_counts
            ),
            "top_tree_numbers_by_pmid_count": [
                {
                    "tree_number": tree_number,
                    "pmid_count": count,
                }
                for tree_number, count in tree_number_assignment_counts.most_common(50)
            ],
            "top_descriptors_by_assignment_count": [
                {
                    "descriptor_ui": descriptor_ui,
                    "descriptor_name": descriptors.get(descriptor_ui, {}).get("preferred_term"),
                    "assignment_count": count,
                    "tree_numbers": descriptors.get(descriptor_ui, {}).get("tree_numbers", []),
                }
                for descriptor_ui, count in descriptor_assignment_counts.most_common(50)
            ],
        },
        "schema_notes": {
            "category_assignment_count": (
                "Counts one article-level MeSH descriptor assignment once per top-level "
                "tree category. Descriptors with tree numbers in multiple top-level categories "
                "contribute to each category."
            ),
            "tree_number_assignment_count": (
                "Counts PMIDs containing at least one assignment linked to the tree number; "
                "within a PMID, repeated tree numbers are counted once."
            ),
            "major_topic_assignment_count": (
                "Uses DescriptorName MajorTopicYN from the article-level PubMed MeshHeading. "
                "Qualifier major-topic flags are counted separately."
            ),
        },
    }

    write_json(output_dir / "tree_category_summary.json", summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Group fetched PubMed MeSH terms by MeSH tree-number categories."
    )
    parser.add_argument(
        "--mesh-terms",
        default=".cache/pubmed_mesh_terms/mesh_terms_by_pmid.jsonl",
        type=Path,
        help="JSONL file from fetch_all_pubmed_mesh_terms.py with article-level MeSH terms.",
    )
    parser.add_argument(
        "--mesh-descriptors",
        default=".cache/pubmed_mesh_terms/mesh_descriptors.jsonl",
        type=Path,
        help="JSONL file with MeSH descriptor metadata and tree numbers.",
    )
    parser.add_argument(
        "--output-dir",
        default=".cache/pubmed_mesh_tree_categories",
        type=Path,
        help="Directory for tree category outputs.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Only write tree_category_summary.json, not per-PMID category JSONL.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    summary = analyze(
        args.mesh_terms,
        args.mesh_descriptors,
        args.output_dir,
        write_pmid_records=not args.summary_only,
    )
    print(f"pmid_records={summary['record_counts']['pmid_records']}")
    print(f"mesh_assignments={summary['record_counts']['mesh_assignments']}")
    print(f"descriptor_summaries_loaded={summary['record_counts']['descriptor_summaries_loaded']}")
    print(f"unique_tree_numbers={summary['record_counts']['unique_tree_numbers']}")
    print(f"wrote_summary={summary['outputs']['summary']}")
    if summary["outputs"]["pmid_tree_categories"]:
        print(f"wrote_pmid_tree_categories={summary['outputs']['pmid_tree_categories']}")
        print(f"wrote_pmid_tree_category_counts={summary['outputs']['pmid_tree_category_counts']}")


if __name__ == "__main__":
    main()
