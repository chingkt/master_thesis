from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable


def summarize_study_publications(
    links: Iterable[tuple[str, str]],
    *,
    study_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    publications_by_study: dict[str, set[str]] = defaultdict(set)
    publications: set[str] = set()
    for study_id, publication_id in links:
        publications_by_study[study_id].add(publication_id)
        publications.add(publication_id)
    if study_ids is not None:
        for study_id in study_ids:
            publications_by_study.setdefault(study_id, set())
    studies_by_publication: dict[str, set[str]] = defaultdict(set)
    for study_id, publication_ids in publications_by_study.items():
        for publication_id in publication_ids:
            studies_by_publication[publication_id].add(study_id)
    distribution = Counter(len(values) for values in publications_by_study.values())
    study_count_by_publication = Counter(
        len(study_ids) for study_ids in studies_by_publication.values()
    )
    multi_study_publication_ids = {
        publication_id
        for publication_id, linked_study_ids in studies_by_publication.items()
        if len(linked_study_ids) > 1
    }
    studies_with_multi_study_publications = {
        study_id
        for publication_id in multi_study_publication_ids
        for study_id in studies_by_publication[publication_id]
    }
    return {
        "study_count": len(publications_by_study),
        "unique_publication_count": len(publications),
        "study_publication_link_count": sum(len(values) for values in publications_by_study.values()),
        "studies_with_zero_publications": distribution.get(0, 0),
        "studies_with_one_publication": distribution.get(1, 0),
        "studies_with_more_than_one_publication": sum(
            count for publication_count, count in distribution.items() if publication_count > 1
        ),
        "publication_count_distribution": {
            str(publication_count): count
            for publication_count, count in sorted(distribution.items())
        },
        "publications_linked_to_one_study": study_count_by_publication.get(1, 0),
        "publications_linked_to_multiple_studies": len(
            multi_study_publication_ids
        ),
        "study_publication_links_involving_multi_study_publications": sum(
            len(studies_by_publication[publication_id])
            for publication_id in multi_study_publication_ids
        ),
        "studies_linked_to_multi_study_publications": len(
            studies_with_multi_study_publications
        ),
        "maximum_studies_per_publication": max(
            (len(study_ids) for study_ids in studies_by_publication.values()),
            default=0,
        ),
        "study_count_per_publication_distribution": {
            str(study_count): count
            for study_count, count in sorted(study_count_by_publication.items())
        },
    }


def category_statistics(
    clusters: Iterable[dict[str, Any]],
    links: Iterable[dict[str, Any]],
    category_labels: dict[str, str],
    publication_types: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    cluster_rows = list(clusters)
    link_rows = list(links)
    links_by_study: dict[str, set[str]] = defaultdict(set)
    for row in link_rows:
        links_by_study[str(row["study_id"])].add(str(row["publication_id"]))

    rows: list[dict[str, Any]] = []
    for category_id in sorted(category_labels):
        selected = [
            row for row in cluster_rows if category_id in set(row.get("category_ids") or [])
        ]
        selected_ids = {str(row["study_id"]) for row in selected}
        selected_entity_ids = {
            str(entity_id)
            for row in selected
            for entity_id in row.get("study_entity_ids") or []
        }
        selected_publication_ids = {
            publication_id
            for study_id in selected_ids
            for publication_id in links_by_study.get(study_id, set())
        }
        summary = summarize_study_publications(
            (
                (study_id, publication_id)
                for study_id in selected_ids
                for publication_id in links_by_study.get(study_id, set())
            ),
            study_ids=selected_ids,
        )
        rows.append(
            {
                "category_id": category_id,
                "category_name": category_labels[category_id],
                "study_entity_count": len(selected_entity_ids),
                **summary,
                "publication_type_counts": dict(
                    sorted(
                        Counter(
                            publication_types.get(publication_id, "unknown")
                            for publication_id in selected_publication_ids
                        ).items()
                    )
                )
                if publication_types is not None
                else {},
            }
        )
    return rows


def publication_year_statistics(
    publications: Iterable[dict[str, Any]], maximum_year: int
) -> dict[str, Any]:
    exact: Counter[str] = Counter()
    strata: Counter[str] = Counter()
    detailed_ranges: Counter[str] = Counter(
        {
            "before_1980": 0,
            "1980_1989": 0,
            "1990_1999": 0,
            "2000_2009": 0,
            "2010_2019": 0,
            f"2020_{maximum_year}": 0,
        }
    )
    after_maximum = 0
    unknown = 0
    for row in publications:
        try:
            year = int(row.get("year"))
        except (TypeError, ValueError):
            exact["unknown"] += 1
            strata["unknown"] += 1
            unknown += 1
            continue
        exact[str(year)] += 1
        if year < 2000:
            strata["before_2000"] += 1
        elif year < 2010:
            strata["2000_2009"] += 1
        elif year < 2020:
            strata["2010_2019"] += 1
        elif year <= maximum_year:
            strata[f"2020_{maximum_year}"] += 1
        else:
            strata[f"after_{maximum_year}"] += 1
        if year < 1980:
            detailed_ranges["before_1980"] += 1
        elif year < 1990:
            detailed_ranges["1980_1989"] += 1
        elif year < 2000:
            detailed_ranges["1990_1999"] += 1
        elif year < 2010:
            detailed_ranges["2000_2009"] += 1
        elif year < 2020:
            detailed_ranges["2010_2019"] += 1
        elif year <= maximum_year:
            detailed_ranges[f"2020_{maximum_year}"] += 1
        else:
            after_maximum += 1
    return {
        "publication_year_distribution": dict(sorted(exact.items())),
        "publication_year_strata": dict(sorted(strata.items())),
        "publication_year_six_ranges": dict(detailed_ranges),
        "publication_year_unknown_count": unknown,
        "publication_year_after_maximum_count": after_maximum,
    }


def category_overlap_statistics(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    combinations: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    category_count_distribution: Counter[int] = Counter()
    for row in rows:
        category_ids = sorted(set(row.get("category_ids") or []))
        category_count_distribution[len(category_ids)] += 1
        combinations["|".join(category_ids) if category_ids else "none"] += 1
        label_counts.update(category_ids)
    return {
        "category_label_counts": dict(sorted(label_counts.items())),
        "category_combination_counts": dict(sorted(combinations.items())),
        "category_count_distribution": {
            str(count): row_count
            for count, row_count in sorted(category_count_distribution.items())
        },
    }
