from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .io import canonical_json, read_json
from .who import registration_ids_in_text


ALESSANDRO_NORMALIZATION_SCHEMA_VERSION = "alessandro-matcher-normalization-v2"
SPACE_RE = re.compile(r"\s+")
NON_ALPHANUMERIC_RE = re.compile(r"[^a-z0-9]+")


def _text(value: Any) -> str:
    return SPACE_RE.sub(" ", str(value or "")).strip()


def _string_list(value: Any) -> list[str]:
    values = value if isinstance(value, list) else [value]
    return sorted({_text(item) for item in values if _text(item)})


def _report_sort_key(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


def _report_id(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        raise ValueError("Every Alessandro publication requires a report_id")
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"Non-integral Alessandro report_id: {value!r}")
        value = int(value)
    normalized = _text(value)
    if not normalized:
        raise ValueError("Every Alessandro publication requires a report_id")
    return normalized


def _year(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        year = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Alessandro publication year: {value!r}") from exc
    if year < 1000 or year > 3000:
        raise ValueError(f"Invalid Alessandro publication year: {value!r}")
    return year


def normalize_publication(publication: dict[str, Any]) -> dict[str, Any]:
    report_id = _report_id(publication.get("report_id"))
    title = _text(publication.get("title"))
    abstract = _text(publication.get("abstract"))
    if not title and not abstract:
        raise ValueError(f"Alessandro report {report_id} has no title or abstract")
    return {
        "publication_id": f"bibliographic_report:{report_id}",
        "publication_type": "bibliographic_report",
        "source_dataset": "alessandro",
        "source_report_id": report_id,
        "title": title or None,
        "abstract": abstract or None,
        "authors": _string_list(publication.get("authors") or []),
        "journal": _text(publication.get("journal")) or None,
        "year": _year(publication.get("year")),
    }


def _normalized_characteristics(study: dict[str, Any]) -> dict[str, Any]:
    characteristics = study.get("characteristics") or {}
    if not isinstance(characteristics, dict):
        raise ValueError("Alessandro study characteristics must be an object")
    return {
        "participants": _text(characteristics.get("participants")) or None,
        "duration": _text(characteristics.get("duration")) or None,
        "interventions": _string_list(characteristics.get("interventions") or []),
        "outcomes": _string_list(characteristics.get("outcomes") or []),
        "conditions": _string_list(characteristics.get("conditions") or []),
    }


def stable_study_id(study: dict[str, Any], report_ids: list[str]) -> str:
    identity = {
        "short_name": _text(study.get("short_name")),
        "report_ids": sorted(set(report_ids), key=_report_sort_key),
        "characteristics": _normalized_characteristics(study),
    }
    digest = hashlib.sha256(canonical_json(identity).encode("utf-8")).hexdigest()
    return f"study:{digest[:24]}"


def _category_ids(conditions: list[str]) -> list[str]:
    categories: set[str] = set()
    for condition in conditions:
        prefix, separator, label = condition.partition("-")
        if not separator or prefix.strip().casefold() != "a":
            continue
        slug = NON_ALPHANUMERIC_RE.sub("_", label.casefold()).strip("_")
        if slug:
            categories.add(f"alessandro_population:{slug}")
    return sorted(categories)


def _latest_publication(publications: list[dict[str, Any]]) -> dict[str, Any]:
    if not publications:
        raise ValueError("Alessandro study has no publication")

    def key(publication: dict[str, Any]) -> tuple[int, int, tuple[int, int | str]]:
        year = publication.get("year")
        return (
            int(year is not None),
            int(year) if year is not None else -1,
            _report_sort_key(str(publication["source_report_id"])),
        )

    return max(publications, key=key)


def load_alessandro_candidates(
    path: Path,
    *,
    ambiguous_publication_policy: str = "exclude_affected_studies",
) -> dict[str, Any]:
    if ambiguous_publication_policy != "exclude_affected_studies":
        raise ValueError(
            "Only ambiguous_publication_policy='exclude_affected_studies' is supported"
        )
    raw = read_json(path)
    if not isinstance(raw, list):
        raise ValueError("Alessandro input must be a JSON array of studies")

    studies: list[dict[str, Any]] = []
    report_owners: dict[str, set[int]] = defaultdict(set)
    report_occurrences: Counter[str] = Counter()
    publication_variants: dict[str, set[str]] = defaultdict(set)
    raw_publication_occurrences = 0
    within_study_duplicate_occurrences = 0

    for source_index, source_study in enumerate(raw):
        if not isinstance(source_study, dict):
            raise ValueError(f"Alessandro study at index {source_index} is not an object")
        source_publications = source_study.get("publications") or []
        if not isinstance(source_publications, list) or not source_publications:
            raise ValueError(
                f"Alessandro study at index {source_index} has no publications"
            )
        publications_by_id: dict[str, dict[str, Any]] = {}
        for source_publication in source_publications:
            if not isinstance(source_publication, dict):
                raise ValueError(
                    f"Alessandro publication in study {source_index} is not an object"
                )
            publication = normalize_publication(source_publication)
            report_id = str(publication["source_report_id"])
            raw_publication_occurrences += 1
            report_occurrences[report_id] += 1
            report_owners[report_id].add(source_index)
            publication_variants[report_id].add(canonical_json(publication))
            if report_id in publications_by_id:
                within_study_duplicate_occurrences += 1
                if publications_by_id[report_id] != publication:
                    raise ValueError(
                        f"Conflicting metadata for report {report_id} within study {source_index}"
                    )
            else:
                publications_by_id[report_id] = publication
        report_ids = sorted(publications_by_id, key=_report_sort_key)
        studies.append(
            {
                "source_index": source_index,
                "study_id": stable_study_id(source_study, report_ids),
                "short_name": _text(source_study.get("short_name")),
                "characteristics": _normalized_characteristics(source_study),
                "publications_by_report_id": publications_by_id,
                "report_ids": report_ids,
                "raw_publication_occurrence_count": len(source_publications),
            }
        )

    study_ids = [str(study["study_id"]) for study in studies]
    if len(study_ids) != len(set(study_ids)):
        raise ValueError("Content-derived Alessandro study IDs are not unique")

    ambiguous_report_ids = {
        report_id for report_id, owners in report_owners.items() if len(owners) > 1
    }
    excluded_indexes = {
        source_index
        for report_id in ambiguous_report_ids
        for source_index in report_owners[report_id]
    }
    ambiguity_audit = [
        {
            "publication_id": f"bibliographic_report:{report_id}",
            "source_report_id": report_id,
            "distinct_study_count": len(report_owners[report_id]),
            "occurrence_count": report_occurrences[report_id],
            "metadata_variant_count": len(publication_variants[report_id]),
            "source_study_indexes": sorted(report_owners[report_id]),
            "source_study_names": sorted(
                {studies[index]["short_name"] for index in report_owners[report_id]}
            ),
            "exclusion_reason": "publication_assigned_to_multiple_studies",
        }
        for report_id in sorted(ambiguous_report_ids, key=_report_sort_key)
    ]

    excluded_studies: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    publication_by_id: dict[str, dict[str, Any]] = {}
    for study in studies:
        source_index = int(study["source_index"])
        ambiguous_for_study = sorted(
            set(study["report_ids"]) & ambiguous_report_ids,
            key=_report_sort_key,
        )
        if source_index in excluded_indexes:
            excluded_studies.append(
                {
                    "study_id": study["study_id"],
                    "source_study_index": source_index,
                    "short_name": study["short_name"],
                    "publication_count": len(study["report_ids"]),
                    "ambiguous_publication_ids": [
                        f"bibliographic_report:{value}"
                        for value in ambiguous_for_study
                    ],
                    "exclusion_reason": "contains_publication_assigned_to_multiple_studies",
                }
            )
            continue

        publications = [
            study["publications_by_report_id"][report_id]
            for report_id in study["report_ids"]
        ]
        for publication in publications:
            publication_id = str(publication["publication_id"])
            existing = publication_by_id.setdefault(publication_id, publication)
            if existing != publication:
                raise ValueError(
                    f"Conflicting metadata for retained publication {publication_id}"
                )
        query = _latest_publication(publications)
        publication_ids = sorted(
            (str(publication["publication_id"]) for publication in publications),
            key=lambda value: _report_sort_key(value.partition(":")[2]),
        )
        candidates.append(
            {
                "study_id": study["study_id"],
                # Preserve the original sample ordering while source-specific
                # wording is removed from model-visible identifiers.
                "sampling_key": (
                    "alessandro_study:"
                    + str(study["study_id"]).partition(":")[2]
                ),
                "source_dataset": "alessandro",
                "source_study_index": source_index,
                "source_study": {
                    "short_name": study["short_name"],
                    "characteristics": study["characteristics"],
                },
                "category_ids": _category_ids(
                    study["characteristics"]["conditions"]
                ),
                "publication_ids": publication_ids,
                "publication_count": len(publication_ids),
                "pubmed_publication_count": 0,
                "who_publication_count": 0,
                "bibliographic_publication_count": len(publication_ids),
                "has_who": False,
                "study_entities": [],
                "trial_registration_ids": sorted(
                    {
                        registration_id
                        for publication in publications
                        for registration_id in registration_ids_in_text(
                            "\n".join(
                                value
                                for value in (
                                    publication.get("title"),
                                    publication.get("abstract"),
                                    *(publication.get("authors") or []),
                                )
                                if value
                            )
                        )
                    }
                ),
                "query_publication_id": query["publication_id"],
                "query_year": query.get("year"),
            }
        )

    candidates.sort(key=lambda row: str(row["study_id"]))
    excluded_studies.sort(key=lambda row: str(row["study_id"]))
    retained_links = sum(int(row["publication_count"]) for row in candidates)
    if retained_links != len(publication_by_id):
        raise ValueError(
            "Alessandro ambiguity filtering did not produce one-to-one publication ownership"
        )
    statistics = {
        "raw_study_count": len(studies),
        "raw_publication_occurrence_count": raw_publication_occurrences,
        "raw_unique_report_id_count": len(report_owners),
        "within_study_duplicate_occurrence_count": within_study_duplicate_occurrences,
        "ambiguous_report_id_count": len(ambiguous_report_ids),
        "studies_excluded_for_ambiguous_publications": len(excluded_studies),
        "retained_study_count": len(candidates),
        "retained_publication_count": len(publication_by_id),
        "retained_study_publication_link_count": retained_links,
        "retained_multi_publication_study_count": sum(
            int(row["publication_count"]) > 1 for row in candidates
        ),
        "retained_singleton_study_count": sum(
            int(row["publication_count"]) == 1 for row in candidates
        ),
        "retained_title_and_abstract_count": sum(
            bool(row.get("title") and row.get("abstract"))
            for row in publication_by_id.values()
        ),
        "retained_title_only_count": sum(
            bool(row.get("title") and not row.get("abstract"))
            for row in publication_by_id.values()
        ),
        "retained_abstract_only_count": sum(
            bool(row.get("abstract") and not row.get("title"))
            for row in publication_by_id.values()
        ),
        "retained_missing_year_count": sum(
            row.get("year") is None for row in publication_by_id.values()
        ),
    }
    return {
        "candidates": candidates,
        "publication_by_id": publication_by_id,
        "ambiguity_audit": ambiguity_audit,
        "excluded_studies": excluded_studies,
        "statistics": statistics,
    }
