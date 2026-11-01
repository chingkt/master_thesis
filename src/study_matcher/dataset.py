from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

from .config import MatcherConfig
from .io import read_json, read_jsonl, sha256_file, sha256_text, write_json, write_jsonl
from .who import parse_who_html, registration_ids_in_text, who_embedding_text


PROFILE_SCHEMA_VERSION = "study-matcher-publication-profile-v2"
STUDY_PROFILE_SCHEMA_VERSION = "study-matcher-study-profile-v2"


def _stable_rank(seed: str, value: str) -> str:
    return hashlib.sha256(f"{seed}\0{value}".encode("utf-8")).hexdigest()


def year_bucket(value: Any) -> str:
    try:
        year = int(value)
    except (TypeError, ValueError):
        return "unknown"
    if year < 1980:
        return "before_1980"
    if year < 1990:
        return "1980_1989"
    if year < 2000:
        return "1990_1999"
    if year < 2010:
        return "2000_2009"
    if year < 2020:
        return "2010_2019"
    return "2020_or_later"


def latest_pubmed_publication(publications: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = [row for row in publications if row.get("publication_type") == "pubmed_article"]
    if not rows:
        raise ValueError("Study has no PubMed publication available as a query")

    def key(row: dict[str, Any]) -> tuple[int, int, str]:
        year = row.get("year")
        known_year = isinstance(year, int)
        pmid = str(row.get("pmid") or "")
        numeric_pmid = int(pmid) if pmid.isdigit() else -1
        return (int(known_year), int(year) if known_year else -1, f"{numeric_pmid:012d}")

    return max(rows, key=key)


def _stratum(row: dict[str, Any]) -> tuple[str, str, bool, bool]:
    categories = sorted(row.get("category_ids") or [])
    primary_category = categories[0] if categories else "uncategorized"
    return (
        primary_category,
        year_bucket(row.get("query_year")),
        bool(row.get("has_who")),
        int(row.get("publication_count") or 0) > 1,
    )


def proportional_stratified_sample(
    rows: list[dict[str, Any]], target: int, seed: str
) -> list[dict[str, Any]]:
    if target > len(rows):
        raise ValueError(f"Cannot select {target} rows from {len(rows)} candidates")
    groups: dict[tuple[str, str, bool, bool], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[_stratum(row)].append(row)
    quotas: dict[tuple[str, str, bool, bool], int] = {}
    fractions: list[tuple[float, str, tuple[str, str, bool, bool]]] = []
    assigned = 0
    for key, members in groups.items():
        exact = target * len(members) / len(rows)
        quota = min(len(members), math.floor(exact))
        quotas[key] = quota
        assigned += quota
        fractions.append((exact - quota, _stable_rank(seed, repr(key)), key))
    for _, _, key in sorted(fractions, reverse=True):
        if assigned >= target:
            break
        if quotas[key] < len(groups[key]):
            quotas[key] += 1
            assigned += 1
    if assigned < target:
        for key in sorted(groups, key=lambda value: _stable_rank(seed, repr(value))):
            while assigned < target and quotas[key] < len(groups[key]):
                quotas[key] += 1
                assigned += 1
    selected: list[dict[str, Any]] = []
    for key, members in groups.items():
        ordered = sorted(
            members,
            key=lambda row: _stable_rank(
                seed, str(row.get("sampling_key") or row["study_id"])
            ),
        )
        selected.extend(ordered[: quotas[key]])
    return sorted(selected, key=lambda row: str(row["study_id"]))


def _resolve_source_path(config: MatcherConfig, value: str) -> Path:
    candidate = Path(value)
    return candidate if candidate.is_absolute() else config.config_path.parent / candidate


def refresh_publication_identifiers(profile: dict[str, Any]) -> dict[str, Any]:
    """Refresh metadata-only lookup fields without changing any embedding text."""
    text = "\n".join(str(v) for v in (profile.get("title"), profile.get("abstract"), *(profile.get("authors") or [])) if v)
    return {**profile, "registration_ids": sorted(set(profile.get("registration_ids") or []) | set(registration_ids_in_text(text)))}


def build_publication_profile(config: MatcherConfig, publication: dict[str, Any]) -> dict[str, Any]:
    publication_id = str(publication["publication_id"])
    publication_type = str(publication["publication_type"])
    if publication_type in {"pubmed_article", "bibliographic_report"}:
        title = " ".join(str(publication.get("title") or "").split())
        abstract = " ".join(str(publication.get("abstract") or "").split())
        embedding_text = "\n".join(value for value in (title, abstract) if value)
        visible_text = "\n".join(value for value in (title, abstract, *(publication.get("authors") or [])) if value)
        profile = {
            "publication_id": publication_id,
            "publication_type": publication_type,
            "source_dataset": publication.get("source_dataset"),
            "source_report_id": publication.get("source_report_id"),
            "pmid": publication.get("pmid"),
            "title": title or None,
            "abstract": abstract or None,
            "authors": publication.get("authors") or [],
            "doi": publication.get("doi"),
            "journal": publication.get("journal"),
            "year": publication.get("year"),
            "mesh_terms": publication.get("mesh_terms") or [],
            "registration_ids": registration_ids_in_text(visible_text),
            "local_pdf": (publication.get("pdf") or {}).get("local_file"),
        }
    elif publication_type == "who_trial_registration":
        html_path = _resolve_source_path(config, str(publication.get("html_path") or ""))
        fields = parse_who_html(html_path) if html_path.is_file() else {}
        embedding_text = who_embedding_text(fields)
        profile = {
            "publication_id": publication_id,
            "publication_type": publication_type,
            "title": fields.get("public_title") or fields.get("scientific_title") or publication.get("title"),
            "year": None,
            "trial_registration_id": publication.get("trial_registration_id"),
            "registries": publication.get("registries") or [],
            "who_fields": fields,
            "registration_ids": [publication.get("trial_registration_id")]
            if publication.get("trial_registration_id")
            else [],
            "html_sha256": publication.get("html_sha256"),
        }
    else:
        raise ValueError(f"Unsupported publication type: {publication_type}")
    profile["embedding_text"] = embedding_text
    profile["embedding_text_sha256"] = sha256_text(embedding_text)
    profile["embedding_eligible"] = bool(embedding_text.strip())
    profile["profile_schema_version"] = PROFILE_SCHEMA_VERSION
    return profile


def _candidate_row(
    study: dict[str, Any],
    publication_by_id: dict[str, dict[str, Any]],
    study_entity_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    publications = [publication_by_id[value] for value in study.get("publication_ids") or []]
    query = latest_pubmed_publication(publications)
    return {
        "study_id": str(study["study_id"]),
        "category_ids": sorted(study.get("category_ids") or []),
        "publication_ids": sorted(str(value) for value in study.get("publication_ids") or []),
        "publication_count": len(publications),
        "pubmed_publication_count": sum(row.get("publication_type") == "pubmed_article" for row in publications),
        "who_publication_count": sum(row.get("publication_type") == "who_trial_registration" for row in publications),
        "has_who": any(row.get("publication_type") == "who_trial_registration" for row in publications),
        "study_entities": [
            study_entity_by_id[str(value)]
            for value in study.get("study_entity_ids") or []
            if str(value) in study_entity_by_id
        ],
        "query_publication_id": str(query["publication_id"]),
        "query_year": query.get("year"),
    }


def load_stage07_candidates(
    config: MatcherConfig,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Path]]:
    final_dir = config.paths.final_dir
    selected_path = final_dir / "selected_evaluation_dataset.jsonl"
    publications_path = final_dir / "publications.jsonl"
    if not selected_path.is_file() or not publications_path.is_file():
        raise FileNotFoundError("Stage 07 selected dataset and publications are required")
    publication_by_id = {
        str(row["publication_id"]): row for row in read_jsonl(publications_path)
    }
    study_entities_path = final_dir / "study_entities.jsonl"
    study_entity_by_id = (
        {
            str(row["study_entity_id"]): row
            for row in read_jsonl(study_entities_path)
        }
        if study_entities_path.is_file()
        else {}
    )
    candidates = [
        _candidate_row(row, publication_by_id, study_entity_by_id)
        for row in read_jsonl(selected_path)
    ]
    input_paths = {
        "selected_evaluation_dataset.jsonl": selected_path,
        "publications.jsonl": publications_path,
    }
    if study_entities_path.is_file():
        input_paths["study_entities.jsonl"] = study_entities_path
    included_manifest = final_dir.parent / "manifests" / "02-included.json"
    if included_manifest.is_file():
        input_paths["02-included-manifest.json"] = included_manifest
    return candidates, publication_by_id, input_paths


def _append_unique(target: list[Any], value: Any) -> None:
    if value is None or value == "" or value == []:
        return
    values = value if isinstance(value, list) else [value]
    for item in values:
        if item is None or item == "":
            continue
        normalized = " ".join(str(item).split())
        if normalized and normalized not in target:
            target.append(normalized)


def build_study_profile(
    config: MatcherConfig,
    row: dict[str, Any],
    review_cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if row.get("source_dataset") == "alessandro":
        return build_alessandro_study_profile(row)
    entities = list(row.get("study_entities") or [])
    profile: dict[str, Any] = {
        "study_id": row["study_id"],
        "category_ids": row["category_ids"],
        "publication_ids": row["publication_ids"],
        "publication_count": row["publication_count"],
        "pubmed_publication_count": row["pubmed_publication_count"],
        "who_publication_count": row["who_publication_count"],
        "has_multiple_publications": row["publication_count"] > 1,
        "study_names": [],
        "trial_registration_ids": [],
        "source_reviews": [],
        "characteristics": {
            "comparisons": [],
            "countries": [],
            "durations": [],
            "sample_sizes": [],
            "study_statuses": [],
            "methods": [],
            "participants": [],
            "interventions": [],
            "outcomes": [],
            "notes": [],
        },
        "study_profile_schema_version": STUDY_PROFILE_SCHEMA_VERSION,
    }
    seen_reviews: set[tuple[str, str]] = set()
    reviews_dir = config.paths.final_dir.parent / "02_included" / "reviews"
    for entity in entities:
        _append_unique(profile["study_names"], entity.get("study_short_name"))
        _append_unique(
            profile["trial_registration_ids"],
            entity.get("trial_registration_ids") or [],
        )
        review_key = (
            str(entity.get("review_doi") or ""),
            str(entity.get("review_title") or ""),
        )
        if review_key not in seen_reviews:
            seen_reviews.add(review_key)
            profile["source_reviews"].append(
                {
                    "review_doi": entity.get("review_doi"),
                    "review_title": entity.get("review_title"),
                    "relationship_type": entity.get("relationship_type"),
                }
            )
        source_file = str(entity.get("source_file") or "")
        study_index = entity.get("study_index")
        source_path = reviews_dir / source_file
        if not source_file or study_index is None or not source_path.is_file():
            continue
        review = review_cache.get(source_file)
        if review is None:
            review = read_json(source_path)
            review_cache[source_file] = review
        studies = review.get("studies") or []
        try:
            source_study = studies[int(study_index)]
        except (IndexError, TypeError, ValueError):
            continue
        _append_unique(profile["study_names"], source_study.get("short_name"))
        _append_unique(
            profile["trial_registration_ids"],
            [
                source_study.get("trial_registration_id"),
                source_study.get("isrctn"),
            ],
        )
        characteristics = source_study.get("characteristics") or {}
        mappings = {
            "comparisons": source_study.get("comparison"),
            "countries": source_study.get("countries"),
            "durations": source_study.get("duration"),
            "sample_sizes": source_study.get("number_of_participants"),
            "study_statuses": source_study.get("status_of_study"),
            "methods": characteristics.get("methods_raw"),
            "participants": characteristics.get("participants_raw"),
            "interventions": characteristics.get("interventions_raw"),
            "outcomes": characteristics.get("outcomes_raw"),
            "notes": characteristics.get("notes_raw"),
        }
        for key, value in mappings.items():
            _append_unique(profile["characteristics"][key], value)
    profile["study_names"].sort()
    profile["trial_registration_ids"].sort()
    profile["source_reviews"] = sorted(
        profile["source_reviews"],
        key=lambda value: (
            str(value.get("review_doi") or ""),
            str(value.get("review_title") or ""),
        ),
    )
    for values in profile["characteristics"].values():
        values.sort()
    return profile


def build_alessandro_study_profile(row: dict[str, Any]) -> dict[str, Any]:
    source = row.get("source_study") or {}
    characteristics = source.get("characteristics") or {}

    def values(value: Any) -> list[str]:
        raw_values = value if isinstance(value, list) else [value]
        return sorted(
            {
                " ".join(str(item).split())
                for item in raw_values
                if item is not None and " ".join(str(item).split())
            }
        )

    participant_values = values(characteristics.get("participants"))
    duration_values = values(characteristics.get("duration"))
    return {
        "study_id": row["study_id"],
        "source_dataset": "alessandro",
        "source_study_index": row.get("source_study_index"),
        "category_ids": sorted(row.get("category_ids") or []),
        "publication_ids": sorted(row.get("publication_ids") or []),
        "publication_count": int(row["publication_count"]),
        "pubmed_publication_count": 0,
        "who_publication_count": 0,
        "bibliographic_publication_count": int(row["publication_count"]),
        "has_multiple_publications": int(row["publication_count"]) > 1,
        "study_names": values(source.get("short_name")),
        "trial_registration_ids": sorted(row.get("trial_registration_ids") or []),
        "source_reviews": [],
        "characteristics": {
            "comparisons": [],
            "conditions": values(characteristics.get("conditions") or []),
            "countries": [],
            "durations": duration_values,
            "sample_sizes": participant_values,
            "study_statuses": [],
            "methods": [],
            "participants": participant_values,
            "interventions": values(characteristics.get("interventions") or []),
            "outcomes": values(characteristics.get("outcomes") or []),
            "notes": [],
        },
        "study_profile_schema_version": STUDY_PROFILE_SCHEMA_VERSION,
    }


def dataset_input_paths(config: MatcherConfig) -> dict[str, Path]:
    if config.dataset.source == "cochrane_stage07":
        paths = {
            "selected_evaluation_dataset.jsonl": (
                config.paths.final_dir / "selected_evaluation_dataset.jsonl"
            ),
            "publications.jsonl": config.paths.final_dir / "publications.jsonl",
        }
        study_entities = config.paths.final_dir / "study_entities.jsonl"
        if study_entities.is_file():
            paths["study_entities.jsonl"] = study_entities
        return paths
    if config.dataset.source == "alessandro_json":
        if config.dataset.input_path is None:
            raise ValueError("Alessandro dataset source requires dataset.input_path")
        return {"studies_dataset.json": config.dataset.input_path}
    raise ValueError(f"Unsupported matcher dataset source: {config.dataset.source!r}")


def normalize_alessandro_dataset(
    config: MatcherConfig,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Path]]:
    from .alessandro import (
        ALESSANDRO_NORMALIZATION_SCHEMA_VERSION,
        load_alessandro_candidates,
    )

    if config.dataset.input_path is None:
        raise ValueError("Alessandro dataset source requires dataset.input_path")
    result = load_alessandro_candidates(
        config.dataset.input_path,
        ambiguous_publication_policy=config.dataset.ambiguous_publication_policy,
    )
    candidates = list(result["candidates"])
    publication_by_id = dict(result["publication_by_id"])
    publication_profiles = [
        build_publication_profile(config, publication_by_id[publication_id])
        for publication_id in sorted(publication_by_id)
    ]
    study_profiles = [build_alessandro_study_profile(row) for row in candidates]
    links = [
        {"study_id": row["study_id"], "publication_id": publication_id}
        for row in candidates
        for publication_id in sorted(row["publication_ids"])
    ]
    output_dir = config.dataset_dir
    write_jsonl(output_dir / "publication_profiles.jsonl", publication_profiles)
    write_jsonl(output_dir / "study_profiles.jsonl", study_profiles)
    write_jsonl(output_dir / "study_publication_links.jsonl", links)
    write_jsonl(output_dir / "ambiguity_audit.jsonl", result["ambiguity_audit"])
    write_jsonl(output_dir / "excluded_studies.jsonl", result["excluded_studies"])
    write_json(output_dir / "normalization_summary.json", result["statistics"])
    output_names = (
        "publication_profiles.jsonl",
        "study_profiles.jsonl",
        "study_publication_links.jsonl",
        "ambiguity_audit.jsonl",
        "excluded_studies.jsonl",
        "normalization_summary.json",
    )
    manifest = {
        "schema_version": ALESSANDRO_NORMALIZATION_SCHEMA_VERSION,
        "dataset_name": config.dataset.name,
        "dataset_source": config.dataset.source,
        "ambiguous_publication_policy": (
            config.dataset.ambiguous_publication_policy
        ),
        "input_files": {
            "studies_dataset.json": sha256_file(config.dataset.input_path)
        },
        "outputs": {
            name: sha256_file(output_dir / name) for name in output_names
        },
        "statistics": result["statistics"],
    }
    write_json(output_dir / "manifest.json", manifest)
    return (
        candidates,
        publication_by_id,
        {
            "studies_dataset.json": config.dataset.input_path,
            "normalization_manifest.json": output_dir / "manifest.json",
        },
    )


def load_dataset_candidates(
    config: MatcherConfig,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Path]]:
    if config.dataset.source == "cochrane_stage07":
        return load_stage07_candidates(config)
    if config.dataset.source == "alessandro_json":
        return normalize_alessandro_dataset(config)
    raise ValueError(f"Unsupported matcher dataset source: {config.dataset.source!r}")


def write_sample_dataset(
    config: MatcherConfig,
    *,
    selected: list[dict[str, Any]],
    publication_by_id: dict[str, dict[str, Any]],
    output_dir: Path,
    sample_name: str,
    seed: str,
    input_paths: dict[str, Path],
    extra_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    selected = sorted(selected, key=lambda row: str(row["study_id"]))
    selected_multi = [row for row in selected if row["publication_count"] > 1]
    selected_singletons = [row for row in selected if row["publication_count"] == 1]
    selected_publication_ids = sorted(
        {publication_id for row in selected for publication_id in row["publication_ids"]}
    )
    publication_profiles = [
        build_publication_profile(config, publication_by_id[publication_id])
        for publication_id in selected_publication_ids
    ]
    review_cache: dict[str, dict[str, Any]] = {}
    study_profiles = [
        build_study_profile(config, row, review_cache) for row in selected
    ]
    benchmark_queries = [
        {
            "query_id": f"query:{row['query_publication_id']}",
            "query_publication_id": row["query_publication_id"],
            "expected_decision": "match_existing"
            if row["publication_count"] > 1
            else "create_new",
            "expected_study_id": row["study_id"]
            if row["publication_count"] > 1
            else None,
            "source_study_id": row["study_id"],
            "category_ids": row["category_ids"],
            "study_publication_count": row["publication_count"],
            "query_year": row["query_year"],
            "has_who_evidence": row["has_who"],
        }
        for row in selected
    ]
    write_jsonl(output_dir / "publication_profiles.jsonl", publication_profiles)
    write_jsonl(output_dir / "study_profiles.jsonl", study_profiles)
    write_jsonl(output_dir / "benchmark_queries.jsonl", benchmark_queries)
    category_counts = Counter(
        category for row in selected for category in row.get("category_ids") or []
    )
    summary = {
        "sample_name": sample_name,
        "seed": seed,
        "study_count": len(selected),
        "multi_publication_study_count": len(selected_multi),
        "singleton_study_count": len(selected_singletons),
        "publication_count": len(publication_profiles),
        "pubmed_publication_count": sum(
            row["publication_type"] == "pubmed_article" for row in publication_profiles
        ),
        "who_publication_count": sum(
            row["publication_type"] == "who_trial_registration" for row in publication_profiles
        ),
        "bibliographic_publication_count": sum(
            row["publication_type"] == "bibliographic_report"
            for row in publication_profiles
        ),
        "embedding_eligible_publication_count": sum(
            bool(row["embedding_eligible"]) for row in publication_profiles
        ),
        "existing_study_query_count": len(selected_multi),
        "new_study_query_count": len(selected_singletons),
        "category_study_memberships": dict(sorted(category_counts.items())),
        "year_buckets": dict(sorted(Counter(year_bucket(row["query_year"]) for row in selected).items())),
        "studies_with_who_evidence": sum(bool(row["has_who"]) for row in selected),
    }
    write_json(output_dir / "sample_summary.json", summary)
    output_names = (
        "publication_profiles.jsonl",
        "study_profiles.jsonl",
        "benchmark_queries.jsonl",
        "sample_summary.json",
    )
    manifest = {
        "schema_version": "study-matcher-sample-manifest-v2",
        "config_hash": config.config_hash,
        "input_files": {
            name: sha256_file(path) for name, path in sorted(input_paths.items())
        },
        "selected_study_ids": [row["study_id"] for row in selected],
        "selected_query_publication_ids": [row["query_publication_id"] for row in selected],
        "outputs": {name: sha256_file(output_dir / name) for name in output_names},
        "statistics": summary,
        **(extra_manifest or {}),
    }
    write_json(output_dir / "manifest.json", manifest)
    return summary


def prepare_mvp_dataset(config: MatcherConfig) -> dict[str, Any]:
    candidates, publication_by_id, input_paths = load_dataset_candidates(config)
    excluded_study_ids: set[str] = set()
    exclusion_hashes: dict[str, str] = {}
    for path in config.sample.exclusion_manifests:
        manifest = read_json(path)
        study_ids = {str(value) for value in manifest.get("selected_study_ids") or []}
        for values in (manifest.get("split_study_ids") or {}).values():
            study_ids.update(str(value) for value in values)
        if not study_ids:
            raise ValueError(f"Exclusion manifest has no study IDs: {path}")
        excluded_study_ids.update(study_ids)
        exclusion_hashes[str(path)] = sha256_file(path)
    candidates = [
        row for row in candidates if str(row["study_id"]) not in excluded_study_ids
    ]
    multi_candidates = [row for row in candidates if row["publication_count"] > 1]
    singleton_candidates = [row for row in candidates if row["publication_count"] == 1]
    selected_multi = proportional_stratified_sample(
        multi_candidates, config.sample.multi_studies, f"{config.sample.seed}:multi"
    )
    selected_singletons = proportional_stratified_sample(
        singleton_candidates,
        config.sample.singleton_studies,
        f"{config.sample.seed}:singleton",
    )
    return write_sample_dataset(
        config,
        selected=selected_multi + selected_singletons,
        publication_by_id=publication_by_id,
        output_dir=config.sample_dir,
        sample_name=config.sample.name,
        seed=config.sample.seed,
        input_paths=input_paths,
        extra_manifest={
            "dataset_name": config.dataset.name,
            "dataset_source": config.dataset.source,
            "ambiguous_publication_policy": (
                config.dataset.ambiguous_publication_policy
            ),
            "excluded_study_id_count": len(excluded_study_ids),
            "exclusion_manifest_sha256": exclusion_hashes,
        },
    )
