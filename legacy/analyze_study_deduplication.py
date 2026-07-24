from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator


DEFAULT_PMID_RECORDS = Path(".cache/cochrane_pmid_dataset/pmid_records_by_pmid.jsonl")
DEFAULT_OPENALEX_WORKS = Path(".cache/openalex_oa_status/openalex_works_by_pmid.jsonl")
DEFAULT_SELECTED_RECORDS = Path(
    ".cache/cochrane_pubmed_selected_pdf_available_analysis/"
    "selected_pdf_available_records.jsonl"
)
DEFAULT_FINAL_DATASET = Path(
    ".cache/cochrane_llm_dataset/"
    "selected_pdf_available_category_year_included_studies_dataset.json"
)
DEFAULT_CANDIDATES = Path(
    ".cache/trial_registration_candidates/study_trial_registration_candidates.jsonl"
)
DEFAULT_HTML_MANIFEST = Path(".cache/trial_registration_lookup/html/manifest.jsonl")
DEFAULT_OUTPUT_DIR = Path(".cache/study_deduplication")


CATEGORY_LABELS = {
    "cancer": "Cancer / neoplasms",
    "cardiovascular_diseases": "Cardiovascular diseases",
    "infections": "Infections",
    "mental_disorders_f03": "Mental disorders (F03)",
}


class DisjointSet:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}

    def add(self, value: str) -> None:
        if value not in self.parent:
            self.parent[value] = value
            self.rank[value] = 0

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        self.add(left)
        self.add(right)
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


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
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def occurrence_study_id(occurrence: dict[str, Any]) -> str:
    return "::".join(
        [
            str(occurrence.get("source_file") or ""),
            str(occurrence.get("source_section") or ""),
            str(occurrence.get("review_doi") or ""),
            str(occurrence.get("study_index") or ""),
            str(
                occurrence.get("study_canonical_key")
                or occurrence.get("study_short_name")
                or ""
            ),
        ]
    )


def stable_cluster_id(study_ids: Iterable[str]) -> str:
    digest = hashlib.sha1("\n".join(sorted(study_ids)).encode("utf-8")).hexdigest()
    return f"study_cluster_{digest[:16]}"


def review_doi_from_study_id(study_id: str) -> str:
    parts = study_id.split("::")
    return parts[2] if len(parts) > 2 else ""


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    return len(left & right) / len(left | right)


def normalize_study_name(value: str) -> str:
    text = value.lower()
    text = re.sub(r"\{.*?\}|\(.*?\)|\[.*?\]", " ", text)
    text = re.sub(
        r"\b(published|unpublished|data|only|trial|study|the|and|or|vs|versus)\b",
        " ",
        text,
    )
    text = re.sub(r"\b(?:19|20)\d{2}[a-z]?\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    tokens = [token for token in text.split() if len(token) > 1]
    return " ".join(tokens[:6])


def compatible_study_names(
    left_names: Iterable[str],
    right_names: Iterable[str],
) -> bool:
    left = {
        normalized
        for name in left_names
        if (normalized := normalize_study_name(name or ""))
    }
    right = {
        normalized
        for name in right_names
        if (normalized := normalize_study_name(name or ""))
    }
    for left_name in left:
        for right_name in right:
            if left_name == right_name:
                return True
            left_tokens = set(left_name.split())
            right_tokens = set(right_name.split())
            if not left_tokens or not right_tokens:
                continue
            shared = left_tokens & right_tokens
            if len(shared) >= 2 and len(shared) / min(
                len(left_tokens), len(right_tokens)
            ) >= 0.67:
                return True
    return False


def load_openalex_pdf_pmids(path: Path) -> set[str]:
    return {
        str(row["pmid"])
        for row in read_jsonl(path)
        if row.get("has_pdf_available") and row.get("pmid")
    }


def load_selected_valid_year_pmids(path: Path) -> set[str]:
    return {
        str(row["pmid"])
        for row in read_jsonl(path)
        if row.get("valid_year") and row.get("pmid")
    }


def build_stage_study_pmids(
    pmid_records_path: Path,
    openalex_pdf_pmids: set[str],
    selected_valid_year_pmids: set[str],
) -> dict[str, dict[str, set[str]]]:
    stages: dict[str, dict[str, set[str]]] = {
        "pmid_any": defaultdict(set),
        "pmid_included": defaultdict(set),
        "openalex_pdf_any": defaultdict(set),
        "openalex_pdf_included": defaultdict(set),
        "selected_categories_valid_year_any_membership": defaultdict(set),
        "selected_categories_valid_year_included": defaultdict(set),
    }

    for row in read_jsonl(pmid_records_path):
        pmid = str(row["pmid"])
        for occurrence in row.get("occurrences") or []:
            study_id = occurrence_study_id(occurrence)
            is_included = bool(occurrence.get("included_in_review"))

            stages["pmid_any"][study_id].add(pmid)
            if is_included:
                stages["pmid_included"][study_id].add(pmid)

            if pmid in openalex_pdf_pmids:
                stages["openalex_pdf_any"][study_id].add(pmid)
                if is_included:
                    stages["openalex_pdf_included"][study_id].add(pmid)

            if pmid in selected_valid_year_pmids:
                stages["selected_categories_valid_year_any_membership"][study_id].add(
                    pmid
                )
                if is_included:
                    stages["selected_categories_valid_year_included"][study_id].add(
                        pmid
                    )

    return stages


def build_clusters(
    study_pmids: dict[str, set[str]],
    study_trial_ids: dict[str, set[str]] | None = None,
) -> dict[str, list[str]]:
    study_trial_ids = study_trial_ids or {}
    dsu = DisjointSet()
    identifier_to_studies: dict[str, list[str]] = defaultdict(list)

    for study_id, pmids in study_pmids.items():
        dsu.add(study_id)
        for pmid in pmids:
            identifier_to_studies[f"pmid:{pmid}"].append(study_id)
        for trial_id in study_trial_ids.get(study_id, set()):
            identifier_to_studies[f"trial_registration:{trial_id}"].append(study_id)

    for study_ids in identifier_to_studies.values():
        if len(study_ids) < 2:
            continue
        first = study_ids[0]
        for study_id in study_ids[1:]:
            dsu.union(first, study_id)

    clusters: dict[str, list[str]] = defaultdict(list)
    for study_id in study_pmids:
        clusters[dsu.find(study_id)].append(study_id)
    return clusters


def build_conservative_cross_review_clusters(
    study_pmids: dict[str, set[str]],
    study_trial_ids: dict[str, set[str]],
    study_names: dict[str, set[str]],
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Merge only high-confidence cross-review duplicate study entities.

    This deliberately avoids treating a broad Cochrane aggregate row as a bridge
    that can transitively merge distinct trials.
    """

    dsu = DisjointSet()
    identifier_to_studies: dict[str, list[str]] = defaultdict(list)
    for study_id, pmids in study_pmids.items():
        dsu.add(study_id)
        for pmid in pmids:
            identifier_to_studies[f"pmid:{pmid}"].append(study_id)
        for trial_id in study_trial_ids.get(study_id, set()):
            identifier_to_studies[f"trial_registration:{trial_id}"].append(study_id)

    accepted_edge_reasons = Counter()
    skipped_same_review_candidate_pairs = 0
    candidate_pair_count = 0
    for study_ids in identifier_to_studies.values():
        if len(study_ids) < 2:
            continue
        for index, left in enumerate(study_ids):
            for right in study_ids[index + 1 :]:
                candidate_pair_count += 1
                if review_doi_from_study_id(left) == review_doi_from_study_id(right):
                    skipped_same_review_candidate_pairs += 1
                    continue

                reasons = []
                shared_trial_ids = study_trial_ids.get(left, set()) & study_trial_ids.get(
                    right, set()
                )
                if shared_trial_ids:
                    trial_similarity = jaccard(
                        study_trial_ids.get(left, set()),
                        study_trial_ids.get(right, set()),
                    )
                    if trial_similarity >= 0.5 or min(
                        len(study_trial_ids.get(left, set())),
                        len(study_trial_ids.get(right, set())),
                    ) == 1:
                        reasons.append("shared_trial_registration_id")

                shared_pmids = study_pmids[left] & study_pmids[right]
                if shared_pmids:
                    pmid_similarity = jaccard(study_pmids[left], study_pmids[right])
                    if pmid_similarity >= 0.5:
                        reasons.append("shared_pmid_high_overlap")
                    elif compatible_study_names(
                        study_names.get(left, set()),
                        study_names.get(right, set()),
                    ):
                        reasons.append("shared_pmid_compatible_name")

                if reasons:
                    dsu.union(left, right)
                    accepted_edge_reasons["+".join(reasons)] += 1

    clusters: dict[str, list[str]] = defaultdict(list)
    for study_id in study_pmids:
        clusters[dsu.find(study_id)].append(study_id)

    diagnostics = {
        "candidate_pair_count": candidate_pair_count,
        "skipped_same_review_candidate_pairs": skipped_same_review_candidate_pairs,
        "accepted_edge_reasons": dict(sorted(accepted_edge_reasons.items())),
    }
    return clusters, diagnostics


def summarize_clusters(clusters: dict[str, list[str]], study_count: int) -> dict[str, Any]:
    size_counts = Counter(len(study_ids) for study_ids in clusters.values())
    return {
        "study_entity_count_before_deduplication": study_count,
        "deduplicated_study_cluster_count": len(clusters),
        "duplicate_study_entities_removed": study_count - len(clusters),
        "multi_entity_cluster_count": sum(
            count for size, count in size_counts.items() if size > 1
        ),
        "max_cluster_size": max(size_counts, default=0),
        "cluster_size_distribution": {
            str(size): count for size, count in sorted(size_counts.items())
        },
    }


def load_final_dataset(
    path: Path,
) -> tuple[
    dict[str, set[str]],
    dict[str, set[str]],
    dict[str, dict[str, set[str]]],
]:
    payload = read_json(path)
    study_pmids: dict[str, set[str]] = defaultdict(set)
    study_categories: dict[str, set[str]] = defaultdict(set)
    study_metadata: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {
            "review_dois": set(),
            "review_titles": set(),
            "source_files": set(),
            "study_short_names": set(),
            "study_canonical_keys": set(),
        }
    )

    for record in payload.get("records") or []:
        pmid = str(record["publication"]["pmid"])
        category_ids = set(record.get("stratification", {}).get("category_ids") or [])
        for membership in record["ground_truth"].get("cochrane_study_memberships") or []:
            study_id = membership["study_id"]
            study_pmids[study_id].add(pmid)
            study_categories[study_id].update(category_ids)
            metadata = study_metadata[study_id]
            for source_key, target_key in [
                ("review_doi", "review_dois"),
                ("review_title", "review_titles"),
                ("source_file", "source_files"),
                ("study_short_name", "study_short_names"),
                ("study_canonical_key", "study_canonical_keys"),
            ]:
                value = membership.get(source_key)
                if value:
                    metadata[target_key].add(str(value))

    return study_pmids, study_categories, study_metadata


def load_candidate_trial_ids(path: Path) -> dict[str, set[str]]:
    study_trial_ids: dict[str, set[str]] = defaultdict(set)
    for row in read_jsonl(path):
        for trial_id in row.get("trial_registration_ids") or []:
            study_trial_ids[row["study_id"]].add(str(trial_id))
    return study_trial_ids


def load_stored_who_ids(path: Path) -> dict[str, set[str]]:
    study_who_ids: dict[str, set[str]] = defaultdict(set)
    for row in read_jsonl(path):
        if not row.get("stored") or not row.get("contains_original_id"):
            continue
        trial_id = str(row["trial_registration_id"])
        for study_id in row.get("study_ids") or []:
            study_who_ids[study_id].add(trial_id)
    return study_who_ids


def final_cluster_rows(
    clusters: dict[str, list[str]],
    study_pmids: dict[str, set[str]],
    study_categories: dict[str, set[str]],
    study_metadata: dict[str, dict[str, set[str]]],
    study_who_ids: dict[str, set[str]],
) -> list[dict[str, Any]]:
    rows = []
    for study_ids in clusters.values():
        pmids = set()
        who_ids = set()
        categories = set()
        metadata = {
            "review_dois": set(),
            "review_titles": set(),
            "source_files": set(),
            "study_short_names": set(),
            "study_canonical_keys": set(),
        }
        for study_id in study_ids:
            pmids.update(study_pmids.get(study_id, set()))
            who_ids.update(study_who_ids.get(study_id, set()))
            categories.update(study_categories.get(study_id, set()))
            for key, values in study_metadata.get(study_id, {}).items():
                metadata[key].update(values)

        publications = {f"pmid:{pmid}" for pmid in pmids} | {
            f"who_trialsearch:{trial_id}" for trial_id in who_ids
        }
        rows.append(
            {
                "cluster_id": stable_cluster_id(study_ids),
                "study_entity_count": len(study_ids),
                "study_ids": sorted(study_ids),
                "pmids": sorted(pmids, key=lambda value: int(value)),
                "stored_who_trialsearch_ids": sorted(who_ids),
                "publication_count": len(publications),
                "publication_ids": sorted(publications),
                "category_ids": sorted(categories),
                "category_names": [
                    CATEGORY_LABELS[category_id]
                    for category_id in sorted(categories)
                    if category_id in CATEGORY_LABELS
                ],
                "review_dois": sorted(metadata["review_dois"]),
                "review_titles": sorted(metadata["review_titles"]),
                "source_files": sorted(metadata["source_files"]),
                "study_short_names": sorted(metadata["study_short_names"]),
                "study_canonical_keys": sorted(metadata["study_canonical_keys"]),
            }
        )
    return sorted(
        rows,
        key=lambda row: (
            -row["study_entity_count"],
            -row["publication_count"],
            row["cluster_id"],
        ),
    )


def summarize_final_clusters(rows: list[dict[str, Any]]) -> dict[str, Any]:
    publication_counts = Counter(row["publication_count"] for row in rows)
    unique_pmids = {
        pmid for row in rows for pmid in row.get("pmids") or []
    }
    unique_who_ids = {
        trial_id for row in rows for trial_id in row.get("stored_who_trialsearch_ids") or []
    }
    return {
        "deduplicated_study_cluster_count": len(rows),
        "clusters_with_one_publication": sum(1 for row in rows if row["publication_count"] == 1),
        "clusters_with_more_than_one_publication": sum(
            1 for row in rows if row["publication_count"] > 1
        ),
        "unique_pmid_count": len(unique_pmids),
        "unique_who_trialsearch_html_count": len(unique_who_ids),
        "unique_publication_count": len(unique_pmids) + len(unique_who_ids),
        "study_publication_link_count": sum(row["publication_count"] for row in rows),
        "publication_count_distribution_by_cluster": {
            str(count): cluster_count for count, cluster_count in sorted(publication_counts.items())
        },
    }


def summarize_final_categories(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    category_rows = []
    for category_id, category_name in CATEGORY_LABELS.items():
        category_clusters = [
            row for row in rows if category_id in set(row.get("category_ids") or [])
        ]
        unique_publications = {
            publication
            for row in category_clusters
            for publication in row.get("publication_ids") or []
        }
        category_rows.append(
            {
                "category_id": category_id,
                "category_name": category_name,
                "deduplicated_study_cluster_count": len(category_clusters),
                "clusters_with_one_publication": sum(
                    1 for row in category_clusters if row["publication_count"] == 1
                ),
                "clusters_with_more_than_one_publication": sum(
                    1 for row in category_clusters if row["publication_count"] > 1
                ),
                "unique_publication_count": len(unique_publications),
                "study_publication_link_count": sum(
                    row["publication_count"] for row in category_clusters
                ),
            }
        )
    return category_rows


def build_summary(args: argparse.Namespace) -> dict[str, Any]:
    started_at = time.monotonic()
    openalex_pdf_pmids = load_openalex_pdf_pmids(args.openalex_works)
    selected_valid_year_pmids = load_selected_valid_year_pmids(args.selected_records)
    stage_study_pmids = build_stage_study_pmids(
        args.pmid_records,
        openalex_pdf_pmids,
        selected_valid_year_pmids,
    )

    stage_summaries = {}
    for stage_name, study_pmids in stage_study_pmids.items():
        clusters = build_clusters(study_pmids)
        stage_summaries[stage_name] = summarize_clusters(clusters, len(study_pmids))

    final_study_pmids, final_study_categories, final_study_metadata = load_final_dataset(
        args.final_dataset
    )
    candidate_trial_ids = load_candidate_trial_ids(args.candidates)
    stored_who_ids = load_stored_who_ids(args.html_manifest)
    final_study_names = {
        study_id: (
            final_study_metadata.get(study_id, {}).get("study_short_names", set())
            | final_study_metadata.get(study_id, {}).get("study_canonical_keys", set())
        )
        for study_id in final_study_pmids
    }
    final_aggressive_clusters = build_clusters(final_study_pmids, stored_who_ids)
    final_conservative_clusters, final_conservative_diagnostics = (
        build_conservative_cross_review_clusters(
            final_study_pmids,
            stored_who_ids,
            final_study_names,
        )
    )
    final_rows = final_cluster_rows(
        final_conservative_clusters,
        final_study_pmids,
        final_study_categories,
        final_study_metadata,
        stored_who_ids,
    )
    final_cluster_summary = summarize_final_clusters(final_rows)
    final_category_rows = summarize_final_categories(final_rows)

    final_pmid_only_clusters = build_clusters(final_study_pmids)
    final_candidate_trial_clusters = build_clusters(final_study_pmids, candidate_trial_ids)

    return {
        "created_at_epoch": int(time.time()),
        "elapsed_seconds": round(time.monotonic() - started_at, 3),
        "method": {
            "dedupe_unit_before": "review-specific Cochrane study entity",
            "dedupe_unit_after": "study identity cluster",
            "primary_rule": (
                "Use conservative cross-review pairwise merging. Merge two study "
                "entities only when they are from different Cochrane reviews and share "
                "a stored WHO TrialSearch/trial registration ID, or share a PMID with "
                "high PMID-set overlap or compatible study names."
            ),
            "why_not_titles": (
                "Study names/canonical keys are noisy and review-specific, so they are "
                "only secondary evidence when a PMID is already shared; they are not "
                "used as standalone merge keys."
            ),
            "caveat": (
                "Same-review shared identifiers are skipped by default because Cochrane "
                "often intentionally splits one article into multiple study/comparison "
                "rows. Those rows should be audited rather than auto-merged."
            ),
        },
        "stage_summaries_pmid_identifier_closure": stage_summaries,
        "final_selected_included_after_who": {
            "pmid_only_dedup": summarize_clusters(
                final_pmid_only_clusters, len(final_study_pmids)
            ),
            "aggressive_pmid_plus_accepted_trial_id_closure": summarize_clusters(
                final_candidate_trial_clusters, len(final_study_pmids)
            ),
            "aggressive_pmid_plus_stored_who_id_closure": summarize_clusters(
                final_aggressive_clusters, len(final_study_pmids)
            ),
            "conservative_cross_review_dedup": {
                **summarize_clusters(final_conservative_clusters, len(final_study_pmids)),
                **final_cluster_summary,
                "diagnostics": final_conservative_diagnostics,
            },
            "category_distribution": final_category_rows,
        },
        "paths": {
            "pmid_records": str(args.pmid_records),
            "openalex_works": str(args.openalex_works),
            "selected_records": str(args.selected_records),
            "final_dataset": str(args.final_dataset),
            "candidates": str(args.candidates),
            "html_manifest": str(args.html_manifest),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze study-level deduplication with stable identifier clusters."
    )
    parser.add_argument("--pmid-records", type=Path, default=DEFAULT_PMID_RECORDS)
    parser.add_argument("--openalex-works", type=Path, default=DEFAULT_OPENALEX_WORKS)
    parser.add_argument("--selected-records", type=Path, default=DEFAULT_SELECTED_RECORDS)
    parser.add_argument("--final-dataset", type=Path, default=DEFAULT_FINAL_DATASET)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--html-manifest", type=Path, default=DEFAULT_HTML_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = build_summary(args)
    final_study_pmids, final_study_categories, final_study_metadata = load_final_dataset(
        args.final_dataset
    )
    stored_who_ids = load_stored_who_ids(args.html_manifest)
    final_study_names = {
        study_id: (
            final_study_metadata.get(study_id, {}).get("study_short_names", set())
            | final_study_metadata.get(study_id, {}).get("study_canonical_keys", set())
        )
        for study_id in final_study_pmids
    }
    final_clusters, _ = build_conservative_cross_review_clusters(
        final_study_pmids,
        stored_who_ids,
        final_study_names,
    )
    cluster_rows = final_cluster_rows(
        final_clusters,
        final_study_pmids,
        final_study_categories,
        final_study_metadata,
        stored_who_ids,
    )

    summary_path = output_dir / "summary.json"
    clusters_path = output_dir / "selected_included_study_clusters.jsonl"
    category_path = output_dir / "selected_included_category_dedup_summary.csv"
    stages_path = output_dir / "pipeline_stage_dedup_summary.csv"

    write_json(summary_path, summary)
    write_jsonl(clusters_path, cluster_rows)

    category_rows = summary["final_selected_included_after_who"]["category_distribution"]
    write_csv(
        category_path,
        category_rows,
        [
            "category_id",
            "category_name",
            "deduplicated_study_cluster_count",
            "clusters_with_one_publication",
            "clusters_with_more_than_one_publication",
            "unique_publication_count",
            "study_publication_link_count",
        ],
    )
    stage_rows = [
        {"stage_id": stage_id, **stage_summary}
        for stage_id, stage_summary in summary[
            "stage_summaries_pmid_identifier_closure"
        ].items()
    ]
    write_csv(
        stages_path,
        stage_rows,
        [
            "stage_id",
            "study_entity_count_before_deduplication",
            "deduplicated_study_cluster_count",
            "duplicate_study_entities_removed",
            "multi_entity_cluster_count",
            "max_cluster_size",
        ],
    )

    print(json.dumps(summary["final_selected_included_after_who"], indent=2))
    print(f"Wrote {summary_path}")
    print(f"Wrote {clusters_path}")
    print(f"Wrote {category_path}")
    print(f"Wrote {stages_path}")


if __name__ == "__main__":
    main()
