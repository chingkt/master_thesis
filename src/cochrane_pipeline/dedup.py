from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterable


class DisjointSet:
    def __init__(self, values: Iterable[str] = ()) -> None:
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}
        for value in values:
            self.add(value)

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
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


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
    return " ".join(token for token in text.split()[:6] if len(token) > 1)


def compatible_study_names(left: Iterable[str], right: Iterable[str]) -> bool:
    left_names = {normalize_study_name(value) for value in left}
    right_names = {normalize_study_name(value) for value in right}
    left_names.discard("")
    right_names.discard("")
    for left_name in left_names:
        for right_name in right_names:
            if left_name == right_name:
                return True
            left_tokens = set(left_name.split())
            right_tokens = set(right_name.split())
            shared = left_tokens & right_tokens
            smaller = min(len(left_tokens), len(right_tokens))
            if smaller and len(shared) >= 2 and len(shared) / smaller >= 0.67:
                return True
    return False


def stable_cluster_id(study_entity_ids: Iterable[str]) -> str:
    content = "\n".join(sorted(study_entity_ids)).encode("utf-8")
    return f"study:{hashlib.sha256(content).hexdigest()[:20]}"


@dataclass(frozen=True)
class DedupResult:
    clusters: dict[str, list[str]]
    entity_to_cluster: dict[str, str]
    accepted_edges: list[dict[str, Any]]
    skipped_same_review: list[dict[str, Any]]
    blocked_transitive: list[dict[str, Any]]
    diagnostics: dict[str, Any]


def conservative_clusters(
    study_pmids: dict[str, set[str]],
    study_names: dict[str, set[str]],
    study_reviews: dict[str, str],
    *,
    verified_trial_ids: dict[str, set[str]] | None = None,
    initial_clusters: Iterable[Iterable[str]] | None = None,
    jaccard_threshold: float = 0.5,
) -> DedupResult:
    verified_trial_ids = verified_trial_ids or {}
    dsu = DisjointSet(study_pmids)
    component_reviews: dict[str, set[str]] = {
        study_id: {study_reviews.get(study_id, "")} for study_id in study_pmids
    }
    component_members: dict[str, set[str]] = {
        study_id: {study_id} for study_id in study_pmids
    }
    accepted: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    blocked_transitive: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()

    seeded_entities: set[str] = set()
    for members in initial_clusters or ():
        group = sorted(set(members))
        unknown = [study_id for study_id in group if study_id not in study_pmids]
        if unknown:
            raise ValueError(f"Initial cluster contains unknown study entities: {unknown}")
        overlap = seeded_entities & set(group)
        if overlap:
            raise ValueError(f"Initial clusters overlap: {sorted(overlap)}")
        seeded_entities.update(group)
        reviews = [study_reviews.get(study_id, "") for study_id in group]
        if len(reviews) != len(set(reviews)):
            raise ValueError("Initial cluster contains multiple entities from one review")
        for left, right in zip(group, group[1:]):
            left_root = dsu.find(left)
            right_root = dsu.find(right)
            if left_root == right_root:
                continue
            dsu.union(left, right)
            merged_root = dsu.find(left)
            merged_reviews = component_reviews.pop(left_root) | component_reviews.pop(
                right_root
            )
            merged_members = component_members.pop(left_root) | component_members.pop(
                right_root
            )
            component_reviews[merged_root] = merged_reviews
            component_members[merged_root] = merged_members
            reason_counts["inherited_pre_who_cluster"] += 1
            accepted.append(
                {
                    "left_study_entity_id": left,
                    "right_study_entity_id": right,
                    "shared_pmids": sorted(study_pmids[left] & study_pmids[right], key=int),
                    "pmid_jaccard": round(jaccard(study_pmids[left], study_pmids[right]), 6),
                    "shared_trial_registration_ids": [],
                    "reason": "inherited_pre_who_cluster",
                }
            )

    identifier_studies: dict[str, set[str]] = defaultdict(set)
    for study_id, pmids in study_pmids.items():
        for pmid in pmids:
            identifier_studies[f"pmid:{pmid}"].add(study_id)
        for trial_id in verified_trial_ids.get(study_id, set()):
            identifier_studies[f"trial:{trial_id}"].add(study_id)

    candidate_pairs: set[tuple[str, str]] = set()
    for study_ids in identifier_studies.values():
        candidate_pairs.update(tuple(sorted(pair)) for pair in combinations(sorted(study_ids), 2))

    shared_pmid_candidate_pairs = [
        (left, right)
        for left, right in sorted(candidate_pairs)
        if study_pmids[left] & study_pmids[right]
    ]
    threshold_tolerance = 1e-12
    reported_jaccard_thresholds = tuple(value / 10 for value in range(5, 11))
    pmid_jaccard_below_threshold = 0
    pmid_jaccard_at_threshold = 0
    pmid_jaccard_above_threshold = 0
    pmid_jaccard_scores: list[float] = []
    for left, right in shared_pmid_candidate_pairs:
        overlap = jaccard(study_pmids[left], study_pmids[right])
        pmid_jaccard_scores.append(overlap)
        if abs(overlap - jaccard_threshold) <= threshold_tolerance:
            pmid_jaccard_at_threshold += 1
        elif overlap < jaccard_threshold:
            pmid_jaccard_below_threshold += 1
        else:
            pmid_jaccard_above_threshold += 1

    pmid_jaccard_cumulative_threshold_counts = {
        f"{threshold:.1f}": sum(
            score + threshold_tolerance >= threshold
            for score in pmid_jaccard_scores
        )
        for threshold in reported_jaccard_thresholds
    }
    pmid_jaccard_interval_counts = {
        f"{lower / 10:.1f}_to_below_{(lower + 1) / 10:.1f}": 0
        for lower in range(10)
    }
    pmid_jaccard_interval_counts["1.0"] = 0
    for score in pmid_jaccard_scores:
        if abs(score - 1.0) <= threshold_tolerance:
            pmid_jaccard_interval_counts["1.0"] += 1
            continue
        lower = min(int(score * 10), 9)
        key = f"{lower / 10:.1f}_to_below_{(lower + 1) / 10:.1f}"
        pmid_jaccard_interval_counts[key] += 1

    for left, right in sorted(candidate_pairs):
        shared_pmids = study_pmids[left] & study_pmids[right]
        shared_trial_ids = verified_trial_ids.get(left, set()) & verified_trial_ids.get(
            right, set()
        )
        pmid_overlap = jaccard(study_pmids[left], study_pmids[right])
        same_review = study_reviews.get(left, "") == study_reviews.get(right, "")
        evidence = {
            "left_study_entity_id": left,
            "right_study_entity_id": right,
            "shared_pmids": sorted(shared_pmids, key=int),
            "pmid_jaccard": round(pmid_overlap, 6),
            "shared_trial_registration_ids": sorted(shared_trial_ids),
        }
        if same_review:
            skipped.append({**evidence, "reason": "same_review_requires_audit"})
            continue

        reasons: list[str] = []
        if shared_trial_ids:
            reasons.append("shared_verified_trial_registration_id")
        if shared_pmids and pmid_overlap >= jaccard_threshold:
            reasons.append("shared_pmid_high_overlap")
        elif shared_pmids and compatible_study_names(
            study_names.get(left, set()), study_names.get(right, set())
        ):
            reasons.append("shared_pmid_compatible_name")
        if not reasons:
            continue
        left_root = dsu.find(left)
        right_root = dsu.find(right)
        if left_root != right_root and (
            component_reviews[left_root] & component_reviews[right_root]
        ):
            skipped.append(
                {
                    **evidence,
                    "reason": "component_merge_would_join_same_review_entities",
                }
            )
            continue
        if left_root != right_root and not shared_trial_ids:
            incompatible_pairs = []
            for left_member in sorted(component_members[left_root]):
                for right_member in sorted(component_members[right_root]):
                    member_shared_pmids = (
                        study_pmids[left_member] & study_pmids[right_member]
                    )
                    member_overlap = jaccard(
                        study_pmids[left_member], study_pmids[right_member]
                    )
                    member_compatible = bool(member_shared_pmids) and (
                        member_overlap >= jaccard_threshold
                        or compatible_study_names(
                            study_names.get(left_member, set()),
                            study_names.get(right_member, set()),
                        )
                    )
                    if not member_compatible:
                        incompatible_pairs.append(
                            {
                                "left_study_entity_id": left_member,
                                "right_study_entity_id": right_member,
                            }
                        )
            if incompatible_pairs:
                blocked_transitive.append(
                    {
                        **evidence,
                        "reason": "component_merge_lacks_complete_pmid_evidence",
                        "incompatible_cross_component_pairs": incompatible_pairs,
                    }
                )
                continue
        dsu.union(left, right)
        merged_root = dsu.find(left)
        if left_root != right_root:
            merged_reviews = component_reviews.pop(left_root) | component_reviews.pop(
                right_root
            )
            merged_members = component_members.pop(left_root) | component_members.pop(
                right_root
            )
            component_reviews[merged_root] = merged_reviews
            component_members[merged_root] = merged_members
        reason = "+".join(reasons)
        reason_counts[reason] += 1
        accepted.append({**evidence, "reason": reason})

    members_by_root: dict[str, list[str]] = defaultdict(list)
    for study_id in sorted(study_pmids):
        members_by_root[dsu.find(study_id)].append(study_id)
    clusters: dict[str, list[str]] = {}
    entity_to_cluster: dict[str, str] = {}
    for members in members_by_root.values():
        cluster_id = stable_cluster_id(members)
        clusters[cluster_id] = sorted(members)
        for study_id in members:
            entity_to_cluster[study_id] = cluster_id

    size_distribution = Counter(len(members) for members in clusters.values())
    diagnostics = {
        "candidate_pair_count": len(candidate_pairs),
        "shared_pmid_candidate_pair_count": len(shared_pmid_candidate_pairs),
        "pmid_jaccard_below_threshold_pair_count": (
            pmid_jaccard_below_threshold
        ),
        "pmid_jaccard_at_threshold_pair_count": pmid_jaccard_at_threshold,
        "pmid_jaccard_above_threshold_pair_count": (
            pmid_jaccard_above_threshold
        ),
        "pmid_jaccard_at_or_above_threshold_pair_count": (
            pmid_jaccard_at_threshold + pmid_jaccard_above_threshold
        ),
        "pmid_jaccard_cumulative_threshold_counts": (
            pmid_jaccard_cumulative_threshold_counts
        ),
        "pmid_jaccard_interval_counts": pmid_jaccard_interval_counts,
        "accepted_edge_count": len(accepted),
        "accepted_edge_reasons": dict(sorted(reason_counts.items())),
        "skipped_same_review_pair_count": len(skipped),
        "blocked_transitive_component_merge_count": len(blocked_transitive),
        "study_entity_count": len(study_pmids),
        "study_cluster_count": len(clusters),
        "duplicate_study_entities_removed": len(study_pmids) - len(clusters),
        "multi_entity_cluster_count": sum(
            count for size, count in size_distribution.items() if size > 1
        ),
        "cluster_size_distribution": {
            str(size): count for size, count in sorted(size_distribution.items())
        },
    }
    return DedupResult(
        clusters=dict(sorted(clusters.items())),
        entity_to_cluster=entity_to_cluster,
        accepted_edges=accepted,
        skipped_same_review=skipped,
        blocked_transitive=blocked_transitive,
        diagnostics=diagnostics,
    )
