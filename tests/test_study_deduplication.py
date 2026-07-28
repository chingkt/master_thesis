from __future__ import annotations

from cochrane_pipeline.dedup import (
    compatible_study_names,
    conservative_clusters,
    jaccard,
)


def test_jaccard_and_name_compatibility() -> None:
    assert jaccard({"1", "2"}, {"2", "3"}) == 1 / 3
    assert compatible_study_names({"Smith trial 2010"}, {"Smith 2010"})
    assert not compatible_study_names({"Smith 2010"}, {"Jones 2010"})


def test_high_overlap_merges_cross_review_entities() -> None:
    result = conservative_clusters(
        {"a": {"1", "2"}, "b": {"1", "2"}},
        {"a": {"Alpha"}, "b": {"Different"}},
        {"a": "review-a", "b": "review-b"},
    )
    assert result.diagnostics["study_cluster_count"] == 1
    assert result.accepted_edges[0]["reason"] == "shared_pmid_high_overlap"


def test_jaccard_threshold_diagnostics_partition_shared_pmid_pairs() -> None:
    result = conservative_clusters(
        {
            "below-a": {"1", "2"},
            "below-b": {"1", "3"},
            "equal-a": {"4"},
            "equal-b": {"4", "5"},
            "above-a": {"6"},
            "above-b": {"6"},
        },
        {
            "below-a": {"Alpha"},
            "below-b": {"Beta"},
            "equal-a": {"Gamma"},
            "equal-b": {"Delta"},
            "above-a": {"Epsilon"},
            "above-b": {"Zeta"},
        },
        {
            "below-a": "review-a",
            "below-b": "review-b",
            "equal-a": "review-c",
            "equal-b": "review-d",
            "above-a": "review-e",
            "above-b": "review-f",
        },
    )

    assert result.diagnostics["shared_pmid_candidate_pair_count"] == 3
    assert result.diagnostics["pmid_jaccard_below_threshold_pair_count"] == 1
    assert result.diagnostics["pmid_jaccard_at_threshold_pair_count"] == 1
    assert result.diagnostics["pmid_jaccard_above_threshold_pair_count"] == 1
    assert (
        result.diagnostics["pmid_jaccard_at_or_above_threshold_pair_count"]
        == 2
    )
    assert result.diagnostics["pmid_jaccard_cumulative_threshold_counts"] == {
        "0.5": 2,
        "0.6": 1,
        "0.7": 1,
        "0.8": 1,
        "0.9": 1,
        "1.0": 1,
    }
    interval_counts = result.diagnostics["pmid_jaccard_interval_counts"]
    assert interval_counts["0.3_to_below_0.4"] == 1
    assert interval_counts["0.5_to_below_0.6"] == 1
    assert interval_counts["1.0"] == 1
    assert sum(interval_counts.values()) == 3


def test_low_overlap_aggregate_row_does_not_overmerge() -> None:
    result = conservative_clusters(
        {"aggregate": {str(value) for value in range(1, 21)}, "single": {"1"}},
        {"aggregate": {"All included reports"}, "single": {"Specific trial"}},
        {"aggregate": "review-a", "single": "review-b"},
    )
    assert result.diagnostics["study_cluster_count"] == 2


def test_aggregate_row_cannot_bridge_unrelated_studies_transitively() -> None:
    result = conservative_clusters(
        {"a": {"1"}, "bridge": {"1", "2"}, "c": {"2"}},
        {"a": {"Alpha"}, "bridge": {"Combined"}, "c": {"Gamma"}},
        {"a": "review-a", "bridge": "review-b", "c": "review-c"},
    )
    assert result.diagnostics["study_cluster_count"] == 2
    assert result.diagnostics["blocked_transitive_component_merge_count"] == 1
    assert result.blocked_transitive[0]["reason"] == (
        "component_merge_lacks_complete_pmid_evidence"
    )


def test_shared_pmid_and_compatible_name_can_merge_low_overlap() -> None:
    result = conservative_clusters(
        {"a": {"1", "2", "3"}, "b": {"1"}},
        {"a": {"Smith 2010"}, "b": {"Smith trial 2010"}},
        {"a": "review-a", "b": "review-b"},
    )
    assert result.diagnostics["study_cluster_count"] == 1
    assert result.accepted_edges[0]["reason"] == "shared_pmid_compatible_name"


def test_same_review_guard_applies_to_transitive_component_merges() -> None:
    result = conservative_clusters(
        {"a": {"1"}, "b": {"1"}, "c": {"1"}},
        {"a": {"Alpha"}, "b": {"Alpha"}, "c": {"Alpha"}},
        {"a": "review-a", "b": "review-b", "c": "review-a"},
    )
    assert result.diagnostics["study_cluster_count"] == 2
    assert {row["reason"] for row in result.skipped_same_review} == {
        "same_review_requires_audit",
        "component_merge_would_join_same_review_entities",
    }


def test_initial_clusters_remain_intact_when_trial_evidence_is_added() -> None:
    result = conservative_clusters(
        {"a": {"1", "2"}, "b": {"1", "2"}, "c": {"3"}},
        {"a": {"Alpha"}, "b": {"Alpha"}, "c": {"Gamma"}},
        {"a": "review-a", "b": "review-b", "c": "review-c"},
        verified_trial_ids={"a": {"NCT1"}, "b": {"NCT1"}, "c": {"NCT1"}},
        initial_clusters=[["a", "b"], ["c"]],
    )
    assert result.diagnostics["study_cluster_count"] == 1
    assert result.entity_to_cluster["a"] == result.entity_to_cluster["b"]
