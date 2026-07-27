from __future__ import annotations

from cochrane_pipeline.statistics import (
    category_overlap_statistics,
    category_statistics,
    publication_year_statistics,
    summarize_study_publications,
)
from cochrane_pipeline.stages import _one_to_one_publication_links, _scope_rows


def test_study_publication_summary_deduplicates_links() -> None:
    summary = summarize_study_publications(
        [("s1", "p1"), ("s1", "p1"), ("s1", "p2"), ("s2", "p2")],
        study_ids=["s1", "s2", "s3"],
    )
    assert summary["study_count"] == 3
    assert summary["unique_publication_count"] == 2
    assert summary["study_publication_link_count"] == 3
    assert summary["studies_with_more_than_one_publication"] == 1
    assert summary["studies_with_zero_publications"] == 1
    assert summary["publications_linked_to_one_study"] == 1
    assert summary["publications_linked_to_multiple_studies"] == 1
    assert summary["study_publication_links_involving_multi_study_publications"] == 2
    assert summary["studies_linked_to_multi_study_publications"] == 2
    assert summary["maximum_studies_per_publication"] == 2
    assert summary["study_count_per_publication_distribution"] == {"1": 1, "2": 1}


def test_one_to_one_filter_removes_every_link_for_shared_publications() -> None:
    links, ambiguous = _one_to_one_publication_links(
        [("s1", "p1"), ("s1", "p2"), ("s2", "p2"), ("s2", "p3")]
    )
    assert ambiguous == {"p2"}
    assert links == {("s1", "p1"), ("s2", "p3")}


def test_category_statistics_are_multilabel_and_count_entities() -> None:
    clusters = [
        {"study_id": "s1", "study_entity_ids": ["e1", "e2"], "category_ids": ["a", "b"]},
        {"study_id": "s2", "study_entity_ids": ["e3"], "category_ids": ["b"]},
    ]
    links = [
        {"study_id": "s1", "publication_id": "p1"},
        {"study_id": "s1", "publication_id": "p2"},
        {"study_id": "s2", "publication_id": "p3"},
    ]
    rows = category_statistics(
        clusters,
        links,
        {"a": "A", "b": "B"},
        {"p1": "pubmed_article", "p2": "who_trial_registration", "p3": "pubmed_article"},
    )
    by_id = {row["category_id"]: row for row in rows}
    assert by_id["a"]["study_entity_count"] == 2
    assert by_id["a"]["unique_publication_count"] == 2
    assert by_id["b"]["study_count"] == 2
    assert by_id["b"]["publication_type_counts"]["who_trial_registration"] == 1


def test_year_and_category_overlap_strata() -> None:
    years = publication_year_statistics(
        [{"year": 1999}, {"year": 2005}, {"year": 2015}, {"year": 2026}, {"year": 2027}, {}],
        2026,
    )
    assert years["publication_year_strata"] == {
        "2000_2009": 1,
        "2010_2019": 1,
        "2020_2026": 1,
        "after_2026": 1,
        "before_2000": 1,
        "unknown": 1,
    }
    assert years["publication_year_six_ranges"] == {
        "before_1980": 0,
        "1980_1989": 0,
        "1990_1999": 1,
        "2000_2009": 1,
        "2010_2019": 1,
        "2020_2026": 1,
    }
    assert years["publication_year_unknown_count"] == 1
    assert years["publication_year_after_maximum_count"] == 1
    overlap = category_overlap_statistics(
        [{"category_ids": ["a", "b"]}, {"category_ids": ["b"]}, {"category_ids": []}]
    )
    assert overlap["category_combination_counts"] == {"a|b": 1, "b": 1, "none": 1}


def test_selected_scope_does_not_expand_through_shared_nontrigger_publication() -> None:
    publications = [
        {"publication_id": "pmid:trigger", "category_ids": ["infections"]},
        {"publication_id": "pmid:shared", "category_ids": []},
    ]
    clusters = [
        {"study_id": "study:selected", "study_entity_ids": ["entity:1"]},
        {"study_id": "study:other", "study_entity_ids": ["entity:2"]},
    ]
    links = [
        {"study_id": "study:selected", "publication_id": "pmid:trigger"},
        {"study_id": "study:selected", "publication_id": "pmid:shared"},
        {"study_id": "study:other", "publication_id": "pmid:shared"},
    ]

    _, selected_studies, selected_links = _scope_rows(
        publications,
        clusters,
        links,
        {"pmid:trigger", "pmid:shared"},
        study_ids={"study:selected"},
    )

    assert [row["study_id"] for row in selected_studies] == ["study:selected"]
    assert {
        (row["study_id"], row["publication_id"]) for row in selected_links
    } == {
        ("study:selected", "pmid:trigger"),
        ("study:selected", "pmid:shared"),
    }
