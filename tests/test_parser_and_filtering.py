from __future__ import annotations

from pathlib import Path

from cochrane_pipeline.cochrane_parser import (
    parse_cochrane_html,
    parse_cochrane_html_file,
    split_study_title_and_relationship,
)
from cochrane_pipeline.io import read_json
from cochrane_pipeline.models import StageContext
from cochrane_pipeline.stages import included_stage, parse_stage, stage_dir

from conftest import FIXTURES, PROJECT_ROOT


def _context(config):
    return StageContext(config, "snapshot", False, True, PROJECT_ROOT)


def test_cochrane_html_parser_extracts_included_and_excluded_publications() -> None:
    parsed = parse_cochrane_html_file(FIXTURES / "html" / "minimal_review.html")

    assert parsed.review.doi == "10.1002/parser-fixture"
    assert parsed.review.title == "Parser fixture review"
    assert [(row.short_name, row.included_in_review) for row in parsed.studies] == [
        ("Parser 2020", True),
        ("Excluded 2019", False),
    ]
    assert parsed.studies[0].publications[0].pmid == "12345678"


def test_characteristics_tables_preserve_cochrane_section_status() -> None:
    def section(section_class: str, study_name: str) -> str:
        return f"""
        <section class="{section_class}">
          <div class="table" id="{study_name}">
            <table>
              <div class="table-heading"><span class="table-label"></span>
              <span class="table-title">{study_name}</span></div>
              <tbody><tr><td>Methods</td><td>Randomized trial</td></tr></tbody>
            </table>
          </div>
        </section>
        """

    parsed = parse_cochrane_html(
        """
        <html><head><title>Section fixture</title></head><body>
        """
        + section("characteristicIncludedStudiesContent", "Included 2020")
        + section("characteristicsOfExcludedStudies", "Excluded 2020")
        + section("characteristicsOfAwaitingStudies", "Awaiting 2020")
        + section("characteristicsOfOngoingStudies", "Ongoing 2020")
        + "</body></html>"
    )

    assert [
        (row.short_name, row.included_in_review, row.source_section)
        for row in parsed.studies
    ] == [
        ("Included 2020", True, "included_studies"),
        ("Excluded 2020", False, "excluded_studies"),
    ]


def test_relationship_suffix_does_not_split_a_study_from_its_characteristics() -> None:
    assert split_study_title_and_relationship(
        "Callaway 2019 {published data only}ACTRN12611001208998"
    ) == (
        "Callaway 2019",
        "published data only",
        "ACTRN12611001208998",
    )


def test_exclusion_stage_removes_studies_and_preserves_source_index(snapshot_config) -> None:
    context = _context(snapshot_config)
    parse_stage(context)
    result = included_stage(context)

    assert result.statistics["study_entity_count"] == 8
    assert result.statistics["excluded_study_entity_count"] == 1
    review_a = read_json(stage_dir(snapshot_config, "02-included") / "reviews" / "review_a.json")
    assert all(row["included_in_review"] is True for row in review_a["studies"])
    assert [row["source_study_index"] for row in review_a["studies"]] == [0, 1, 3]
    assert "excluded example" not in {row["canonical_key"] for row in review_a["studies"]}
