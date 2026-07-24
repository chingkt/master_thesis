from __future__ import annotations

from pathlib import Path

from cochrane_pipeline.cochrane_parser import parse_cochrane_html_file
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
