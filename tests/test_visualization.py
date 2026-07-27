from __future__ import annotations

from pathlib import Path

import pytest

from cochrane_pipeline.visualization import (
    render_final_dataset_comparison,
    render_selected_evaluation_comparison,
)


def _scope(
    studies: int,
    downloaded: int,
    api_only: int,
    who: int,
    publications: int,
    links: int,
    multiple: int,
) -> dict[str, object]:
    return {
        "study_count": studies,
        "downloaded_pdf_publication_count": downloaded,
        "additional_openalex_api_key_publication_count": api_only,
        "publication_type_counts": {
            "pubmed_article": publications - who,
            "who_trial_registration": who,
        },
        "unique_publication_count": publications,
        "study_publication_link_count": links,
        "publications_linked_to_multiple_studies": max(1, publications // 20),
        "studies_with_more_than_one_publication": multiple,
        "publication_year_distribution": {
            "1979": 10,
            "1985": 20,
            "1995": 30,
            "2005": 40,
            "2015": 50,
            "2025": 60,
            "2027": 7,
            "unknown": who,
        },
    }


def _category(
    category_id: str,
    name: str,
    studies: int,
    multiple: int,
    publications: int,
) -> dict[str, object]:
    return {
        "category_id": category_id,
        "category_name": name,
        "study_count": studies,
        "studies_with_more_than_one_publication": multiple,
        "unique_publication_count": publications,
        "downloaded_pdf_publication_count": publications // 2,
        "openalex_api_key_route_publication_count": publications // 3,
        "who_trialsearch_publication_count": publications // 4,
        "study_publication_link_count": publications + multiple,
        "publications_linked_to_multiple_studies": max(1, publications // 20),
    }


@pytest.fixture
def run_summary() -> dict[str, object]:
    categories = [
        _category("cancer", "Cancer / neoplasms", 892, 256, 1_196),
        _category("infections", "Infections", 1_292, 293, 1_605),
    ]
    return {
        "method": {"maximum_publication_year": 2026},
        "final": {
            "vector": _scope(18_381, 9_745, 11_687, 4_710, 26_142, 27_252, 5_429),
            "selected_evaluation": _scope(8_299, 3_978, 5_495, 2_195, 15_000, 16_000, 2_435),
            "category_statistics": categories,
        }
    }


def test_final_dataset_svg_is_deterministic(
    tmp_path: Path, run_summary: dict[str, object]
) -> None:
    first = tmp_path / "first.svg"
    second = tmp_path / "second.svg"

    render_final_dataset_comparison(run_summary, first)
    render_final_dataset_comparison(run_summary, second)

    assert first.read_bytes() == second.read_bytes()
    content = first.read_text(encoding="utf-8")
    assert content.startswith("<svg")
    assert "Final Publication Corpora" in content
    assert "27,252" in content
    assert "OpenAlex" not in content
    assert "API-only" not in content
    assert "footnote" not in content
    assert "Without OpenAlex" not in content


def test_final_dataset_svg_rejects_incomplete_summary(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="summary field"):
        render_final_dataset_comparison(
            {
                "final": {
                    "vector": {},
                    "selected_evaluation": {},
                }
            },
            tmp_path / "table.svg",
        )


def test_selected_evaluation_svg_contains_detailed_comparison(
    tmp_path: Path, run_summary: dict[str, object]
) -> None:
    first = tmp_path / "selected-first.svg"
    second = tmp_path / "selected-second.svg"

    render_selected_evaluation_comparison(run_summary, first)
    render_selected_evaluation_comparison(run_summary, second)

    assert first.read_bytes() == second.read_bytes()
    content = first.read_text(encoding="utf-8")
    assert "MeSH Evaluation Corpus" in content
    assert "Category Breakdown" in content
    assert "Cancer / neoplasms" in content
    assert "Publication Years" in content
    assert "1980-1989" in content
    assert "After 2026" in content
    assert "Publication Composition" in content
    assert "12,805 PubMed + 2,195 WHO = 15,000 publications" in content
    assert "3,978 PubMed publications have downloaded PDFs" in content
    assert "OpenAlex" not in content
    assert "API-only" not in content
    assert "Multi-publication" in content
    assert "Multi-study" not in content
