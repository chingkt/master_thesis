from __future__ import annotations

from cochrane_pipeline.io import normalize_pmid
from cochrane_pipeline.stages import (
    _publication_categories,
    _valid_pdf_mapping,
    _valid_no_key_pdf_mapping,
    compute_openalex_pdf_availability,
    embeddable_publication_ids,
    has_pdf_signature,
    is_confirmed_no_key_pdf_endpoint,
    is_confirmed_no_key_pdf_publication,
    is_high_confidence_pdf_candidate,
    is_locally_verified_pdf_publication,
    is_usable_evaluation_publication,
    is_usable_vector_publication,
    openalex_api_key_route_statistics,
    openalex_enabled_usable_publication_ids,
    pdf_backed_usable_publication_ids,
)


def test_pmid_normalization_is_strict_and_canonical() -> None:
    assert normalize_pmid(" 00123 ") == "123"
    assert normalize_pmid(123) == "123"
    assert normalize_pmid("0") is None
    assert normalize_pmid("PMID:123") is None
    assert normalize_pmid("12.3") is None


def test_pdf_signature_accepts_real_prefix_only() -> None:
    assert has_pdf_signature(b"%PDF-1.7\n")
    assert has_pdf_signature(b"\xef\xbb\xbf  \n%PDF-1.4")
    assert not has_pdf_signature(b"<html>%PDF-1.7</html>")


def test_openalex_pdf_availability_is_recomputed_from_components() -> None:
    availability = compute_openalex_pdf_availability(
        {
            "has_pdf_available": False,
            "has_any_pdf_url": True,
            "pdf_urls": ["https://example.org/paper.pdf"],
        }
    )
    assert availability["has_pdf_available"] is True
    assert availability["stored_has_pdf_available"] is False
    assert availability["stored_signal_matches_computed"] is False
    assert availability["evidence"] == ["openalex_has_any_pdf_url", "pdf_urls"]

    unavailable = compute_openalex_pdf_availability(
        {"has_pdf_available": True, "pdf_urls": []}
    )
    assert unavailable["has_pdf_available"] is False
    assert unavailable["stored_signal_matches_computed"] is False


def test_high_confidence_candidate_policy() -> None:
    citation = {
        "successful_confidence": "high",
        "successful_source": "meta.citation_pdf_url",
        "successful_url": "https://example.org/content/42",
    }
    explicit_pdf = {
        "successful_confidence": "high",
        "successful_source": "a.href",
        "successful_url": "https://example.org/paper.PDF?download=1",
    }
    medium_route = {
        "successful_confidence": "high",
        "successful_source": "a.href",
        "successful_url": "https://example.org/download?id=42",
    }
    assert is_high_confidence_pdf_candidate(citation)
    assert is_high_confidence_pdf_candidate(explicit_pdf)
    assert not is_high_confidence_pdf_candidate(medium_route)


def test_verified_mapping_requires_signature_evidence_and_high_route() -> None:
    row = {
        "verified_by": "pdf_signature",
        "successful_url": "https://example.org/paper.pdf",
        "successful_confidence": "high",
        "successful_source": "a.href",
        "probe_sha256": "a" * 64,
    }
    assert _valid_pdf_mapping(row)
    assert _valid_pdf_mapping(row, require_high=True)
    assert not _valid_pdf_mapping({**row, "probe_sha256": "bad"})
    assert not _valid_pdf_mapping(
        {**row, "successful_url": "https://example.org/download"}, require_high=True
    )
    assert _valid_no_key_pdf_mapping(row)
    assert not _valid_no_key_pdf_mapping(
        {
            **row,
            "successful_url": "https://content.openalex.org/works/W1.pdf",
        }
    )


def test_deliverable_pdf_and_evaluation_publication_policies() -> None:
    public_endpoint = {
        "publication_type": "pubmed_article",
        "title": "A title-only embeddable publication",
        "pdf": {
            "verified": True,
            "verified_by": "pdf_signature",
            "final_url": "https://publisher.example/paper.pdf",
        },
    }
    content_pdf = {
        **public_endpoint,
        "pdf": {
            **public_endpoint["pdf"],
            "final_url": "https://content.openalex.org/works/W1.pdf",
        },
    }
    local_pdf = {
        **public_endpoint,
        "pdf": {
            **public_endpoint["pdf"],
            "local_file": {
                "store_id": "test",
                "relative_path": "pdfs/01/1.pdf",
                "sha256": "a" * 64,
                "size_bytes": 1000,
                "page_count": 1,
                "verification_status": "verified",
            },
        },
    }
    who_publication = {
        "publication_type": "who_trial_registration",
        "title": "WHO TrialSearch registration NCT00000001",
    }
    textless_publication = {"publication_type": "pubmed_article"}

    assert is_confirmed_no_key_pdf_endpoint(public_endpoint)
    assert not is_confirmed_no_key_pdf_endpoint(content_pdf)
    assert not is_confirmed_no_key_pdf_publication(public_endpoint)
    assert is_usable_evaluation_publication(public_endpoint)
    assert is_usable_vector_publication(public_endpoint)
    assert is_locally_verified_pdf_publication(local_pdf)
    assert is_confirmed_no_key_pdf_publication(local_pdf)
    assert is_usable_evaluation_publication(local_pdf)
    assert is_usable_vector_publication(local_pdf)
    assert not is_confirmed_no_key_pdf_publication(content_pdf)
    assert is_usable_evaluation_publication(content_pdf)
    assert not is_confirmed_no_key_pdf_publication(who_publication)
    assert is_usable_evaluation_publication(who_publication)
    assert is_usable_vector_publication(who_publication)
    assert not is_usable_vector_publication(textless_publication)
    publications = {"pdf": local_pdf, "who": who_publication}
    assert embeddable_publication_ids(["who", "pdf"], publications) == [
        "pdf",
        "who",
    ]
    assert pdf_backed_usable_publication_ids(["who"], publications) == []
    assert pdf_backed_usable_publication_ids(
        ["who", "pdf"], publications
    ) == ["pdf", "who"]


def test_openalex_api_key_routes_report_overlap_and_additional_publications() -> None:
    publications = {
        "downloaded": {
            "publication_type": "pubmed_article",
            "openalex": {"has_openalex_content_pdf": True},
        },
        "additional": {
            "publication_type": "pubmed_article",
            "openalex": {"matches_oa_content_pdf_filter": True},
        },
        "public_only": {
            "publication_type": "pubmed_article",
            "openalex": {"has_openalex_content_pdf": False},
        },
        "who": {"publication_type": "who_trial_registration"},
    }
    links = [
        {"study_id": "study:1", "publication_id": publication_id}
        for publication_id in publications
    ]

    assert openalex_api_key_route_statistics(
        study_ids=["study:1"],
        candidate_links=links,
        downloaded_publication_ids=["downloaded", "public_only"],
        publication_by_id=publications,
    ) == {
        "openalex_api_key_route_publication_count": 2,
        "openalex_api_key_route_already_downloaded_count": 1,
        "additional_openalex_api_key_publication_count": 1,
    }


def test_openalex_enabled_scope_can_admit_route_only_study_and_attach_who() -> None:
    publications = {
        "api": {
            "publication_type": "pubmed_article",
            "openalex": {"has_openalex_content_pdf": True},
        },
        "who": {"publication_type": "who_trial_registration"},
    }

    assert pdf_backed_usable_publication_ids(publications, publications) == []
    assert openalex_enabled_usable_publication_ids(
        publications, publications
    ) == ["api", "who"]


def test_mesh_categories_use_exact_or_descendant_tree_prefixes(snapshot_config) -> None:
    categories = _publication_categories(
        [
            {"descriptor_ui": "D-MENTAL"},
            {"descriptor_ui": "D-CANCER"},
            {"descriptor_ui": "D-NEAR-MISS"},
        ],
        {
            "D-MENTAL": ("F03.700.750",),
            "D-CANCER": ("C04",),
            "D-NEAR-MISS": ("F030.1",),
        },
        snapshot_config,
    )

    assert categories == ["cancer", "mental_disorders_f03"]
