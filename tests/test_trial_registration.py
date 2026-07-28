from __future__ import annotations

from cochrane_pipeline.stages import (
    normalized_registration_id_occurs,
    select_unique_trial_registration_candidates,
    trialsearch_page_diagnostics,
)
from cochrane_pipeline.trial_registration import extract_trial_ids, scan_study


def test_registry_ids_are_normalized_across_nested_fields() -> None:
    accepted, hints = scan_study(
        {
            "trial_registration_id": "NCT 01234567",
            "characteristics": {
                "notes_raw": "Registered as ISRCTN: 12345678 and ChiCTR.TRC.12345678"
            },
        }
    )
    assert [row["trial_registration_id"] for row in accepted] == [
        "CHICTR-TRC-12345678",
        "ISRCTN12345678",
        "NCT01234567",
    ]
    assert hints == []


def test_contextual_ids_require_registry_context() -> None:
    assert extract_trial_ids("The value was 2005-002759-42.", "notes") == []
    assert extract_trial_ids(
        "The EudraCT trial registration was 2005-002759-42.", "notes"
    )[0]["trial_registration_id"] == "2005-002759-42"


def test_unmatched_registration_trace_is_retained() -> None:
    accepted, hints = scan_study(
        {"characteristics": {"notes_raw": "Trial registration number was illegible"}}
    )
    assert accepted == []
    assert len(hints) == 1
    assert "registration" in hints[0]["context"].casefold()


def test_who_candidates_require_a_unique_study_registration_pair() -> None:
    studies = [
        {"study_id": "study-a", "study_entity_ids": ["entity-a"]},
        {"study_id": "study-b", "study_entity_ids": ["entity-b"]},
        {"study_id": "study-c", "study_entity_ids": ["entity-c"]},
        {"study_id": "study-d", "study_entity_ids": ["entity-d"]},
        {
            "study_id": "study-e",
            "study_entity_ids": ["entity-e1", "entity-e2"],
        },
    ]
    evidence = [
        {
            "study_entity_id": "entity-a",
            "trial_registration_id": "NCT00000001",
            "registry": "ClinicalTrials.gov",
        },
        {
            "study_entity_id": "entity-a",
            "trial_registration_id": "NCT00000002",
            "registry": "ClinicalTrials.gov",
        },
        {
            "study_entity_id": "entity-b",
            "trial_registration_id": "NCT00000003",
            "registry": "ClinicalTrials.gov",
        },
        {
            "study_entity_id": "entity-c",
            "trial_registration_id": "NCT00000003",
            "registry": "ClinicalTrials.gov",
        },
        {
            "study_entity_id": "entity-d",
            "trial_registration_id": "NCT00000004",
            "registry": "ClinicalTrials.gov",
        },
        {
            "study_entity_id": "entity-e1",
            "trial_registration_id": "NCT00000005",
            "registry": "ClinicalTrials.gov",
        },
        {
            "study_entity_id": "entity-e2",
            "trial_registration_id": "NCT00000005",
            "registry": "ClinicalTrials.gov",
        },
    ]

    candidates, excluded, statistics = (
        select_unique_trial_registration_candidates(studies, evidence)
    )

    assert list(candidates) == ["NCT00000004", "NCT00000005"]
    assert candidates["NCT00000005"]["study_ids"] == ["study-e"]
    assert candidates["NCT00000005"]["study_entity_ids"] == [
        "entity-e1",
        "entity-e2",
    ]
    assert len(excluded) == 4
    assert statistics == {
        "policy": {
            "requires_exactly_one_registration_id_per_study": True,
            "requires_exactly_one_study_per_registration_id": True,
            "evaluated_before_trialsearch_lookup": True,
            "excluded_studies_remain_in_pubmed_corpus": True,
        },
        "pre_filter_candidate_study_count": 5,
        "pre_filter_candidate_trial_registration_id_count": 5,
        "pre_filter_study_registration_association_count": 6,
        "eligible_candidate_study_count": 2,
        "eligible_candidate_trial_registration_id_count": 2,
        "eligible_study_registration_association_count": 2,
        "excluded_candidate_study_count": 3,
        "excluded_candidate_trial_registration_id_count": 3,
        "excluded_study_registration_association_count": 4,
        "exclusion_reason_counts": {
            "registration_id_links_multiple_studies": 2,
            "study_has_multiple_registration_ids": 2,
        },
    }


def test_who_html_id_matching_ignores_formatting() -> None:
    assert normalized_registration_id_occurs(
        "ISRCTN12345678", "<div>Main ID: ISRCTN 12345678</div>"
    )
    assert not normalized_registration_id_occurs(
        "ISRCTN12345678", "<div>Main ID: ISRCTN87654321</div>"
    )


def test_trialsearch_empty_shell_is_not_a_useful_publication() -> None:
    diagnostics = trialsearch_page_diagnostics(
        "NCT01234567",
        """
        <html><body>
          <form action="./Trial2.aspx?TrialID=NCT01234567"></form>
        </body></html>
        """,
    )

    assert diagnostics["contains_original_id"] is True
    assert diagnostics["useful_trial_page"] is False
    assert diagnostics["rejection_reason"] == "missing_trial_record"


def test_trialsearch_record_requires_matching_id_and_content() -> None:
    diagnostics = trialsearch_page_diagnostics(
        "NCT01234567",
        """
        <html><body>
          <div>Main ID:</div>
          <span id="DataList3_ctl01_TrialIDLabel">NCT 01234567</span>
          <span id="DataList3_ctl01_DescriptionLabel">ClinicalTrials.gov</span>
          <div>Public title:</div>
          <span id="DataList3_ctl01_Public_titleLabel">
            A useful trial record
          </span>
          <span id="DataList3_ctl01_Scientific_titleLabel">
            A useful randomized trial record
          </span>
          <div>Recruitment status:</div>
          <span id="DataList3_ctl01_Recruitment_statusLabel">Complete</span>
        </body></html>
        """,
    )

    assert diagnostics["record_id_matches"] is True
    assert diagnostics["has_trial_title"] is True
    assert diagnostics["populated_record_field_count"] >= 4
    assert diagnostics["useful_trial_page"] is True
    assert diagnostics["rejection_reason"] is None


def test_trialsearch_record_rejects_mismatched_dedicated_id() -> None:
    diagnostics = trialsearch_page_diagnostics(
        "NCT01234567",
        """
        <table>
          <span id="DataList3_ctl01_TrialIDLabel">NCT07654321</span>
          <span id="DataList3_ctl01_DescriptionLabel">ClinicalTrials.gov</span>
          <span id="DataList3_ctl01_Public_titleLabel">A trial title</span>
          <span id="DataList3_ctl01_Recruitment_statusLabel">Complete</span>
        </table>
        """,
    )

    assert diagnostics["useful_trial_page"] is False
    assert diagnostics["rejection_reason"] == "record_id_mismatch"


def test_trialsearch_record_rejects_missing_title() -> None:
    diagnostics = trialsearch_page_diagnostics(
        "NCT01234567",
        """
        <table>
          <span id="DataList3_ctl01_TrialIDLabel">NCT01234567</span>
          <span id="DataList3_ctl01_DescriptionLabel">ClinicalTrials.gov</span>
          <span id="DataList3_ctl01_Recruitment_statusLabel">Complete</span>
          <span id="DataList3_ctl01_Study_typeLabel">Interventional</span>
        </table>
        """,
    )

    assert diagnostics["useful_trial_page"] is False
    assert diagnostics["rejection_reason"] == "missing_trial_title"


def test_trialsearch_record_rejects_too_few_populated_fields() -> None:
    diagnostics = trialsearch_page_diagnostics(
        "NCT01234567",
        """
        <table>
          <span id="DataList3_ctl01_TrialIDLabel">NCT01234567</span>
          <span id="DataList3_ctl01_Public_titleLabel">A trial title</span>
          <span id="DataList3_ctl01_Recruitment_statusLabel">Complete</span>
        </table>
        """,
    )

    assert diagnostics["useful_trial_page"] is False
    assert diagnostics["rejection_reason"] == "insufficient_trial_record_fields"
