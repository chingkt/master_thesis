from __future__ import annotations

import json
from pathlib import Path

import pytest

from cochrane_pipeline.cli import STAGES
from cochrane_pipeline.io import read_json, read_jsonl, sha256_file
from cochrane_pipeline.models import StageContext, StageResult
from cochrane_pipeline.runner import (
    Stage,
    _code_fingerprints,
    execute_stage,
    manifest_path,
    valid_manifest,
)
from cochrane_pipeline.snapshot import create_snapshot_manifest
from cochrane_pipeline.stages import stage_dir
from cochrane_pipeline.validation import validate_final_outputs

from conftest import PROJECT_ROOT, SNAPSHOT


def _run_all(config, *, resume: bool = True) -> None:
    for stage in STAGES:
        execute_stage(
            stage,
            StageContext(config, "snapshot", resume, False, PROJECT_ROOT),
        )


def test_complete_snapshot_run_is_deterministic_and_referentially_valid(snapshot_config) -> None:
    _run_all(snapshot_config)
    final_dir = stage_dir(snapshot_config, "07-export")
    summary = read_json(final_dir / "run_summary.json")

    assert summary["final"]["vector"]["study_count"] == 5
    assert summary["final"]["vector"]["unique_publication_count"] == 7
    assert summary["final"]["vector"]["study_publication_link_count"] == 7
    assert summary["final"]["vector"]["studies_with_more_than_one_publication"] == 2
    assert summary["final"]["vector"]["publications_linked_to_multiple_studies"] == 0
    assert summary["final"]["vector"]["publication_type_counts"] == {
        "pubmed_article": 5,
        "who_trial_registration": 2,
    }
    assert summary["final"]["selected_evaluation"]["study_count"] == 4
    assert summary["final"]["selected_evaluation"]["unique_publication_count"] == 6
    assert summary["final"]["selected_evaluation"]["study_publication_link_count"] == 6
    assert summary["final"]["selected_evaluation"]["studies_with_more_than_one_publication"] == 2
    assert summary["final"]["selected_evaluation"]["studies_with_one_publication"] == 2
    assert (
        summary["final"]["selected_evaluation"][
            "publications_linked_to_multiple_studies"
        ]
        == 0
    )
    assert summary["final"]["vector_without_openalex"] == summary["final"]["vector"]
    assert summary["final"]["selected_evaluation_without_openalex"] == summary["final"]["selected_evaluation"]
    assert summary["final"]["vector_with_openalex"] == summary["final"]["vector"]
    assert (
        summary["final"]["selected_evaluation_with_openalex"]
        == summary["final"]["selected_evaluation"]
    )
    assert summary["final"]["canonical_audit_publication_type_counts"] == {
        "pubmed_article": 5,
        "who_trial_registration": 2,
    }
    assert summary["final"]["candidate_pools"][
        "openalex_pdf_available_vector_after_who"
    ]["unique_publication_count"] == 7
    registration_multiplicity = summary["stages"]["normalized"][
        "trial_registration_evidence_multiplicity"
    ]
    all_entries = registration_multiplicity["all_included_study_entries"]
    assert sum(
        all_entries["registration_ids_per_study_entry_distribution"].values()
    ) == all_entries["study_entry_count"]
    assert sum(
        int(size) * count
        for size, count in all_entries[
            "registration_ids_per_study_entry_distribution"
        ].items()
    ) == all_entries["association_count"]
    retained_studies = registration_multiplicity["retained_pmid_studies"]
    assert sum(
        retained_studies["studies_per_registration_id_distribution"].values()
    ) == retained_studies["registration_id_count"]
    assert sum(
        int(size) * count
        for size, count in retained_studies[
            "studies_per_registration_id_distribution"
        ].items()
    ) == retained_studies["association_count"]
    selection_method = summary["stages"]["selected"]["selection_method"]
    assert selection_method["major_topic_required"] is False
    assert selection_method["require_one_to_one_publication_links"] is True
    assert selection_method["publications_excluded_for_multiple_study_links"] == 0
    assert {
        prefix
        for category in selection_method["categories"]
        for prefix in category["tree_prefixes"]
    } == {"F03", "C04", "C14", "C01"}
    pdf_summary = summary["stages"]["pdf_available"]
    assert pdf_summary["computed_openalex_pdf_available_publication_count"] == 5
    assert pdf_summary["stored_openalex_pdf_available_publication_count"] == 4
    assert pdf_summary["stored_signal_mismatch_count"] == 1
    assert pdf_summary["signature_verified_publication_count"] == 4
    assert pdf_summary["embeddable_publication_count"] == 5
    assert pdf_summary["textless_publication_count"] == 0
    assert pdf_summary["candidate_pool"]["unique_publication_count"] == 5
    assert pdf_summary["confirmed_no_key_pdf_subset"][
        "unique_publication_count"
    ] == 4
    assert "content.openalex.org excluded" in pdf_summary[
        "confirmed_no_key_pdf_policy"
    ]
    download_summary = summary["stages"]["pdf_downloaded"]
    assert download_summary["endpoint_verified_target_publication_count"] == 4
    assert download_summary["downloaded_verified_publication_count"] == 4
    assert download_summary["unavailable_publication_count"] == 0
    assert download_summary["pending_publication_count"] == 0
    who_summary = summary["stages"]["who"]
    assert who_summary["locally_available_html_count"] == 2
    assert who_summary["useful_trial_page_count"] == 2
    assert who_summary["rejected_html_page_count"] == 0
    assert who_summary["empty_shell_page_count"] == 0
    association_filter = who_summary["trial_registration_association_filter"]
    assert association_filter["policy"] == {
        "requires_exactly_one_registration_id_per_study": True,
        "requires_exactly_one_study_per_registration_id": True,
        "evaluated_before_trialsearch_lookup": True,
        "excluded_studies_remain_in_pubmed_corpus": True,
    }
    assert association_filter["eligible_candidate_study_count"] == 2
    assert association_filter["eligible_candidate_trial_registration_id_count"] == 2
    assert association_filter["excluded_study_registration_association_count"] == 0
    assert validate_final_outputs(snapshot_config) == []

    snapshot_manifest = create_snapshot_manifest(snapshot_config)
    assert snapshot_manifest["sources"]["managed_who_html"]["file_count"] == 2
    assert snapshot_manifest["schemas"]["managed_who_manifest"]["row_count"] == 2

    selected = list(read_jsonl(final_dir / "selected_evaluation_dataset.jsonl"))
    assert all(row["evaluation_eligible"] for row in selected)
    assert any(row["publication_count"] == 1 for row in selected)
    assert any(not row["has_multiple_publications"] for row in selected)
    assert all(
        row["has_multiple_publications"] == (row["publication_count"] > 1)
        for row in selected
    )
    assert any(row["study_entity_count"] == 2 for row in selected)
    assert all(row.get("category_ids") for row in selected)
    assert all("arti" + "fact" not in json.dumps(row).casefold() for row in selected)
    vector = list(read_jsonl(final_dir / "vector_dataset.jsonl"))
    assert all(row["scope"] == "vector_store" for row in vector)
    assert sum(row["who_trialsearch_publication_count"] for row in vector) == 2
    assert all(row["who_trialsearch_publication_count"] <= 1 for row in vector)
    assert len({value for row in vector for value in row["publication_ids"]}) == 7
    vector_with_openalex = list(
        read_jsonl(final_dir / "vector_dataset_with_openalex.jsonl")
    )
    assert len(vector_with_openalex) == 5
    assert any(
        row["publication_ids"] == ["pmid:105"]
        for row in vector_with_openalex
    )
    stage_visualization_paths = [
        final_dir / "visualizations" / filename
        for filename in (
            "01_parse.svg",
            "02_included_only.svg",
            "03_normalize_deduplicate.svg",
            "04_pdf_acquisition.svg",
            "05_who_augmentation.svg",
            "06_mesh_selection.svg",
            "07_final_datasets.svg",
            "pipeline_overview.svg",
            "data_model.svg",
            "03_study_deduplication_logic.svg",
            "06_mesh_selection_logic.svg",
        )
    ]
    for stage_index, path in enumerate(stage_visualization_paths[:7], start=1):
        content = path.read_text(encoding="utf-8")
        assert f"Stage {stage_index:02d}" in content
        assert "footnote" not in content
    parse_visualization = stage_visualization_paths[0].read_text(encoding="utf-8")
    assert "Input mode" not in parse_visualization
    assert "Parser Boundary" in parse_visualization
    assert "Raw Study Multiplicity" not in parse_visualization
    assert "Publications per study entry" not in parse_visualization
    included_visualization = stage_visualization_paths[1].read_text(
        encoding="utf-8"
    )
    assert "Study retention" not in included_visualization
    assert "Publication retention" not in included_visualization
    assert "Included Versus Excluded" in included_visualization
    normalize_visualization = stage_visualization_paths[2].read_text(
        encoding="utf-8"
    )
    assert "Valid PMID occurrences" in normalize_visualization
    assert "Unique PMID publications" in normalize_visualization
    assert "Publications after" in normalize_visualization
    assert "Study entries with PMID links" in normalize_visualization
    assert "Deduplicated studies" in normalize_visualization
    assert "study entities" not in normalize_visualization.casefold()
    assert "Cross-Review Study Deduplication" in normalize_visualization
    assert "PMID ambiguity filter" in normalize_visualization
    assert "linked to more than one deduplicated study" in normalize_visualization
    assert "Study-publication links" not in normalize_visualization
    assert "Trial Registration Extraction" not in normalize_visualization
    pdf_visualization = stage_visualization_paths[3].read_text(encoding="utf-8")
    assert "PDF Qualification and Download Funnel" in pdf_visualization
    assert "public URL + PDF signature" in pdf_visualization
    assert "Metadata enriched" in pdf_visualization
    assert "OpenAlex availability signal" in pdf_visualization
    assert "No-API-key URL" in pdf_visualization
    assert "Successful Retrieval Routes" not in pdf_visualization
    assert "Optional PDF Coverage Branch" not in pdf_visualization
    assert "Pipeline Overview" in stage_visualization_paths[7].read_text(
        encoding="utf-8"
    )
    who_visualization = stage_visualization_paths[4].read_text(encoding="utf-8")
    assert "Accepted WHO Registry Records by Source" in who_visualization
    assert "Candidate study-ID" in who_visualization
    assert "Eligible one-to-one" in who_visualization
    assert "ambiguous excluded" in who_visualization
    assert "pages rejected" in who_visualization
    assert "Ambiguous association" in who_visualization
    assert "one study has multiple candidate IDs" in who_visualization
    assert "Rejected page" in who_visualization
    assert "fewer than four populated registry fields" in who_visualization
    assert "ClinicalTrials.gov" in who_visualization
    assert "Replay Status" not in who_visualization
    assert "Strict page-marker" not in who_visualization
    mesh_visualization = stage_visualization_paths[5].read_text(encoding="utf-8")
    assert "Full-corpus studies" in mesh_visualization
    assert "pre-WHO" not in mesh_visualization
    assert "Vector candidate studies" not in mesh_visualization
    assert "Selection Rules" not in mesh_visualization
    assert "Evaluation Studies by Category" in mesh_visualization
    assert "Evaluation PubMed Publication Years" in mesh_visualization
    assert "Evaluation study retention" not in mesh_visualization
    overview_visualization = stage_visualization_paths[7].read_text(
        encoding="utf-8"
    )
    assert "04 Enrich" in overview_visualization
    assert "Optional downloaded PDFs" in overview_visualization
    assert "MeSH evaluation studies" in overview_visualization
    assert "Full retrieval corpus" in overview_visualization
    assert "verified WHO publications" in overview_visualization
    assert "WHO Augmentation" not in overview_visualization
    final_visualization = stage_visualization_paths[6].read_text(encoding="utf-8")
    assert "OpenAlex" not in final_visualization
    assert "API-only" not in final_visualization
    assert "MeSH Evaluation Corpus by Category" in final_visualization
    assert "MeSH-Corpus PubMed Publication Years" in final_visualization
    assert ">Unknown<" not in final_visualization
    assert "PubMed articles" in final_visualization
    assert "WHO registry records" in final_visualization
    assert "Study-pub. links" not in final_visualization
    assert "MeSH Corpus Publication Composition" not in final_visualization
    assert "MeSH Corpus Study Multiplicity" not in final_visualization
    assert "Downloaded PDF Coverage" in final_visualization
    assert "Pubs &gt;1 study" not in final_visualization
    assert "Multi-publication rate" not in final_visualization
    assert "canonical" not in final_visualization.casefold()
    data_model_visualization = stage_visualization_paths[8].read_text(
        encoding="utf-8"
    )
    assert "Dataset Units and Relationships" in data_model_visualization
    assert "Concrete corpus example" in data_model_visualization
    assert "Review 1" in data_model_visualization
    assert "ARCTOS Study" in data_model_visualization
    assert "ARCTOS 2008" in data_model_visualization
    assert "ESA network" in data_model_visualization
    assert "Citation occurrences" not in data_model_visualization
    assert "Macdougall 2008" in data_model_visualization
    assert "Kessler 2010" in data_model_visualization
    assert "Occurrence counting" not in data_model_visualization
    assert "Study deduplication" in data_model_visualization
    assert "PMID-set Jaccard = 1.0 for every pair" in data_model_visualization
    assert "Publication deduplication by PMID" in data_model_visualization
    assert "Macdougall 2008 x 3  -&gt;  PMID 18287255" in data_model_visualization
    assert "Kessler 2010 x 3  -&gt;  PMID 19888948" in data_model_visualization
    assert data_model_visualization.count("PMID 18287255") == 1
    assert data_model_visualization.count("PMID 19888948") == 1
    assert "NCT00081471" in data_model_visualization
    assert ">study</text>" in data_model_visualization
    assert "PubMed article" in data_model_visualization
    assert "WHO registry record" in data_model_visualization
    assert "ClinicalTrials.gov" not in data_model_visualization
    assert ">2010</text>" not in data_model_visualization
    assert "Concrete example from the processed corpus" in data_model_visualization
    dedup_logic_visualization = stage_visualization_paths[9].read_text(
        encoding="utf-8"
    )
    assert "Complete-Link Example" in dedup_logic_visualization
    assert "Block group join" in dedup_logic_visualization
    assert "join blocked" in dedup_logic_visualization
    assert 'stroke="#C4071B"' in dedup_logic_visualization
    assert "Existing accepted group" in dedup_logic_visualization
    assert "Ordering cue" in dedup_logic_visualization
    assert "stable ID order" in dedup_logic_visualization
    assert "Why A and B remain together" not in dedup_logic_visualization
    mesh_logic_visualization = stage_visualization_paths[10].read_text(
        encoding="utf-8"
    )
    assert "MeSH Evaluation Selection Logic" in mesh_logic_visualization
    assert "Eligibility gate: every condition must pass" in mesh_logic_visualization
    assert "F03 = Mental disorders" in mesh_logic_visualization
    assert "C04 = Cancer / neoplasms" in mesh_logic_visualization
    assert "C14 = Cardiovascular diseases" in mesh_logic_visualization
    assert "C01 = Infections" in mesh_logic_visualization
    assert "The study linked to the" in mesh_logic_visualization
    assert "article is selected for" in mesh_logic_visualization
    assert "Retain linked PubMed articles" not in mesh_logic_visualization
    assert "Retain linked WHO registry record" not in mesh_logic_visualization
    assert "MeSH evaluation corpus" not in mesh_logic_visualization

    canonical_paths = [
        final_dir / "study_entities.jsonl",
        final_dir / "study_clusters.jsonl",
        final_dir / "publications.jsonl",
        final_dir / "publication_files.jsonl",
        final_dir / "study_publication_links.jsonl",
        final_dir / "vector_dataset.jsonl",
        final_dir / "selected_evaluation_dataset.jsonl",
        final_dir / "vector_dataset_without_openalex.jsonl",
        final_dir / "selected_evaluation_dataset_without_openalex.jsonl",
        final_dir / "vector_dataset_with_openalex.jsonl",
        final_dir / "selected_evaluation_dataset_with_openalex.jsonl",
        final_dir / "final_dataset_comparison.svg",
        final_dir / "selected_evaluation_comparison.svg",
        *stage_visualization_paths,
    ]
    first_hashes = {
        str(path.relative_to(final_dir)): sha256_file(path)
        for path in canonical_paths
    }
    assert first_hashes == read_json(SNAPSHOT / "golden_hashes.json")
    _run_all(snapshot_config, resume=False)
    second_hashes = {
        str(path.relative_to(final_dir)): sha256_file(path)
        for path in canonical_paths
    }
    assert second_hashes == first_hashes


def test_resume_reuses_only_verified_checkpoint(snapshot_config) -> None:
    stage = STAGES[0]
    context = StageContext(snapshot_config, "snapshot", True, False, PROJECT_ROOT)
    execute_stage(stage, context)
    checkpoint = manifest_path(snapshot_config, stage.stage_id)
    before = checkpoint.read_bytes()

    execute_stage(stage, context)
    assert checkpoint.read_bytes() == before
    assert valid_manifest(snapshot_config, stage.stage_id, "snapshot") == (True, "verified")

    output = stage_dir(snapshot_config, "01-parse") / "summary.json"
    output.write_text("{}\n", encoding="utf-8")
    valid, reason = valid_manifest(snapshot_config, stage.stage_id, "snapshot")
    assert not valid
    assert reason.startswith("output hash changed")


def test_code_fingerprint_excludes_generated_bytecode(snapshot_config) -> None:
    fingerprints = _code_fingerprints(snapshot_config)
    paths = [Path(str(row["path"])) for row in fingerprints]

    assert paths
    assert all(path.suffix == ".py" for path in paths)
    assert not any("__pycache__" in path.parts for path in paths)


def test_legacy_snapshot_import_validates_hashes_and_schemas(snapshot_config) -> None:
    manifest = create_snapshot_manifest(snapshot_config, kind="legacy-cache-import")
    assert manifest["missing_required_sources"] == []
    assert manifest["schemas"]["parsed_reviews"]["review_count"] == 3
    assert manifest["schemas"]["pubmed_abstracts"]["row_count"] == 6


def test_failed_stage_checkpoint_can_resume(snapshot_config, tmp_path: Path) -> None:
    output = tmp_path / "recovered.json"

    def fail(_context):
        raise RuntimeError("interrupted")

    stage = Stage("test-interrupted", "Interrupted test", fail)
    context = StageContext(snapshot_config, "snapshot", True, False, PROJECT_ROOT)
    with pytest.raises(RuntimeError, match="interrupted"):
        execute_stage(stage, context)
    assert read_json(manifest_path(snapshot_config, stage.stage_id))["status"] == "failed"

    def recover(_context):
        output.write_text("{}\n", encoding="utf-8")
        return StageResult(outputs=[output], inputs=[], statistics={"recovered": True})

    manifest = execute_stage(Stage(stage.stage_id, stage.name, recover), context)
    assert manifest["status"] == "complete"
    assert manifest["statistics"] == {"recovered": True}


@pytest.mark.full
def test_optional_full_local_snapshot_regression() -> None:
    config_path = PROJECT_ROOT / "pipeline.toml"
    if not config_path.exists() or not (PROJECT_ROOT / ".cache" / "reproducible_pipeline").exists():
        pytest.skip("Local full-data pipeline snapshot is unavailable")
    if not bool(int(__import__("os").environ.get("RUN_FULL_PIPELINE_REGRESSION", "0"))):
        pytest.skip("Set RUN_FULL_PIPELINE_REGRESSION=1 to validate the local full snapshot")

    from cochrane_pipeline.config import load_config, load_environment_file

    load_environment_file(config_path.parent / ".env")
    config = load_config(config_path)
    assert validate_final_outputs(config) == []
