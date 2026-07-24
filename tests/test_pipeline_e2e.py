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

    assert summary["final"]["vector"]["study_count"] == 6
    assert summary["final"]["vector"]["unique_publication_count"] == 8
    assert summary["final"]["vector"]["study_publication_link_count"] == 10
    assert summary["final"]["vector"]["studies_with_more_than_one_publication"] == 3
    assert summary["final"]["vector"]["publication_type_counts"] == {
        "pubmed_article": 6,
        "who_trial_registration": 2,
    }
    assert summary["final"]["selected_evaluation"]["study_count"] == 5
    assert summary["final"]["selected_evaluation"]["unique_publication_count"] == 7
    assert summary["final"]["selected_evaluation"]["study_publication_link_count"] == 9
    assert summary["final"]["selected_evaluation"]["studies_with_more_than_one_publication"] == 3
    assert summary["final"]["selected_evaluation"]["studies_with_one_publication"] == 2
    assert summary["final"]["vector_without_openalex"] == summary["final"]["vector"]
    assert summary["final"]["selected_evaluation_without_openalex"] == summary["final"]["selected_evaluation"]
    assert summary["final"]["vector_with_openalex"] == summary["final"]["vector"]
    assert (
        summary["final"]["selected_evaluation_with_openalex"]
        == summary["final"]["selected_evaluation"]
    )
    assert summary["final"]["canonical_audit_publication_type_counts"] == {
        "pubmed_article": 6,
        "who_trial_registration": 2,
    }
    assert summary["final"]["candidate_pools"][
        "openalex_pdf_available_vector_after_who"
    ]["unique_publication_count"] == 8
    selection_method = summary["stages"]["selected"]["selection_method"]
    assert selection_method["major_topic_required"] is False
    assert {
        prefix
        for category in selection_method["categories"]
        for prefix in category["tree_prefixes"]
    } == {"F03", "C04", "C14", "C01"}
    pdf_summary = summary["stages"]["pdf_available"]
    assert pdf_summary["computed_openalex_pdf_available_publication_count"] == 6
    assert pdf_summary["stored_openalex_pdf_available_publication_count"] == 5
    assert pdf_summary["stored_signal_mismatch_count"] == 1
    assert pdf_summary["signature_verified_publication_count"] == 5
    assert pdf_summary["embeddable_publication_count"] == 6
    assert pdf_summary["textless_publication_count"] == 0
    assert pdf_summary["candidate_pool"]["unique_publication_count"] == 6
    assert pdf_summary["confirmed_no_key_pdf_subset"][
        "unique_publication_count"
    ] == 5
    assert "content.openalex.org excluded" in pdf_summary[
        "confirmed_no_key_pdf_policy"
    ]
    download_summary = summary["stages"]["pdf_downloaded"]
    assert download_summary["endpoint_verified_target_publication_count"] == 5
    assert download_summary["downloaded_verified_publication_count"] == 5
    assert download_summary["unavailable_publication_count"] == 0
    assert download_summary["pending_publication_count"] == 0
    who_summary = summary["stages"]["who"]
    assert who_summary["locally_available_html_count"] == 2
    assert who_summary["useful_trial_page_count"] == 2
    assert who_summary["rejected_html_page_count"] == 0
    assert who_summary["empty_shell_page_count"] == 0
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
    assert sum(row["who_trialsearch_publication_count"] for row in vector) == 3
    assert len({value for row in vector for value in row["publication_ids"]}) == 8
    vector_with_openalex = list(
        read_jsonl(final_dir / "vector_dataset_with_openalex.jsonl")
    )
    assert len(vector_with_openalex) == 6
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
        )
    ]
    for stage_index, path in enumerate(stage_visualization_paths[:7], start=1):
        content = path.read_text(encoding="utf-8")
        assert f"Stage {stage_index:02d}" in content
        assert "footnote" not in content
    parse_visualization = stage_visualization_paths[0].read_text(encoding="utf-8")
    assert "Input mode" not in parse_visualization
    normalize_visualization = stage_visualization_paths[2].read_text(
        encoding="utf-8"
    )
    assert "Valid PMID occurrences" in normalize_visualization
    assert "Unique PMID publications" in normalize_visualization
    assert "Source entities with PMID links" in normalize_visualization
    assert "Deduplicated studies" in normalize_visualization
    assert "Accepted duplicate-entity pairs" in normalize_visualization
    assert "accepted study-registration ID associations" in normalize_visualization
    pdf_visualization = stage_visualization_paths[3].read_text(encoding="utf-8")
    assert "PDF Qualification and Download Funnel" in pdf_visualization
    assert "public URL + PDF signature" in pdf_visualization
    assert "Optional PDF Coverage Branch" not in pdf_visualization
    assert "Pipeline Overview" in stage_visualization_paths[-1].read_text(
        encoding="utf-8"
    )
    who_visualization = stage_visualization_paths[4].read_text(encoding="utf-8")
    assert "Vector studies before WHO" in who_visualization
    assert "Final vector studies" in who_visualization
    assert "Merged duplicate studies" in who_visualization
    assert "Local HTML Content Filtering" in who_visualization
    assert "Useful trial records" in who_visualization
    assert "Rejected empty/invalid" in who_visualization
    assert "Replay Status" not in who_visualization
    assert "Strict page-marker" not in who_visualization
    mesh_visualization = stage_visualization_paths[5].read_text(encoding="utf-8")
    assert "Vector studies" in mesh_visualization
    assert "pre-WHO" not in mesh_visualization
    assert "Vector candidate studies" not in mesh_visualization
    assert "Selection Rules" not in mesh_visualization
    assert "Selected Studies by Category" in mesh_visualization
    assert "Selected PubMed Publication Years" in mesh_visualization
    overview_visualization = stage_visualization_paths[-1].read_text(
        encoding="utf-8"
    )
    assert "04 Enrich" in overview_visualization
    assert "Optional downloaded PDFs" in overview_visualization
    assert "Selected studies, pre-WHO" not in overview_visualization
    assert "Vector studies after WHO" in overview_visualization
    assert "Selected candidates" not in overview_visualization
    final_visualization = stage_visualization_paths[6].read_text(encoding="utf-8")
    assert "OpenAlex" not in final_visualization
    assert "API-only" not in final_visualization
    assert "Selected Evaluation by MeSH Category" in final_visualization
    assert "Selected PubMed Publication Years" in final_visualization
    assert ">Unknown<" not in final_visualization
    assert "Selected Publication Composition" in final_visualization
    assert "Downloaded PDF Coverage" in final_visualization
    assert "canonical" not in final_visualization.casefold()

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

    from cochrane_pipeline.config import load_config

    config = load_config(config_path)
    assert validate_final_outputs(config) == []
