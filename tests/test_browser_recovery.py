from __future__ import annotations

from pathlib import Path

from cochrane_pipeline import browser_recovery
from cochrane_pipeline.io import write_jsonl
from cochrane_pipeline.pdf_store import (
    PdfCandidate,
    PdfTarget,
    download_status_path,
    publication_file_manifest_path,
)


def test_recovery_plan_selects_failed_not_downloaded_targets(
    snapshot_config, monkeypatch
):
    targets = [
        PdfTarget(
            publication_id="pmid:900",
            pmid="900",
            openalex_id="W900",
            candidates=(PdfCandidate("https://example.org/900.pdf", "test"),),
        ),
        PdfTarget(
            publication_id="pmid:901",
            pmid="901",
            openalex_id="W901",
            candidates=(PdfCandidate("https://example.org/901.pdf", "test"),),
        ),
    ]
    monkeypatch.setattr(browser_recovery, "build_public_pdf_targets", lambda config: targets)
    write_jsonl(
        download_status_path(snapshot_config),
        [
            {"publication_id": "pmid:900", "pmid": "900", "status": "unavailable"},
            {"publication_id": "pmid:901", "pmid": "901", "status": "unavailable"},
        ],
    )
    write_jsonl(
        publication_file_manifest_path(snapshot_config),
        [{"publication_id": "pmid:901"}],
    )

    plan = browser_recovery.build_recovery_plan(snapshot_config)

    assert [target.publication_id for target in plan.targets] == ["pmid:900"]
    assert plan.failed_status_count == 2
    assert plan.already_downloaded_count == 1


def test_recovery_plan_filters_candidates_by_host(snapshot_config, monkeypatch):
    target = PdfTarget(
        publication_id="pmid:900",
        pmid="900",
        openalex_id="W900",
        candidates=(
            PdfCandidate("https://www.bmj.com/900.pdf", "bmj"),
            PdfCandidate("https://example.org/900.pdf", "other"),
        ),
    )
    monkeypatch.setattr(
        browser_recovery, "build_public_pdf_targets", lambda config: [target]
    )
    write_jsonl(
        download_status_path(snapshot_config),
        [{"publication_id": "pmid:900", "pmid": "900", "status": "unavailable"}],
    )
    write_jsonl(publication_file_manifest_path(snapshot_config), [])

    plan = browser_recovery.build_recovery_plan(snapshot_config, hosts=["bmj.com"])

    assert len(plan.targets) == 1
    assert [candidate.url for candidate in plan.targets[0].candidates] == [
        "https://www.bmj.com/900.pdf"
    ]


def test_challenge_response_is_never_written_as_pdf(tmp_path: Path):
    class Response:
        status = 403
        url = "https://example.org/paper.pdf"
        headers = {"content-type": "application/pdf"}

        @staticmethod
        def body():
            return b"<html>challenge</html>"

    destination = tmp_path / "paper.pdf.part"
    assert not browser_recovery._write_response_body(
        Response(), destination, max_bytes=1024 * 1024
    )
    assert not destination.exists()
