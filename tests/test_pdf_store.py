from __future__ import annotations

from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from pypdf import PdfWriter

import cochrane_pipeline.pdf_store as pdf_store
from cochrane_pipeline.io import sha256_file, write_json, write_jsonl
from cochrane_pipeline.pdf_store import (
    MARKER_NAME,
    PdfCandidate,
    PdfTarget,
    _HostRateLimiter,
    _RateLimiter,
    _deterministic_sample,
    _download_candidate,
    download_public_pdfs,
    download_status_path,
    initialize_pdf_store,
    is_public_pdf_url,
    load_all_publication_file_manifests,
    load_download_status,
    load_publication_file_manifest,
    pdf_relative_path,
    publication_file_manifest_path,
    validate_pdf_store,
    verify_pdf_file,
)


def _pdf_bytes(*, password: str | None = None, padding: int = 2048) -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.add_metadata({"/Title": "PDF fixture " + "x" * padding})
    if password is not None:
        writer.encrypt(password)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


class _Raw:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def read(self, size: int, decode_content: bool = True) -> bytes:
        del decode_content
        return self.payload[:size]

    def stream(self, chunk_size: int, decode_content: bool = False):
        del decode_content
        for index in range(0, len(self.payload), chunk_size):
            yield self.payload[index : index + chunk_size]


class _Response:
    def __init__(
        self,
        status: int,
        payload: bytes = b"",
        *,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status
        self.payload = payload
        self.headers = headers or {}
        self.raw = _Raw(payload)
        self.closed = False

    def iter_content(self, chunk_size: int):
        for index in range(0, len(self.payload), chunk_size):
            yield self.payload[index : index + chunk_size]

    def close(self) -> None:
        self.closed = True


class _Session:
    def __init__(self, responses: list[_Response]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> _Response:
        self.calls.append({"url": url, **kwargs})
        return self.responses.pop(0)


def _candidate_result(session: _Session, destination: Path, config) -> dict[str, Any]:
    return _download_candidate(
        session,
        PdfCandidate("https://example.org/landing", "fixture"),
        destination,
        config,
        _RateLimiter(10_000),
        _HostRateLimiter(10_000),
    )


def test_public_url_policy_rejects_openalex_content_host() -> None:
    assert is_public_pdf_url("https://example.org/article.pdf")
    assert not is_public_pdf_url("https://content.openalex.org/works/W123.pdf")
    assert not is_public_pdf_url("https://example.org/article.pdf?api_key=secret")
    assert not is_public_pdf_url("https://user:secret@example.org/article.pdf")
    assert not is_public_pdf_url("ftp://example.org/article.pdf")
    assert not is_public_pdf_url("/relative/article.pdf")


def test_pdf_file_validation_accepts_valid_and_rejects_invalid_files(
    tmp_path: Path,
) -> None:
    valid = tmp_path / "valid.pdf"
    valid.write_bytes(_pdf_bytes())
    verified = verify_pdf_file(valid, min_bytes=1024, max_bytes=10 * 1024 * 1024)
    assert verified["page_count"] == 1
    assert verified["sha256"] == sha256_file(valid)

    malformed = tmp_path / "malformed.pdf"
    malformed.write_bytes(b"<html>not a PDF</html>" + b"x" * 2048)
    with pytest.raises(ValueError, match="header signature"):
        verify_pdf_file(malformed, min_bytes=1024, max_bytes=10 * 1024 * 1024)

    truncated = tmp_path / "truncated.pdf"
    truncated.write_bytes(valid.read_bytes().replace(b"%%EOF", b"      "))
    with pytest.raises(ValueError, match="EOF marker"):
        verify_pdf_file(truncated, min_bytes=1024, max_bytes=10 * 1024 * 1024)

    encrypted = tmp_path / "encrypted.pdf"
    encrypted.write_bytes(_pdf_bytes(password="secret"))
    with pytest.raises(ValueError, match="encrypted"):
        verify_pdf_file(encrypted, min_bytes=1024, max_bytes=10 * 1024 * 1024)

    with pytest.raises(ValueError, match="outside accepted range"):
        verify_pdf_file(valid, min_bytes=1024, max_bytes=valid.stat().st_size - 1)


def test_html_recovery_uses_browser_headers_and_atomic_pdf_write(
    snapshot_config, tmp_path: Path
) -> None:
    html = b'<html><meta http-equiv="refresh" content="0; url=/paper.pdf"></html>'
    payload = _pdf_bytes()
    session = _Session(
        [
            _Response(200, html, headers={"Content-Type": "text/html"}),
            _Response(200, payload, headers={"Content-Type": "text/plain"}),
        ]
    )
    destination = tmp_path / "paper.pdf"
    result = _candidate_result(session, destination, snapshot_config)

    assert result["status"] == "success"
    assert destination.read_bytes() == payload
    assert not destination.with_suffix(".pdf.part").exists()
    assert [call["url"] for call in session.calls] == [
        "https://example.org/landing",
        "https://example.org/paper.pdf",
    ]
    assert session.calls[0]["headers"]["User-Agent"].startswith("Mozilla/5.0")
    assert session.calls[0]["headers"]["Accept-Encoding"] == "identity"
    assert session.calls[0]["allow_redirects"] is False


def test_403_retries_with_open_ended_range_and_verifies_complete_pdf(
    snapshot_config, tmp_path: Path
) -> None:
    payload = _pdf_bytes()
    session = _Session(
        [
            _Response(403, b"<html>challenge</html>"),
            _Response(
                206,
                payload,
                headers={
                    "Content-Type": "application/pdf",
                    # Some dynamically stamped PDFs report an inconsistent size.
                    "Content-Range": "bytes 0-99/100",
                },
            ),
        ]
    )
    destination = tmp_path / "range-fallback.pdf"
    result = _candidate_result(session, destination, snapshot_config)

    assert result["status"] == "success"
    assert result["transport_type"] == "open_ended_range"
    assert result["range_fallback_trigger_status"] == 403
    assert "Range" not in session.calls[0]["headers"]
    assert session.calls[1]["headers"]["Range"] == "bytes=0-"
    assert session.calls[1]["headers"]["Accept-Encoding"] == "identity"
    assert destination.read_bytes() == payload


def test_open_ended_range_failure_stops_after_one_fallback(
    snapshot_config, tmp_path: Path
) -> None:
    session = _Session(
        [
            _Response(403, b"<html>challenge</html>"),
            _Response(403, b"<html>still challenged</html>"),
        ]
    )
    result = _candidate_result(session, tmp_path / "blocked.pdf", snapshot_config)
    assert result["status"] == "failed"
    assert result["http_status"] == 403
    assert result["transport_type"] == "open_ended_range"
    assert result["range_fallback_trigger_status"] == 403
    assert len(session.calls) == 2


def test_content_type_is_not_accepted_without_valid_pdf_bytes(
    snapshot_config, tmp_path: Path
) -> None:
    html = b"<html><body>not a PDF</body></html>"
    session = _Session(
        [_Response(200, html, headers={"Content-Type": "application/pdf"})]
    )
    result = _candidate_result(session, tmp_path / "mislabeled.pdf", snapshot_config)
    assert result["status"] == "failed"
    assert result["reason"] == "html_without_public_pdf_redirect"


def test_redirect_to_openalex_content_is_rejected_before_request(
    snapshot_config, tmp_path: Path
) -> None:
    session = _Session(
        [
            _Response(
                302,
                headers={"Location": "https://content.openalex.org/works/W1.pdf"},
            )
        ]
    )
    result = _candidate_result(session, tmp_path / "blocked.pdf", snapshot_config)
    assert result["status"] == "failed"
    assert result["reason"] == "redirect_to_prohibited_url"
    assert len(session.calls) == 1


def test_sampling_is_deterministic_and_seeded() -> None:
    targets = [
        PdfTarget(f"pmid:{value}", str(value), None, ()) for value in range(100, 120)
    ]
    first = [row.publication_id for row in _deterministic_sample(targets, 5, "a")]
    assert first == [
        row.publication_id for row in _deterministic_sample(list(reversed(targets)), 5, "a")
    ]
    assert first != [
        row.publication_id for row in _deterministic_sample(targets, 5, "b")
    ]


def test_store_marker_prevents_local_fallback_and_store_replacement(
    snapshot_config,
) -> None:
    external_required = replace(
        snapshot_config,
        pdf_download=replace(
            snapshot_config.pdf_download,
            require_external_volume=True,
        ),
    )
    with pytest.raises(RuntimeError, match="not on an external volume"):
        validate_pdf_store(external_required)

    marker_path = snapshot_config.paths.pdf_store_dir / MARKER_NAME
    marker = {
        "format_version": 1,
        "store_id": "wrong-store",
        "device_id": snapshot_config.paths.pdf_store_dir.stat().st_dev,
    }
    write_json(marker_path, marker)
    with pytest.raises(RuntimeError, match="store_id"):
        validate_pdf_store(snapshot_config)


def test_initialization_never_creates_a_missing_mount_parent(
    snapshot_config, tmp_path: Path
) -> None:
    paths = replace(
        snapshot_config.paths,
        pdf_store_dir=tmp_path / "missing-volume" / "pdf-store",
    )
    config = replace(snapshot_config, paths=paths)
    with pytest.raises(RuntimeError, match="parent is missing"):
        initialize_pdf_store(config)
    assert not paths.pdf_store_dir.exists()


def test_resume_recovers_valid_unmanifested_file(
    snapshot_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = PdfTarget(
        "pmid:999",
        "999",
        "W999",
        (PdfCandidate("https://example.org/999.pdf", "fixture"),),
    )
    destination = snapshot_config.paths.pdf_store_dir / pdf_relative_path("999")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(_pdf_bytes())
    monkeypatch.setattr(pdf_store, "build_public_pdf_targets", lambda config: [target])
    monkeypatch.setattr(
        pdf_store,
        "_download_target",
        lambda *args, **kwargs: pytest.fail("recovered file should not be downloaded"),
    )

    summary = download_public_pdfs(snapshot_config, resume=True)
    rows = load_publication_file_manifest(snapshot_config, verify_files=True)
    assert summary["recovered_existing"] == 1
    assert [row["publication_id"] for row in rows] == ["pmid:999"]
    assert rows[0]["source_type"] == "recovered_existing"


def test_materialized_manifest_includes_verified_browser_recovery(
    snapshot_config,
) -> None:
    recovery_pdf = (
        snapshot_config.paths.pdf_store_dir
        / "browser_recovery"
        / pdf_relative_path("997")
    )
    recovery_pdf.parent.mkdir(parents=True, exist_ok=True)
    recovery_pdf.write_bytes(_pdf_bytes())
    write_jsonl(
        snapshot_config.paths.pdf_store_dir
        / "browser_recovery"
        / "publication_files.jsonl",
        [
            {
                "publication_id": "pmid:997",
                "pmid": "997",
                "store_id": snapshot_config.pdf_download.store_id,
                "relative_path": f"browser_recovery/{pdf_relative_path('997')}",
                "sha256": sha256_file(recovery_pdf),
                "size_bytes": recovery_pdf.stat().st_size,
                "page_count": 1,
                "media_type": "application/pdf",
                "source_type": "browser_recovered_public_url",
                "source_host": "example.org",
                "transport_type": None,
                "verification_status": "verified",
            }
        ],
    )

    rows = load_all_publication_file_manifests(
        snapshot_config, verify_files=True
    )

    assert len(rows) == 6
    assert "pmid:997" in {row["publication_id"] for row in rows}


def test_corrupt_manifest_entry_is_removed_when_retry_fails(
    snapshot_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = PdfTarget(
        "pmid:998",
        "998",
        None,
        (PdfCandidate("https://example.org/998.pdf", "fixture"),),
    )
    destination = snapshot_config.paths.pdf_store_dir / pdf_relative_path("998")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(b"not a PDF" + b"x" * 2048)
    write_jsonl(
        publication_file_manifest_path(snapshot_config),
        [
            {
                "publication_id": "pmid:998",
                "pmid": "998",
                "store_id": snapshot_config.pdf_download.store_id,
                "relative_path": pdf_relative_path("998"),
                "sha256": sha256_file(destination),
                "size_bytes": destination.stat().st_size,
                "page_count": 1,
                "media_type": "application/pdf",
                "source_type": "fixture",
                "source_host": "example.org",
                "transport_type": "standard",
                "openalex_id": None,
                "verification_status": "verified",
            }
        ],
    )
    monkeypatch.setattr(pdf_store, "build_public_pdf_targets", lambda config: [target])
    monkeypatch.setattr(
        pdf_store,
        "_download_target",
        lambda *args, **kwargs: {
            "publication_id": "pmid:998",
            "pmid": "998",
            "success": False,
            "attempts": [{"status": "failed", "reason": "http_error"}],
        },
    )

    summary = download_public_pdfs(snapshot_config, resume=True)
    assert load_publication_file_manifest(snapshot_config) == []
    assert not destination.exists()
    assert summary["unavailable_publication_count"] == 1
    assert load_download_status(snapshot_config)[0]["status"] == "unavailable"
    assert download_status_path(snapshot_config).is_file()


def test_worker_exception_marks_target_unavailable_and_continues(
    snapshot_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    targets = [
        PdfTarget(
            f"pmid:{pmid}",
            pmid,
            None,
            (PdfCandidate(f"https://example.org/{pmid}.pdf", "fixture"),),
        )
        for pmid in ("996", "997")
    ]
    monkeypatch.setattr(pdf_store, "build_public_pdf_targets", lambda config: targets)

    def fail_download(target, *args, **kwargs):
        if target.pmid == "996":
            raise UnicodeDecodeError("utf-8", b"\xe1", 0, 1, "invalid continuation byte")
        return {
            "publication_id": target.publication_id,
            "pmid": target.pmid,
            "success": False,
            "attempts": [{"status": "failed", "reason": "http_error"}],
        }

    monkeypatch.setattr(pdf_store, "_download_target", fail_download)

    summary = download_public_pdfs(snapshot_config, resume=True)
    statuses = {row["publication_id"]: row for row in load_download_status(snapshot_config)}

    assert summary["failed_this_run"] == 2
    assert statuses["pmid:996"]["status"] == "unavailable"
    assert statuses["pmid:996"]["attempts"][0]["reason"] == "worker_exception"
    assert statuses["pmid:996"]["attempts"][0]["error_type"] == "UnicodeDecodeError"
    assert statuses["pmid:997"]["status"] == "unavailable"
