from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

from .config import PipelineConfig
from .io import read_json, read_jsonl, sha256_file, write_json, write_jsonl


STORE_FORMAT_VERSION = 1
OPENALEX_CONTENT_HOST = "content.openalex.org"
MARKER_NAME = ".cochrane-pdf-store.json"
FILE_MANIFEST_NAME = "publication_files.jsonl"
STATUS_NAME = "download_status.jsonl"
RECOVERY_FILE_MANIFEST = Path("browser_recovery/publication_files.jsonl")
ATTEMPTS_NAME = "download_attempts.jsonl"
SUMMARY_NAME = "download_summary.json"
PDF_HEADER_WINDOW = 1024
PDF_EOF_WINDOW = 64 * 1024
HTML_INSPECTION_LIMIT = 2 * 1024 * 1024
HTTP_REDIRECT_LIMIT = 10
CHECKPOINT_INTERVAL = 25
CHUNK_SIZE = 128 * 1024
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

# pypdf reports recoverable syntax defects through logging; structural failures
# still surface as exceptions from verify_pdf_file.
logging.getLogger("pypdf").setLevel(logging.ERROR)


@dataclass(frozen=True)
class PdfCandidate:
    url: str
    source_type: str


@dataclass(frozen=True)
class PdfTarget:
    publication_id: str
    pmid: str
    openalex_id: str | None
    candidates: tuple[PdfCandidate, ...]


class _RateLimiter:
    def __init__(self, requests_per_second: float) -> None:
        self.interval = 1.0 / requests_per_second
        self.lock = threading.Lock()
        self.last_request = 0.0

    def wait(self) -> None:
        with self.lock:
            delay = self.interval - (time.monotonic() - self.last_request)
            if delay > 0:
                time.sleep(delay)
            self.last_request = time.monotonic()


class _HostRateLimiter:
    def __init__(self, requests_per_second: float) -> None:
        self.interval = 1.0 / requests_per_second
        self.registry_lock = threading.Lock()
        self.host_locks: dict[str, threading.Lock] = {}
        self.last_request: dict[str, float] = {}

    def wait(self, url: str) -> None:
        host = str(urlparse(url).hostname or "").casefold()
        with self.registry_lock:
            lock = self.host_locks.setdefault(host, threading.Lock())
        with lock:
            delay = self.interval - (time.monotonic() - self.last_request.get(host, 0.0))
            if delay > 0:
                time.sleep(delay)
            self.last_request[host] = time.monotonic()


def is_public_pdf_url(value: Any) -> bool:
    url = str(value or "").strip()
    parsed = urlparse(url)
    query_keys = {
        "".join(character for character in key.casefold() if character.isalnum())
        for key, _ in parse_qsl(parsed.query, keep_blank_values=True)
    }
    return (
        parsed.scheme in {"http", "https"}
        and bool(parsed.hostname)
        and parsed.username is None
        and parsed.password is None
        and parsed.hostname.casefold() != OPENALEX_CONTENT_HOST
        and "apikey" not in query_keys
    )


def redact_url(value: str | None) -> str | None:
    if not value:
        return value
    parsed = urlparse(value)
    redacted = []
    for key, item in parse_qsl(parsed.query, keep_blank_values=True):
        lowered = key.casefold()
        sensitive = (
            lowered == "api_key"
            or lowered.startswith("x-amz-")
            or any(part in lowered for part in ("signature", "credential", "token"))
        )
        redacted.append((key, "REDACTED" if sensitive else item))
    return urlunparse(parsed._replace(query=urlencode(redacted)))


def pdf_relative_path(pmid: str) -> str:
    shard = pmid[-2:].rjust(2, "0")
    return f"pdfs/{shard}/{pmid}.pdf"


def _marker_path(config: PipelineConfig) -> Path:
    return config.paths.pdf_store_dir / MARKER_NAME


def publication_file_manifest_path(config: PipelineConfig) -> Path:
    return config.paths.pdf_store_dir / FILE_MANIFEST_NAME


def download_status_path(config: PipelineConfig) -> Path:
    return config.paths.pdf_store_dir / STATUS_NAME


def _ensure_external_device(config: PipelineConfig, device_id: int) -> None:
    if not config.pdf_download.require_external_volume:
        return
    project_device = config.config_path.parent.stat().st_dev
    if device_id == project_device:
        raise RuntimeError(
            "Configured PDF store is not on an external volume; refusing local fallback"
        )


def initialize_pdf_store(config: PipelineConfig) -> dict[str, Any]:
    root = config.paths.pdf_store_dir
    if not root.parent.exists():
        raise RuntimeError(
            f"PDF store parent is missing; mount the external volume first: {root.parent}"
        )
    parent_device = root.parent.stat().st_dev
    _ensure_external_device(config, parent_device)
    root.mkdir(parents=False, exist_ok=True)
    if root.stat().st_dev != parent_device:
        raise RuntimeError("PDF store changed devices while being initialized")

    marker_path = _marker_path(config)
    if marker_path.exists():
        marker = validate_pdf_store(config, require_writable=True)
    else:
        existing = [path for path in root.iterdir() if path.name != MARKER_NAME]
        if existing:
            raise RuntimeError(
                f"Refusing to initialize non-empty unmarked PDF store: {root}"
            )
        marker = {
            "format_version": STORE_FORMAT_VERSION,
            "store_id": config.pdf_download.store_id,
            "device_id": root.stat().st_dev,
        }
        write_json(marker_path, marker)
        (root / "pdfs").mkdir(exist_ok=True)

    probe = root / ".write-test"
    probe.write_bytes(b"ok\n")
    probe.unlink()
    free = shutil.disk_usage(root).free
    if free < config.pdf_download.reserve_free_space_bytes:
        raise RuntimeError(
            f"PDF store has insufficient free space: {free} bytes available"
        )
    return {
        **marker,
        "root": str(root),
        "free_bytes": free,
    }


def validate_pdf_store(
    config: PipelineConfig, *, require_writable: bool = False
) -> dict[str, Any]:
    root = config.paths.pdf_store_dir
    marker_path = _marker_path(config)
    if not root.is_dir() or not marker_path.is_file():
        raise RuntimeError(
            f"PDF store is not initialized or the SSD is disconnected: {root}"
        )
    marker = read_json(marker_path)
    if marker.get("format_version") != STORE_FORMAT_VERSION:
        raise RuntimeError("Unsupported PDF store format version")
    if marker.get("store_id") != config.pdf_download.store_id:
        raise RuntimeError("PDF store marker does not match configured store_id")
    device_id = root.stat().st_dev
    if int(marker.get("device_id") or -1) != device_id:
        raise RuntimeError("PDF store device does not match its initialization marker")
    _ensure_external_device(config, device_id)
    if require_writable and not os.access(root, os.W_OK):
        raise RuntimeError(f"PDF store is not writable: {root}")
    return marker


def _safe_file_path(config: PipelineConfig, relative_path: str) -> Path:
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe PDF relative path: {relative_path}")
    root = config.paths.pdf_store_dir.resolve()
    path = (root / relative).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"PDF path escapes configured store: {relative_path}")
    return path


def verify_pdf_file(
    path: Path,
    *,
    min_bytes: int,
    max_bytes: int,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"PDF file is missing: {path}")
    size = path.stat().st_size
    if expected_size is not None and size != expected_size:
        raise ValueError(f"PDF size mismatch: expected {expected_size}, found {size}")
    if not min_bytes <= size <= max_bytes:
        raise ValueError(f"PDF size outside accepted range: {size}")
    with path.open("rb") as handle:
        prefix = handle.read(PDF_HEADER_WINDOW)
        handle.seek(max(0, size - PDF_EOF_WINDOW))
        suffix = handle.read()
    header_offset = prefix.find(b"%PDF-")
    if header_offset < 0 or b"<html" in prefix[:header_offset].lower():
        raise ValueError("PDF header signature is missing")
    if b"%%EOF" not in suffix:
        raise ValueError("PDF EOF marker is missing")
    digest = sha256_file(path)
    if expected_sha256 is not None and digest.casefold() != expected_sha256.casefold():
        raise ValueError("PDF SHA-256 mismatch")
    try:
        reader = PdfReader(str(path), strict=False)
        encrypted = bool(reader.is_encrypted)
        if encrypted and reader.decrypt("") == 0:
            raise ValueError("PDF is encrypted and cannot be opened")
        page_count = len(reader.pages)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"PDF parser rejected file: {exc}") from exc
    if page_count < 1:
        raise ValueError("PDF contains no pages")
    return {
        "sha256": digest,
        "size_bytes": size,
        "page_count": page_count,
        "encrypted": encrypted,
        "verification_status": "verified",
    }


def _validate_manifest_row(config: PipelineConfig, row: dict[str, Any]) -> None:
    publication_id = str(row.get("publication_id") or "")
    if not publication_id.startswith("pmid:"):
        raise ValueError(f"Invalid publication file ID: {publication_id}")
    if row.get("store_id") != config.pdf_download.store_id:
        raise ValueError(f"Incorrect store_id for {publication_id}")
    if row.get("verification_status") != "verified":
        raise ValueError(f"Unverified row in publication file manifest: {publication_id}")
    _safe_file_path(config, str(row.get("relative_path") or ""))
    if not isinstance(row.get("size_bytes"), int) or int(row["size_bytes"]) <= 0:
        raise ValueError(f"Invalid PDF size for {publication_id}")
    if not isinstance(row.get("page_count"), int) or int(row["page_count"]) <= 0:
        raise ValueError(f"Invalid PDF page count for {publication_id}")
    if not isinstance(row.get("sha256"), str) or len(str(row["sha256"])) != 64:
        raise ValueError(f"Invalid PDF hash for {publication_id}")
    if row.get("transport_type") not in {
        None,
        "standard",
        "open_ended_range",
        "recovered_existing",
    }:
        raise ValueError(f"Invalid PDF transport type for {publication_id}")


def load_publication_file_manifest(
    config: PipelineConfig,
    *,
    verify_files: bool = False,
    allow_stale_files: bool = False,
) -> list[dict[str, Any]]:
    path = publication_file_manifest_path(config)
    if not path.exists():
        return []
    rows = list(read_jsonl(path))
    seen: set[str] = set()
    for row in rows:
        _validate_manifest_row(config, row)
        publication_id = str(row["publication_id"])
        if publication_id in seen:
            raise ValueError(f"Duplicate publication file row: {publication_id}")
        seen.add(publication_id)
        file_path = _safe_file_path(config, str(row["relative_path"]))
        if verify_files:
            verified = verify_pdf_file(
                file_path,
                min_bytes=config.pdf_download.min_pdf_size_bytes,
                max_bytes=config.pdf_download.max_pdf_size_bytes,
                expected_size=int(row["size_bytes"]),
                expected_sha256=str(row["sha256"]),
            )
            if verified["page_count"] != int(row["page_count"]):
                raise ValueError(f"PDF page count changed for {publication_id}")
        elif (
            not allow_stale_files
            and (not file_path.is_file() or file_path.stat().st_size != int(row["size_bytes"]))
        ):
            raise ValueError(f"PDF file missing or wrong size for {publication_id}")
    return sorted(rows, key=lambda row: str(row["publication_id"]))


def load_all_publication_file_manifests(
    config: PipelineConfig,
    *,
    verify_files: bool = False,
    allow_stale_files: bool = False,
) -> list[dict[str, Any]]:
    """Load primary and automated-browser PDF results as one materialized corpus."""
    rows = load_publication_file_manifest(
        config,
        verify_files=verify_files,
        allow_stale_files=allow_stale_files,
    )
    recovery_path = config.paths.pdf_store_dir / RECOVERY_FILE_MANIFEST
    if not recovery_path.is_file():
        return rows

    by_publication_id = {str(row["publication_id"]): row for row in rows}
    for row in read_jsonl(recovery_path):
        _validate_manifest_row(config, row)
        publication_id = str(row["publication_id"])
        existing = by_publication_id.get(publication_id)
        if existing is not None:
            if (
                existing.get("sha256") != row.get("sha256")
                or existing.get("relative_path") != row.get("relative_path")
            ):
                raise ValueError(
                    f"Conflicting primary and browser PDF rows: {publication_id}"
                )
            continue
        file_path = _safe_file_path(config, str(row["relative_path"]))
        if verify_files:
            verified = verify_pdf_file(
                file_path,
                min_bytes=config.pdf_download.min_pdf_size_bytes,
                max_bytes=config.pdf_download.max_pdf_size_bytes,
                expected_size=int(row["size_bytes"]),
                expected_sha256=str(row["sha256"]),
            )
            if verified["page_count"] != int(row["page_count"]):
                raise ValueError(f"PDF page count changed for {publication_id}")
        elif (
            not allow_stale_files
            and (
                not file_path.is_file()
                or file_path.stat().st_size != int(row["size_bytes"])
            )
        ):
            raise ValueError(f"PDF file missing or wrong size for {publication_id}")
        by_publication_id[publication_id] = row
    return sorted(by_publication_id.values(), key=lambda row: str(row["publication_id"]))


def verify_publication_file_manifest(
    config: PipelineConfig, *, full: bool
) -> dict[str, Any]:
    validate_pdf_store(config)
    rows = load_all_publication_file_manifests(config, verify_files=full)
    hashes = Counter(str(row["sha256"]) for row in rows)
    total_bytes = sum(int(row["size_bytes"]) for row in rows)
    return {
        "store_id": config.pdf_download.store_id,
        "full_verification": full,
        "verified_publication_count": len(rows),
        "total_bytes": total_bytes,
        "duplicate_sha256_count": sum(count > 1 for count in hashes.values()),
        "file_size_bytes": _integer_distribution(
            [int(row["size_bytes"]) for row in rows]
        ),
    }


def _integer_distribution(values: Iterable[int]) -> dict[str, int | None]:
    ordered = sorted(int(value) for value in values)
    if not ordered:
        return {
            "count": 0,
            "minimum": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "maximum": None,
            "mean": None,
        }

    def percentile(fraction: float) -> int:
        index = round((len(ordered) - 1) * fraction)
        return ordered[index]

    return {
        "count": len(ordered),
        "minimum": ordered[0],
        "p25": percentile(0.25),
        "median": percentile(0.5),
        "p75": percentile(0.75),
        "p90": percentile(0.9),
        "p95": percentile(0.95),
        "maximum": ordered[-1],
        "mean": round(sum(ordered) / len(ordered)),
    }


def load_download_status(config: PipelineConfig) -> list[dict[str, Any]]:
    path = download_status_path(config)
    if not path.exists():
        return []
    rows = list(read_jsonl(path))
    seen: set[str] = set()
    for row in rows:
        publication_id = str(row.get("publication_id") or "")
        if not publication_id.startswith("pmid:"):
            raise ValueError(f"Invalid PDF download status ID: {publication_id}")
        if publication_id in seen:
            raise ValueError(f"Duplicate PDF download status: {publication_id}")
        if row.get("status") not in {"downloaded", "unavailable"}:
            raise ValueError(f"Invalid PDF download status for {publication_id}")
        seen.add(publication_id)
    return sorted(rows, key=lambda row: str(row["publication_id"]))


def summarize_pdf_store_state(
    config: PipelineConfig,
    *,
    target_publication_ids: Iterable[str],
    file_rows: Iterable[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    target_ids = set(target_publication_ids)
    files = (
        list(file_rows)
        if file_rows is not None
        else load_all_publication_file_manifests(config)
    )
    files = [row for row in files if str(row["publication_id"]) in target_ids]
    file_ids = {str(row["publication_id"]) for row in files}
    statuses = {
        str(row["publication_id"]): row
        for row in load_download_status(config)
        if str(row["publication_id"]) in target_ids
    }
    unavailable_ids = {
        publication_id
        for publication_id, row in statuses.items()
        if row.get("status") == "unavailable" and publication_id not in file_ids
    }
    attempt_failure_reasons: Counter[str] = Counter()
    terminal_failure_reasons: Counter[str] = Counter()
    failure_http_statuses: Counter[str] = Counter()
    for publication_id in unavailable_ids:
        attempts = statuses[publication_id].get("attempts") or []
        for attempt in attempts:
            if attempt.get("status") != "success":
                attempt_failure_reasons[str(attempt.get("reason") or "unknown")] += 1
                if attempt.get("http_status") is not None:
                    failure_http_statuses[str(attempt["http_status"])] += 1
        terminal = attempts[-1] if attempts else {}
        terminal_failure_reasons[str(terminal.get("reason") or "unknown")] += 1
    hashes = Counter(str(row["sha256"]) for row in files)
    return {
        "target_publication_count": len(target_ids),
        "downloaded_verified_publication_count": len(file_ids),
        "unavailable_publication_count": len(unavailable_ids),
        "pending_publication_count": len(target_ids - file_ids - unavailable_ids),
        "total_stored_bytes": sum(int(row["size_bytes"]) for row in files),
        "file_size_bytes": _integer_distribution(
            int(row["size_bytes"]) for row in files
        ),
        "duplicate_sha256_count": sum(count > 1 for count in hashes.values()),
        "downloaded_by_source_type": dict(
            sorted(Counter(str(row.get("source_type") or "unknown") for row in files).items())
        ),
        "downloaded_by_host": dict(
            sorted(Counter(str(row.get("source_host") or "unknown") for row in files).items())
        ),
        "downloaded_by_transport_type": dict(
            sorted(
                Counter(
                    str(row.get("transport_type") or "unknown") for row in files
                ).items()
            )
        ),
        "terminal_failure_by_reason": dict(sorted(terminal_failure_reasons.items())),
        "attempt_failure_by_reason": dict(sorted(attempt_failure_reasons.items())),
        "failure_http_status_counts": dict(sorted(failure_http_statuses.items())),
    }


def _rows_by_pmid(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {
        str(row["pmid"]): row
        for row in read_jsonl(path)
        if row.get("pmid") is not None
    }


def _candidate_values(openalex: dict[str, Any], field: str) -> Iterable[str]:
    value = openalex.get(field)
    if isinstance(value, list):
        yield from (str(item) for item in value if item)
    elif value:
        yield str(value)


def build_public_pdf_targets(config: PipelineConfig) -> list[PdfTarget]:
    stage04 = config.paths.work_dir / "04_verified_pdf"
    strict_path = stage04 / "strict_verified_publications.jsonl"
    if not strict_path.exists():
        raise FileNotFoundError(
            f"Run stage 04 before planning PDF downloads: {strict_path}"
        )
    openalex_by_pmid = _rows_by_pmid(config.paths.openalex_works)
    high_by_pmid = _rows_by_pmid(config.paths.verified_pdf_high)
    targets = []
    for publication in read_jsonl(strict_path):
        pmid = str(publication.get("pmid") or "")
        if not pmid:
            continue
        pdf = publication.get("pdf") or {}
        openalex = openalex_by_pmid.get(pmid, {})
        high = high_by_pmid.get(pmid, {})
        raw_candidates: list[tuple[str, Any]] = [
            ("verified_final_url", pdf.get("final_url")),
            ("verified_requested_url", pdf.get("requested_url")),
            ("html_recovered_high", high.get("successful_final_url")),
            ("html_recovered_high", high.get("successful_url")),
            ("openalex_best_oa_pdf_url", openalex.get("best_oa_pdf_url")),
            ("openalex_primary_pdf_url", openalex.get("primary_pdf_url")),
        ]
        raw_candidates.extend(
            ("openalex_pdf_url", value)
            for field in ("pdf_urls", "location_pdf_urls")
            for value in _candidate_values(openalex, field)
        )
        candidates: list[PdfCandidate] = []
        seen: set[str] = set()
        for source_type, value in raw_candidates:
            url = str(value or "").strip()
            if not is_public_pdf_url(url) or url in seen:
                continue
            seen.add(url)
            candidates.append(PdfCandidate(url=url, source_type=source_type))
        if not candidates:
            raise ValueError(f"Confirmed no-key publication has no public URL: pmid:{pmid}")
        targets.append(
            PdfTarget(
                publication_id=f"pmid:{pmid}",
                pmid=pmid,
                openalex_id=str(openalex.get("openalex_id") or "") or None,
                candidates=tuple(candidates),
            )
        )
    return sorted(targets, key=lambda target: int(target.pmid))


def _deterministic_sample(
    targets: list[PdfTarget], limit: int, seed: str
) -> list[PdfTarget]:
    if limit <= 0 or limit >= len(targets):
        return targets
    return sorted(
        targets,
        key=lambda target: hashlib.sha256(
            f"{seed}\0{target.publication_id}".encode("utf-8")
        ).hexdigest(),
    )[:limit]


def plan_public_pdf_download(
    config: PipelineConfig, *, limit: int = 0, sample_seed: str = "thesis-v1"
) -> dict[str, Any]:
    targets = build_public_pdf_targets(config)
    selected = _deterministic_sample(targets, limit, sample_seed)
    manifest_rows = (
        load_all_publication_file_manifests(config)
        if publication_file_manifest_path(config).exists()
        or (config.paths.pdf_store_dir / RECOVERY_FILE_MANIFEST).exists()
        else []
    )
    existing = {str(row["publication_id"]) for row in manifest_rows}
    pending = sum(target.publication_id not in existing for target in selected)
    estimated_bytes = pending * config.pdf_download.estimated_pdf_size_bytes
    return {
        "policy": "public_urls_only",
        "openalex_content_host_excluded": OPENALEX_CONTENT_HOST,
        "target_publication_count": len(targets),
        "selected_publication_count": len(selected),
        "already_downloaded_selected_count": len(selected) - pending,
        "pending_selected_count": pending,
        "estimated_remaining_bytes": estimated_bytes,
        "store_root": str(config.paths.pdf_store_dir),
        "store_id": config.pdf_download.store_id,
        "sample_seed": sample_seed if limit else None,
    }


def _looks_like_pdf_prefix(payload: bytes) -> bool:
    offset = payload[:PDF_HEADER_WINDOW].find(b"%PDF-")
    return offset >= 0 and b"<html" not in payload[:offset].lower()


def _looks_like_html(content_type: str | None, prefix: bytes) -> bool:
    lowered = prefix[:4096].lstrip().lower()
    return bool(content_type and "html" in content_type.casefold()) or lowered.startswith(
        (b"<!doctype html", b"<html")
    )


def _html_follow_target(payload: bytes, base_url: str) -> str | None:
    soup = BeautifulSoup(payload.decode("utf-8", errors="replace"), "html.parser")
    for meta in soup.find_all("meta"):
        if str(meta.get("http-equiv") or "").casefold() != "refresh":
            continue
        content = str(meta.get("content") or "")
        if "url=" in content.casefold():
            target = content.split("=", 1)[1].strip(" '\"")
            if target:
                return urljoin(base_url, target)
    for tag, attribute in (
        ("a", "href"),
        ("iframe", "src"),
        ("embed", "src"),
        ("object", "data"),
    ):
        for node in soup.find_all(tag):
            value = str(node.get(attribute) or "").strip()
            parsed = urlparse(value)
            if parsed.path.casefold().endswith(".pdf") or "/pdf" in parsed.path.casefold():
                return urljoin(base_url, value)
    return None


def _request_headers(*, open_ended_range: bool = False) -> dict[str, str]:
    headers = {
        "User-Agent": BROWSER_USER_AGENT,
        "Accept": "application/pdf,application/octet-stream,text/html;q=0.8,*/*;q=0.5",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "identity",
        "Connection": "close",
    }
    if open_ended_range:
        headers["Range"] = "bytes=0-"
    return headers


def _transient_status(status: int | None) -> bool:
    return status == 429 or bool(status and 500 <= status <= 599)


def _download_candidate(
    session: requests.Session,
    candidate: PdfCandidate,
    destination: Path,
    config: PipelineConfig,
    global_limiter: _RateLimiter,
    host_limiter: _HostRateLimiter,
) -> dict[str, Any]:
    current_url = candidate.url
    redirect_chain: list[str] = []
    html_redirects = 0
    http_redirects = 0
    open_ended_range = False
    range_fallback_trigger_status: int | None = None
    while True:
        if not is_public_pdf_url(current_url):
            return {
                "status": "failed",
                "reason": "prohibited_or_invalid_url",
                "url": redact_url(current_url),
                "transient": False,
            }
        host_limiter.wait(current_url)
        global_limiter.wait()
        try:
            response = session.get(
                current_url,
                headers=_request_headers(open_ended_range=open_ended_range),
                timeout=config.pdf_download.timeout_seconds,
                stream=True,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            return {
                "status": "failed",
                "reason": type(exc).__name__,
                "error": str(exc),
                "url": redact_url(current_url),
                "transient": True,
            }

        status = response.status_code
        if status in {301, 302, 303, 307, 308}:
            location = response.headers.get("Location")
            response.close()
            if not location or http_redirects >= HTTP_REDIRECT_LIMIT:
                return {
                    "status": "failed",
                    "reason": "invalid_or_excessive_http_redirect",
                    "http_status": status,
                    "url": redact_url(current_url),
                    "transient": False,
                }
            next_url = urljoin(current_url, location)
            if not is_public_pdf_url(next_url):
                return {
                    "status": "failed",
                    "reason": "redirect_to_prohibited_url",
                    "http_status": status,
                    "url": redact_url(current_url),
                    "redirect_url": redact_url(next_url),
                    "transient": False,
                }
            redirect_chain.append(str(redact_url(next_url)))
            current_url = next_url
            http_redirects += 1
            continue

        if status == 403 and not open_ended_range:
            response.close()
            open_ended_range = True
            range_fallback_trigger_status = status
            continue

        if not 200 <= status <= 299:
            body = response.raw.read(500, decode_content=False).decode(
                "utf-8", errors="replace"
            )
            response.close()
            return {
                "status": "failed",
                "reason": "http_error",
                "http_status": status,
                "error": body,
                "url": redact_url(current_url),
                "transient": _transient_status(status),
                "transport_type": (
                    "open_ended_range" if open_ended_range else "standard"
                ),
                "range_fallback_trigger_status": range_fallback_trigger_status,
            }

        content_length = response.headers.get("Content-Length")
        if content_length and content_length.isdigit() and int(content_length) > (
            config.pdf_download.max_pdf_size_bytes
        ):
            response.close()
            return {
                "status": "failed",
                "reason": "content_length_exceeds_limit",
                "http_status": status,
                "url": redact_url(current_url),
                "transient": False,
            }

        iterator = response.raw.stream(CHUNK_SIZE, decode_content=False)
        try:
            first = next(iterator)
        except StopIteration:
            first = b""
        except Exception as exc:
            response.close()
            return {
                "status": "failed",
                "reason": "response_stream_error",
                "error": str(exc),
                "http_status": status,
                "url": redact_url(current_url),
                "transient": isinstance(exc, (OSError, requests.RequestException)),
                "transport_type": (
                    "open_ended_range" if open_ended_range else "standard"
                ),
                "range_fallback_trigger_status": range_fallback_trigger_status,
            }
        content_type = response.headers.get("Content-Type")
        if not _looks_like_pdf_prefix(first) and _looks_like_html(content_type, first):
            chunks = [first]
            size = len(first)
            for chunk in iterator:
                chunks.append(chunk)
                size += len(chunk)
                if size >= HTML_INSPECTION_LIMIT:
                    break
            response.close()
            target = _html_follow_target(b"".join(chunks), current_url)
            if (
                target
                and html_redirects < config.pdf_download.html_redirect_limit
                and is_public_pdf_url(target)
            ):
                redirect_chain.append(str(redact_url(target)))
                current_url = target
                html_redirects += 1
                continue
            return {
                "status": "failed",
                "reason": "html_without_public_pdf_redirect",
                "http_status": status,
                "content_type": content_type,
                "url": redact_url(current_url),
                "transient": False,
            }

        part_path = destination.with_suffix(".pdf.part")
        part_path.parent.mkdir(parents=True, exist_ok=True)
        if part_path.exists():
            part_path.unlink()
        digest = hashlib.sha256()
        total = 0
        try:
            with part_path.open("wb") as handle:
                for chunk in chain((first,), iterator):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > config.pdf_download.max_pdf_size_bytes:
                        raise ValueError("download_exceeds_size_limit")
                    digest.update(chunk)
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
        except Exception as exc:
            response.close()
            if part_path.exists():
                part_path.unlink()
            return {
                "status": "failed",
                "reason": str(exc),
                "http_status": status,
                "url": redact_url(current_url),
                "transient": isinstance(exc, OSError),
            }
        finally:
            response.close()

        try:
            verified = verify_pdf_file(
                part_path,
                min_bytes=config.pdf_download.min_pdf_size_bytes,
                max_bytes=config.pdf_download.max_pdf_size_bytes,
                expected_size=total,
                expected_sha256=digest.hexdigest(),
            )
        except ValueError as exc:
            part_path.unlink(missing_ok=True)
            return {
                "status": "failed",
                "reason": "pdf_verification_failed",
                "error": str(exc),
                "http_status": status,
                "content_type": content_type,
                "url": redact_url(current_url),
                "transient": False,
            }
        part_path.replace(destination)
        return {
            "status": "success",
            "http_status": status,
            "content_type": content_type,
            "url": redact_url(candidate.url),
            "final_url": redact_url(current_url),
            "redirect_chain": redirect_chain,
            "source_type": candidate.source_type,
            "source_host": str(urlparse(current_url).hostname or "").casefold(),
            "transport_type": (
                "open_ended_range" if open_ended_range else "standard"
            ),
            "range_fallback_trigger_status": range_fallback_trigger_status,
            **verified,
        }


def _download_target(
    target: PdfTarget,
    config: PipelineConfig,
    global_limiter: _RateLimiter,
    host_limiter: _HostRateLimiter,
) -> dict[str, Any]:
    validate_pdf_store(config, require_writable=True)
    destination = _safe_file_path(config, pdf_relative_path(target.pmid))
    destination.with_suffix(".pdf.part").unlink(missing_ok=True)
    attempts = []
    session = requests.Session()
    try:
        for candidate in target.candidates:
            for attempt_number in range(1, config.pdf_download.retries + 2):
                result = _download_candidate(
                    session,
                    candidate,
                    destination,
                    config,
                    global_limiter,
                    host_limiter,
                )
                attempts.append(
                    {
                        **result,
                        "attempt_number": attempt_number,
                        "candidate_source_type": candidate.source_type,
                    }
                )
                if result["status"] == "success":
                    file_row = {
                        "publication_id": target.publication_id,
                        "pmid": target.pmid,
                        "store_id": config.pdf_download.store_id,
                        "relative_path": pdf_relative_path(target.pmid),
                        "sha256": result["sha256"],
                        "size_bytes": result["size_bytes"],
                        "page_count": result["page_count"],
                        "media_type": "application/pdf",
                        "source_type": result["source_type"],
                        "source_host": result["source_host"],
                        "transport_type": result["transport_type"],
                        "openalex_id": target.openalex_id,
                        "verification_status": "verified",
                    }
                    return {
                        "publication_id": target.publication_id,
                        "pmid": target.pmid,
                        "success": True,
                        "file": file_row,
                        "attempts": attempts,
                    }
                if not result.get("transient"):
                    break
                if attempt_number <= config.pdf_download.retries:
                    time.sleep(min(2 ** (attempt_number - 1), 8))
    finally:
        session.close()
    return {
        "publication_id": target.publication_id,
        "pmid": target.pmid,
        "success": False,
        "attempts": attempts,
    }


def _append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _recover_or_verify_existing(
    config: PipelineConfig,
    target: PdfTarget,
    existing_row: dict[str, Any] | None,
) -> dict[str, Any] | None:
    relative_path = (
        str(existing_row["relative_path"])
        if existing_row is not None
        else pdf_relative_path(target.pmid)
    )
    path = _safe_file_path(config, relative_path)
    if not path.exists():
        return None
    try:
        verified = verify_pdf_file(
            path,
            min_bytes=config.pdf_download.min_pdf_size_bytes,
            max_bytes=config.pdf_download.max_pdf_size_bytes,
            expected_size=(int(existing_row["size_bytes"]) if existing_row else None),
            expected_sha256=(str(existing_row["sha256"]) if existing_row else None),
        )
    except ValueError:
        return None
    if existing_row:
        return {
            **existing_row,
            "transport_type": existing_row.get("transport_type") or "standard",
        }
    return {
        "publication_id": target.publication_id,
        "pmid": target.pmid,
        "store_id": config.pdf_download.store_id,
        "relative_path": relative_path,
        "sha256": verified["sha256"],
        "size_bytes": verified["size_bytes"],
        "page_count": verified["page_count"],
        "media_type": "application/pdf",
        "source_type": "recovered_existing",
        "source_host": None,
        "transport_type": "recovered_existing",
        "openalex_id": target.openalex_id,
        "verification_status": "verified",
    }


def download_public_pdfs(
    config: PipelineConfig,
    *,
    limit: int = 0,
    sample_seed: str = "thesis-v1",
    resume: bool = True,
) -> dict[str, Any]:
    if limit < 0:
        raise ValueError("PDF download limit must be non-negative")
    print("PDF download: validating store and building target list...", flush=True)
    validate_pdf_store(config, require_writable=True)
    all_targets = build_public_pdf_targets(config)
    print(
        f"PDF download: loaded {len(all_targets)} public PDF targets; scanning resume state...",
        flush=True,
    )
    all_target_ids = {target.publication_id for target in all_targets}
    targets = _deterministic_sample(all_targets, limit, sample_seed)
    manifest_path = publication_file_manifest_path(config)
    existing_rows = (
        load_publication_file_manifest(config, allow_stale_files=True)
        if manifest_path.exists()
        else []
    )
    files_by_id = {
        str(row["publication_id"]): row
        for row in existing_rows
        if str(row["publication_id"]) in all_target_ids
    }
    status_path = download_status_path(config)
    statuses_by_id = {
        str(row["publication_id"]): row
        for row in load_download_status(config)
        if str(row["publication_id"]) in all_target_ids
    }
    pending: list[PdfTarget] = []
    skipped = 0
    recovered = 0
    for target in targets:
        existing = files_by_id.get(target.publication_id)
        if resume:
            row = _recover_or_verify_existing(config, target, existing)
            if row is not None:
                files_by_id[target.publication_id] = row
                statuses_by_id[target.publication_id] = {
                    "publication_id": target.publication_id,
                    "pmid": target.pmid,
                    "status": "downloaded",
                    "relative_path": row["relative_path"],
                }
                skipped += 1
                recovered += existing is None
                continue
            files_by_id.pop(target.publication_id, None)
            destination = _safe_file_path(config, pdf_relative_path(target.pmid))
            destination.unlink(missing_ok=True)
        else:
            files_by_id.pop(target.publication_id, None)
        pending.append(target)

    print(
        "PDF download: "
        f"target={len(targets)} pending={len(pending)} "
        f"already_verified={skipped} workers={config.pdf_download.workers}",
        flush=True,
    )

    free = shutil.disk_usage(config.paths.pdf_store_dir).free
    estimated = len(pending) * config.pdf_download.estimated_pdf_size_bytes
    required = estimated + config.pdf_download.reserve_free_space_bytes
    if free < required:
        raise RuntimeError(
            f"Insufficient PDF store space: need approximately {required} bytes, "
            f"have {free}"
        )

    global_limiter = _RateLimiter(config.pdf_download.requests_per_second)
    host_limiter = _HostRateLimiter(
        config.pdf_download.per_host_requests_per_second
    )
    attempts_path = config.paths.pdf_store_dir / ATTEMPTS_NAME
    successes = 0
    failures = 0
    completed_since_checkpoint = 0
    failure_reasons: Counter[str] = Counter()
    success_sources: Counter[str] = Counter()
    success_hosts: Counter[str] = Counter()
    success_transports: Counter[str] = Counter()
    latest_results: deque[dict[str, Any]] = deque(maxlen=20)

    with ThreadPoolExecutor(max_workers=config.pdf_download.workers) as executor:
        future_to_target = {
            executor.submit(
                _download_target,
                target,
                config,
                global_limiter,
                host_limiter,
            ): target
            for target in pending
        }
        for future in as_completed(future_to_target):
            target = future_to_target[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "publication_id": target.publication_id,
                    "pmid": target.pmid,
                    "success": False,
                    "attempts": [
                        {
                            "status": "failed",
                            "reason": "worker_exception",
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "transient": False,
                        }
                    ],
                }
            _append_jsonl(attempts_path, [result])
            latest_results.append(result)
            if result.get("success"):
                row = result["file"]
                files_by_id[str(row["publication_id"])] = row
                statuses_by_id[str(row["publication_id"])] = {
                    "publication_id": result["publication_id"],
                    "pmid": result["pmid"],
                    "status": "downloaded",
                    "relative_path": row["relative_path"],
                    "attempts": result.get("attempts") or [],
                }
                successes += 1
                success_sources[str(row["source_type"])] += 1
                success_hosts[str(row.get("source_host") or "unknown")] += 1
                success_transports[str(row.get("transport_type") or "unknown")] += 1
            else:
                statuses_by_id[str(result["publication_id"])] = {
                    "publication_id": result["publication_id"],
                    "pmid": result["pmid"],
                    "status": "unavailable",
                    "attempts": result.get("attempts") or [],
                }
                failures += 1
                last_attempt = (result.get("attempts") or [{}])[-1]
                failure_reasons[str(last_attempt.get("reason") or "unknown")] += 1
            completed_since_checkpoint += 1
            completed = skipped + successes + failures
            if result.get("success"):
                outcome = "verified"
                detail = str(result.get("file", {}).get("source_host") or "unknown")
            else:
                outcome = "failed"
                detail = str(
                    (result.get("attempts") or [{}])[-1].get("reason") or "unknown"
                )
            print(
                "PDF download item: "
                f"{completed}/{len(targets)} {result['publication_id']} "
                f"{outcome} ({detail})",
                flush=True,
            )
            if completed % CHECKPOINT_INTERVAL == 0 or completed == len(targets):
                print(
                    "PDF download progress: "
                    f"{completed}/{len(targets)} ({completed / len(targets):.1%}) "
                    f"verified_this_run={successes} failed_this_run={failures} "
                    f"verified_total={len(files_by_id)}",
                    flush=True,
                )
            if completed_since_checkpoint >= CHECKPOINT_INTERVAL:
                write_jsonl(
                    manifest_path,
                    sorted(files_by_id.values(), key=lambda row: row["publication_id"]),
                )
                write_jsonl(
                    status_path,
                    sorted(
                        statuses_by_id.values(),
                        key=lambda row: row["publication_id"],
                    ),
                )
                validate_pdf_store(config, require_writable=True)
                if shutil.disk_usage(config.paths.pdf_store_dir).free < (
                    config.pdf_download.reserve_free_space_bytes
                ):
                    raise RuntimeError("PDF store dropped below its reserved free space")
                completed_since_checkpoint = 0

    rows = sorted(files_by_id.values(), key=lambda row: row["publication_id"])
    write_jsonl(manifest_path, rows)
    write_jsonl(
        status_path,
        sorted(statuses_by_id.values(), key=lambda row: row["publication_id"]),
    )
    store_state = summarize_pdf_store_state(
        config,
        target_publication_ids=all_target_ids,
        file_rows=rows,
    )
    summary = {
        "policy": "public_urls_only",
        "openalex_content_host_excluded": OPENALEX_CONTENT_HOST,
        **store_state,
        "selected_publication_count": len(targets),
        "pending_at_start": len(pending),
        "skipped_verified": skipped,
        "recovered_existing": recovered,
        "successful_this_run": successes,
        "failed_this_run": failures,
        "verified_manifest_publication_count": len(rows),
        "success_this_run_by_source_type": dict(sorted(success_sources.items())),
        "success_this_run_by_host": dict(sorted(success_hosts.items())),
        "success_this_run_by_transport_type": dict(
            sorted(success_transports.items())
        ),
        "failure_this_run_by_reason": dict(sorted(failure_reasons.items())),
        "sample_seed": sample_seed if limit else None,
        "limit": limit,
        "store_id": config.pdf_download.store_id,
        "manifest_path": str(manifest_path),
        "recent_results": [
            {
                "publication_id": result.get("publication_id"),
                "success": bool(result.get("success")),
            }
            for result in latest_results
        ],
    }
    print(
        "PDF download complete: "
        f"verified_total={len(rows)} successful_this_run={successes} "
        f"failed_this_run={failures}",
        flush=True,
    )
    write_json(config.paths.pdf_store_dir / SUMMARY_NAME, summary)
    return summary
