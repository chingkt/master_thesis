from __future__ import annotations

import argparse
import concurrent.futures
import email.utils
import hashlib
import html
import http.cookiejar
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator


OPENALEX_CONTENT_HOST = "content.openalex.org"
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)


def load_env_file(path: Path) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return

    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc


def write_jsonl(path: Path, records: Iterable[dict[str, Any]], mode: str = "w") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode, encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


class RateLimiter:
    def __init__(self, requests_per_second: float) -> None:
        if requests_per_second <= 0:
            raise ValueError("requests_per_second must be positive")
        self.interval_seconds = 1.0 / requests_per_second
        self.last_request_at = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            sleep_for = self.interval_seconds - (now - self.last_request_at)
            if sleep_for > 0:
                time.sleep(sleep_for)
            self.last_request_at = time.monotonic()


class HostRateLimiter:
    def __init__(self, requests_per_second: float) -> None:
        if requests_per_second < 0:
            raise ValueError("requests_per_second must be non-negative")
        self.interval_seconds = 0.0 if requests_per_second == 0 else 1.0 / requests_per_second
        self.last_request_by_host: dict[str, float] = {}
        self.locks_by_host: dict[str, threading.Lock] = {}
        self.registry_lock = threading.Lock()

    def wait(self, url: str) -> None:
        if self.interval_seconds <= 0:
            return

        host = urllib.parse.urlparse(url).netloc.lower()
        if not host:
            return

        with self.registry_lock:
            lock = self.locks_by_host.setdefault(host, threading.Lock())

        with lock:
            now = time.monotonic()
            last_request_at = self.last_request_by_host.get(host, 0.0)
            sleep_for = self.interval_seconds - (now - last_request_at)
            if sleep_for > 0:
                time.sleep(sleep_for)
            self.last_request_by_host[host] = time.monotonic()


def unique_nonempty(values: Iterable[str | None]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def is_openalex_content_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    return parsed.netloc.lower() == OPENALEX_CONTENT_HOST


def add_openalex_api_key(url: str, api_key: str | None) -> tuple[str, bool]:
    if not is_openalex_content_url(url) or not api_key:
        return url, False

    parsed = urllib.parse.urlparse(url)
    query_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    if any(key == "api_key" for key, _ in query_pairs):
        return url, False

    query_pairs.append(("api_key", api_key))
    return urllib.parse.urlunparse(
        parsed._replace(query=urllib.parse.urlencode(query_pairs))
    ), True


def redact_api_key(url: str | None) -> str | None:
    if not url:
        return url

    parsed = urllib.parse.urlparse(url)
    query_pairs = []
    for key, value in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True):
        lower_key = key.lower()
        is_sensitive = (
            lower_key == "api_key"
            or lower_key.startswith("x-amz-")
            or "signature" in lower_key
            or "credential" in lower_key
            or "token" in lower_key
        )
        query_pairs.append((key, "REDACTED" if is_sensitive else value))

    return urllib.parse.urlunparse(
        parsed._replace(query=urllib.parse.urlencode(query_pairs))
    )


def pdf_path_for_record(pdf_dir: Path, pmid: str, flat: bool) -> Path:
    if flat:
        return pdf_dir / f"{pmid}.pdf"
    shard = pmid[-2:].rjust(2, "0")
    return pdf_dir / shard / f"{pmid}.pdf"


def looks_like_pdf_url(url: str | None) -> bool:
    if not url:
        return False
    lowered = url.lower()
    parsed = urllib.parse.urlparse(url)
    path = parsed.path.lower()
    return path.endswith(".pdf") or "/pdf" in path or ".pdf/" in path or "pdf" in lowered


def quote_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url.strip())
    if not parsed.scheme or not parsed.netloc:
        return url.strip()
    return urllib.parse.urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            urllib.parse.quote(parsed.path, safe="/%:@!$&'()*+,;="),
            urllib.parse.quote(parsed.query, safe="=&%:/?+;,()'"),
            parsed.fragment,
        )
    )


def looks_like_html_content_type(content_type: str | None) -> bool:
    return bool(content_type and "html" in content_type.lower())


def decode_html(payload: bytes) -> str:
    return payload.decode("utf-8", errors="replace")


def extract_attr_value(tag: str, attr_name: str) -> str | None:
    pattern = rf"\b{re.escape(attr_name)}\s*=\s*(?P<quote>['\"])(?P<value>.*?)(?P=quote)"
    match = re.search(pattern, tag, flags=re.IGNORECASE | re.DOTALL)
    if match:
        return html.unescape(match.group("value")).strip()

    pattern = rf"\b{re.escape(attr_name)}\s*=\s*(?P<value>[^\s>]+)"
    match = re.search(pattern, tag, flags=re.IGNORECASE | re.DOTALL)
    if match:
        return html.unescape(match.group("value")).strip().strip("'\"")

    return None


def extract_html_follow_urls(html_text: str, base_url: str) -> list[str]:
    targets: list[str] = []

    for match in re.finditer(r"<meta\b[^>]*>", html_text, flags=re.IGNORECASE | re.DOTALL):
        tag = match.group(0)
        http_equiv = extract_attr_value(tag, "http-equiv")
        if not http_equiv or http_equiv.lower() != "refresh":
            continue
        content = extract_attr_value(tag, "content")
        if not content:
            continue
        url_match = re.search(r"url\s*=\s*(?P<target>.+)$", content, flags=re.IGNORECASE)
        if not url_match:
            continue
        target = url_match.group("target").strip().strip("'\"")
        if target:
            targets.append(urllib.parse.urljoin(base_url, target))

    attr_pattern = re.compile(
        r"\b(?:href|src)\s*=\s*(?P<quote>['\"])(?P<url>.*?)(?P=quote)",
        flags=re.IGNORECASE | re.DOTALL,
    )
    for match in attr_pattern.finditer(html_text):
        target = html.unescape(match.group("url")).strip()
        if target and looks_like_pdf_url(target):
            targets.append(urllib.parse.urljoin(base_url, target))

    seen: set[str] = set()
    deduplicated = []
    for target in targets:
        if target in seen:
            continue
        seen.add(target)
        deduplicated.append(target)
    return deduplicated


def request_headers(
    user_agent: str,
    probe_only: bool,
    probe_bytes: int,
    browser_like_headers: bool,
) -> dict[str, str]:
    headers = {
        "User-Agent": BROWSER_USER_AGENT if browser_like_headers else user_agent,
        "Accept": "application/pdf,application/octet-stream,*/*;q=0.8",
    }
    if browser_like_headers:
        headers.update(
            {
                "Accept-Language": "en-US,en;q=0.9",
                "Connection": "close",
            }
        )
    if probe_only:
        headers["Range"] = f"bytes=0-{probe_bytes - 1}"
    return headers


def candidate_urls(
    record: dict[str, Any],
    include_oa_landing_urls: bool,
    public_urls_only: bool,
) -> list[dict[str, str]]:
    content_urls = record.get("content_urls") if isinstance(record.get("content_urls"), dict) else {}
    candidates = []
    if not public_urls_only:
        candidates.extend(
            [
                ("openalex_content_pdf", record.get("content_pdf_url")),
                ("openalex_content_pdf", content_urls.get("pdf")),
            ]
        )

    candidates.extend(
        [
            ("best_oa_pdf_url", record.get("best_oa_pdf_url")),
            ("primary_pdf_url", record.get("primary_pdf_url")),
        ]
    )
    content_url = str(record.get("content_url") or "")
    if not public_urls_only and looks_like_pdf_url(content_url):
        candidates.append(("openalex_content_pdf", content_url))

    candidates.extend(("pdf_urls", url) for url in record.get("pdf_urls", []) if url)
    candidates.extend(("location_pdf_urls", url) for url in record.get("location_pdf_urls", []) if url)

    if include_oa_landing_urls:
        oa_url = str(record.get("oa_url") or "")
        if looks_like_pdf_url(oa_url):
            candidates.append(("oa_url_pdf_like", oa_url))

    result = []
    for url_type, url in candidates:
        text = str(url or "").strip()
        if not text:
            continue
        if public_urls_only and is_openalex_content_url(text):
            continue
        result.append({"url_type": url_type, "url": text})

    seen: set[str] = set()
    deduplicated = []
    for candidate in result:
        url = candidate["url"]
        if url in seen:
            continue
        seen.add(url)
        deduplicated.append(candidate)
    return deduplicated


def is_pdf_bytes(first_chunk: bytes) -> bool:
    return b"%PDF-" in first_chunk[:2048]


def looks_like_pdf_content_type(content_type: str | None) -> bool:
    return bool(content_type and "pdf" in content_type.lower())


def parse_retry_after_seconds(value: str | None) -> int | None:
    if not value:
        return None

    text = value.strip()
    if text.isdigit():
        return max(0, int(text))

    try:
        retry_at = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None

    return max(0, int(retry_at.timestamp() - time.time()))


def latest_failed_http_status(record: dict[str, Any] | None) -> int | None:
    if not record:
        return None
    for attempt in reversed(record.get("attempts", [])):
        if attempt.get("status") == "failed":
            status = attempt.get("http_status")
            return int(status) if isinstance(status, int) else None
    return None


def download_pdf(
    url: str,
    destination: Path,
    api_key: str | None,
    timeout_seconds: int,
    max_bytes: int,
    min_bytes: int,
    probe_only: bool,
    probe_bytes: int,
    user_agent: str,
    browser_like_headers: bool,
    follow_html_redirects: bool,
    html_redirect_limit: int,
    rate_limiter: RateLimiter,
    host_rate_limiter: HostRateLimiter,
) -> dict[str, Any]:
    temp_path = destination.with_suffix(".pdf.tmp")
    if not probe_only:
        temp_path.parent.mkdir(parents=True, exist_ok=True)

    request_url, added_api_key = add_openalex_api_key(quote_url(url), api_key)
    cookie_jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookie_jar))
    html_redirect_chain: list[str] = []
    html_redirects_followed = 0
    final_url = request_url
    status_code: int | None = None
    content_type: str | None = None

    while True:
        headers = request_headers(
            user_agent,
            probe_only,
            probe_bytes,
            browser_like_headers,
        )
        request = urllib.request.Request(request_url, headers=headers)
        sha256 = hashlib.sha256()
        total_bytes = 0
        first_chunk = b""
        probe_payload = b""

        host_rate_limiter.wait(request_url)
        rate_limiter.wait()
        try:
            with opener.open(request, timeout=timeout_seconds) as response:
                status_code = response.status
                final_url = response.geturl()
                content_type = response.headers.get("Content-Type")

                if probe_only:
                    while total_bytes < probe_bytes:
                        chunk = response.read(min(1024 * 32, probe_bytes - total_bytes))
                        if not chunk:
                            break
                        if not first_chunk:
                            first_chunk = chunk
                        total_bytes += len(chunk)
                        probe_payload += chunk
                        sha256.update(chunk)
                else:
                    with temp_path.open("wb") as handle:
                        while True:
                            chunk = response.read(1024 * 128)
                            if not chunk:
                                break
                            if not first_chunk:
                                first_chunk = chunk
                            total_bytes += len(chunk)
                            if total_bytes > max_bytes:
                                raise RuntimeError(f"download exceeded max_bytes={max_bytes}")
                            sha256.update(chunk)
                            handle.write(chunk)

            if (
                probe_only
                and follow_html_redirects
                and html_redirects_followed < html_redirect_limit
                and not is_pdf_bytes(first_chunk)
                and looks_like_html_content_type(content_type)
            ):
                html_targets = extract_html_follow_urls(decode_html(probe_payload), final_url)
                next_url = None
                for target in html_targets:
                    if target not in html_redirect_chain:
                        next_url = target
                        break
                if next_url:
                    html_redirects_followed += 1
                    html_redirect_chain.append(redact_api_key(next_url) or next_url)
                    request_url = quote_url(next_url)
                    continue

            if not probe_only and total_bytes < min_bytes:
                raise RuntimeError(f"download too small: {total_bytes} bytes")
            if not is_pdf_bytes(first_chunk) and not looks_like_pdf_content_type(content_type):
                raise RuntimeError(f"response does not look like a PDF: content_type={content_type}")

            if not probe_only:
                temp_path.replace(destination)
            return {
                "status": "success",
                "probe_only": probe_only,
                "url": redact_api_key(url),
                "final_url": redact_api_key(final_url),
                "added_openalex_api_key": added_api_key,
                "http_status": status_code,
                "content_type": content_type,
                "bytes": None if probe_only else total_bytes,
                "bytes_read": total_bytes,
                "sha256": sha256.hexdigest(),
                "verified_by": "pdf_signature"
                if is_pdf_bytes(first_chunk)
                else "content_type",
                "html_redirects_followed": html_redirects_followed,
                "html_redirect_chain": html_redirect_chain,
            }
        except urllib.error.HTTPError as exc:
            if temp_path.exists():
                temp_path.unlink()
            body = exc.read(500).decode("utf-8", errors="replace")
            retry_after_seconds = parse_retry_after_seconds(exc.headers.get("Retry-After"))
            return {
                "status": "failed",
                "probe_only": probe_only,
                "url": redact_api_key(url),
                "final_url": redact_api_key(getattr(exc, "url", None)),
                "added_openalex_api_key": added_api_key,
                "http_status": exc.code,
                "error_type": "HTTPError",
                "error": body or str(exc),
                "retry_after_seconds": retry_after_seconds,
                "html_redirects_followed": html_redirects_followed,
                "html_redirect_chain": html_redirect_chain,
            }
        except Exception as exc:
            if temp_path.exists():
                temp_path.unlink()
            return {
                "status": "failed",
                "probe_only": probe_only,
                "url": redact_api_key(url),
                "final_url": redact_api_key(final_url),
                "added_openalex_api_key": added_api_key,
                "http_status": status_code,
                "content_type": content_type,
                "bytes": total_bytes,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "html_redirects_followed": html_redirects_followed,
                "html_redirect_chain": html_redirect_chain,
            }


def previous_successes(attempts_path: Path) -> dict[str, dict[str, Any]]:
    successes: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(attempts_path):
        pmid = str(record.get("pmid") or "").strip()
        if not pmid:
            continue
        if record.get("success"):
            successes[pmid] = record
    return successes


def previous_latest_attempts(attempts_path: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(attempts_path):
        pmid = str(record.get("pmid") or "").strip()
        if pmid:
            latest[pmid] = record
    return latest


def previous_pdf_exists(record: dict[str, Any] | None, expected_path: Path) -> bool:
    if expected_path.exists():
        return True
    if not record:
        return False
    pdf_path = record.get("pdf_path")
    return bool(pdf_path and Path(str(pdf_path)).exists())


def build_pdf_mapping(attempts_path: Path, mapping_path: Path) -> int:
    latest_by_pmid: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(attempts_path):
        pmid = str(record.get("pmid") or "").strip()
        if pmid:
            latest_by_pmid[pmid] = record

    mapping_records = []
    for pmid, record in sorted(latest_by_pmid.items()):
        if not record.get("success"):
            continue
        pdf_path = Path(str(record["pdf_path"])) if record.get("pdf_path") else None
        mapping_records.append(
            {
                "pmid": pmid,
                "openalex_id": record.get("openalex_id"),
                "doi": record.get("doi"),
                "pdf_path": str(pdf_path) if record.get("pdf_path") else None,
                "pdf_exists": bool(pdf_path and pdf_path.exists()),
                "pdf_stored": bool(record.get("pdf_path")),
                "bytes": record.get("bytes"),
                "bytes_read": record.get("bytes_read"),
                "sha256": record.get("sha256"),
                "probe_sha256": record.get("probe_sha256"),
                "verified_by": record.get("verified_by"),
                "successful_url_type": record.get("successful_url_type"),
                "successful_url": record.get("successful_url"),
                "downloaded_at_epoch": record.get("downloaded_at_epoch"),
            }
        )

    write_jsonl(mapping_path, mapping_records)
    return len(mapping_records)


def attempt_record_download(
    record: dict[str, Any],
    candidates: list[dict[str, str]],
    pdf_dir: Path,
    flat: bool,
    api_key: str | None,
    args: argparse.Namespace,
    rate_limiter: RateLimiter,
    host_rate_limiter: HostRateLimiter,
) -> dict[str, Any]:
    pmid = str(record.get("pmid") or "").strip()
    destination = pdf_path_for_record(pdf_dir, pmid, flat)
    attempts = []

    for candidate in candidates:
        for attempt_number in range(1, args.retries + 2):
            result = download_pdf(
                candidate["url"],
                destination,
                api_key,
                args.timeout_seconds,
                args.max_bytes,
                args.min_bytes,
                args.probe_only,
                args.probe_bytes,
                args.user_agent,
                args.browser_like_headers,
                args.follow_html_redirects,
                args.html_redirect_limit,
                rate_limiter,
                host_rate_limiter,
            )
            result["url_type"] = candidate["url_type"]
            result["attempt_number"] = attempt_number
            attempts.append(result)
            if result["status"] == "success":
                return {
                    "pmid": pmid,
                    "openalex_id": record.get("openalex_id"),
                    "doi": record.get("doi"),
                    "success": True,
                    "skipped": False,
                    "probe_only": args.probe_only,
                    "pdf_path": None if args.probe_only else str(destination),
                    "successful_url_type": candidate["url_type"],
                    "successful_url": result["url"],
                    "bytes": result.get("bytes"),
                    "bytes_read": result.get("bytes_read"),
                    "sha256": None if args.probe_only else result.get("sha256"),
                    "probe_sha256": result.get("sha256") if args.probe_only else None,
                    "verified_by": result.get("verified_by"),
                    "attempts": attempts,
                    "candidate_count": len(candidates),
                    "downloaded_at_epoch": int(time.time()),
                }

            retry_after_seconds = result.get("retry_after_seconds")
            if (
                result.get("http_status") == 429
                and attempt_number <= args.retries
                and args.retry_after_429_seconds > 0
            ):
                sleep_for = max(
                    int(retry_after_seconds or 0),
                    args.retry_after_429_seconds,
                )
                time.sleep(sleep_for)

            if result.get("http_status") in {401, 403, 404, 410}:
                break

    return {
        "pmid": pmid,
        "openalex_id": record.get("openalex_id"),
        "doi": record.get("doi"),
        "success": False,
        "skipped": False,
        "probe_only": args.probe_only,
        "pdf_path": None,
        "attempts": attempts,
        "candidate_count": len(candidates),
        "downloaded_at_epoch": int(time.time()),
    }


def build_summary(
    attempts_path: Path,
    selected_records: int,
    records_with_candidates: int,
    records_skipped_existing: int,
    records_skipped_previous_failed: int,
    records_skipped_no_candidates: int,
    records_skipped_non_oa: int,
    mapping_path: Path,
    mapping_records: int,
    flat: bool,
    output_dir: Path,
    pdf_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    latest_by_pmid: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(attempts_path):
        pmid = str(record.get("pmid") or "").strip()
        if pmid:
            latest_by_pmid[pmid] = record

    latest_records = list(latest_by_pmid.values())
    successes = [record for record in latest_records if record.get("success")]
    failures = [
        record
        for record in latest_records
        if not record.get("success") and not record.get("skipped")
    ]
    skipped = [record for record in latest_records if record.get("skipped")]

    success_by_url_type = Counter(
        str(record.get("successful_url_type"))
        for record in successes
        if record.get("successful_url_type")
    )
    failure_by_error_type = Counter()
    failure_by_http_status = Counter()
    for record in failures:
        for attempt in record.get("attempts", []):
            if attempt.get("status") != "failed":
                continue
            if attempt.get("error_type"):
                failure_by_error_type[str(attempt["error_type"])] += 1
            if attempt.get("http_status") is not None:
                failure_by_http_status[str(attempt["http_status"])] += 1

    return {
        "created_at_epoch": int(time.time()),
        "paths": {
            "input": str(args.input),
            "output_dir": str(output_dir),
            "pdf_dir": str(pdf_dir),
            "download_attempts": str(attempts_path),
            "pdf_file_mapping": str(mapping_path),
            "summary": str(output_dir / "summary.json"),
        },
        "run_config": {
            "limit_records": args.limit_records,
            "limit_downloads": args.limit_downloads,
            "public_urls_only": args.public_urls_only,
            "only_open_access": args.only_open_access,
            "include_oa_landing_urls": args.include_oa_landing_urls,
            "requests_per_second": args.requests_per_second,
            "per_host_requests_per_second": args.per_host_requests_per_second,
            "workers": args.workers,
            "retries": args.retries,
            "retry_after_429_seconds": args.retry_after_429_seconds,
            "retry_failed_http_status": args.retry_failed_http_status,
            "timeout_seconds": args.timeout_seconds,
            "probe_only": args.probe_only,
            "probe_bytes": args.probe_bytes,
            "max_bytes": args.max_bytes,
            "min_bytes": args.min_bytes,
            "browser_like_headers": args.browser_like_headers,
            "follow_html_redirects": args.follow_html_redirects,
            "html_redirect_limit": args.html_redirect_limit,
            "flat": flat,
            "shard_by_pmid_suffix": args.shard_by_pmid_suffix,
            "pmids": args.pmid,
        },
        "counts": {
            "selected_records": selected_records,
            "records_with_candidates": records_with_candidates,
            "records_skipped_existing": records_skipped_existing,
            "records_skipped_previous_failed": records_skipped_previous_failed,
            "records_skipped_no_candidates": records_skipped_no_candidates,
            "records_skipped_non_oa": records_skipped_non_oa,
            "records_written_in_attempts_file": len(latest_records),
            "records_written_in_mapping_file": mapping_records,
            "records_successful_latest": len(successes),
            "records_failed_latest": len(failures),
            "records_skipped_latest": len(skipped),
            "bytes_downloaded_latest_successes": sum(int(record.get("bytes") or 0) for record in successes),
            "bytes_read_latest_successes": sum(int(record.get("bytes_read") or 0) for record in successes),
        },
        "success_by_url_type": dict(sorted(success_by_url_type.items())),
        "failure_by_error_type": dict(sorted(failure_by_error_type.items())),
        "failure_by_http_status": dict(sorted(failure_by_http_status.items())),
        "examples": {
            "failures": [
                {
                    "pmid": record.get("pmid"),
                    "openalex_id": record.get("openalex_id"),
                    "last_error": record.get("attempts", [{}])[-1].get("error")
                    if record.get("attempts")
                    else None,
                }
                for record in failures[:10]
            ]
        },
        "schema_notes": {
            "url_order": (
                "By default, the downloader tries OpenAlex content PDF first, then best_oa_pdf_url, "
                "primary_pdf_url, remaining pdf_urls, remaining location_pdf_urls, and "
                "optionally PDF-looking oa_url values. With --public-urls-only, it skips "
                "content.openalex.org URLs and starts with best_oa_pdf_url."
            ),
            "openalex_content_pdf": (
                "content.openalex.org URLs are requested with OPENALEX_API_KEY appended, "
                "but the key is redacted from JSONL outputs."
            ),
            "probe_only": (
                "With --probe-only, no PDF file is written. The script uses a ranged GET, "
                "reads only a prefix, and marks the URL successful if the response looks like a PDF."
            ),
            "follow_html_redirects": (
                "With --follow-html-redirects, probe mode can follow small HTML meta-refresh "
                "pages or obvious PDF links before deciding that a candidate is not a PDF."
            ),
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download PDFs from OpenAlex OA/PDF metadata, trying easiest URLs first.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(".cache/openalex_oa_status/openalex_works_by_pmid.jsonl"),
        help="OpenAlex metadata JSONL produced by fetch_openalex_oa_status.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".cache/openalex_pdf_downloads"),
        help="Directory for PDF downloads, attempts JSONL, and summary.",
    )
    parser.add_argument(
        "--limit-records",
        type=int,
        default=0,
        help="Number of metadata records to read. Default 0 means all records currently present.",
    )
    parser.add_argument(
        "--limit-downloads",
        type=int,
        default=0,
        help="Number of eligible PDF records to attempt this run. Default 0 means no attempt limit.",
    )
    parser.add_argument(
        "--requests-per-second",
        type=float,
        default=0.5,
        help="Client-side throttle for PDF HTTP requests.",
    )
    parser.add_argument(
        "--per-host-requests-per-second",
        type=float,
        default=0.0,
        help="Optional throttle per target host. Default 0 disables host-specific throttling.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent PDF probe/download workers. The request rate limit remains global.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=1,
        help="Retries per URL after the first failed attempt.",
    )
    parser.add_argument(
        "--retry-after-429-seconds",
        type=int,
        default=0,
        help="Minimum sleep before retrying the same URL after HTTP 429. Used only when --retries > 0.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=90,
        help="Timeout for each PDF request.",
    )
    parser.add_argument(
        "--probe-only",
        action="store_true",
        help="Verify PDF availability without saving files by reading only a small response prefix.",
    )
    parser.add_argument(
        "--probe-bytes",
        type=int,
        default=65536,
        help="Maximum bytes to read per candidate URL in --probe-only mode.",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=100 * 1024 * 1024,
        help="Maximum accepted PDF size in bytes.",
    )
    parser.add_argument(
        "--min-bytes",
        type=int,
        default=1024,
        help="Minimum accepted PDF size in bytes.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENALEX_API_KEY"),
        help="OpenAlex API key for content.openalex.org PDF downloads. Defaults to OPENALEX_API_KEY.",
    )
    parser.add_argument(
        "--user-agent",
        default="master_thesis_openalex_pdf_downloader/1.0",
        help="User-Agent for PDF HTTP requests.",
    )
    parser.add_argument(
        "--browser-like-headers",
        action="store_true",
        help="Use a Chrome-like User-Agent plus browser-ish request headers.",
    )
    parser.add_argument(
        "--follow-html-redirects",
        action="store_true",
        help="In --probe-only mode, follow small HTML meta-refresh pages or obvious PDF links.",
    )
    parser.add_argument(
        "--html-redirect-limit",
        type=int,
        default=3,
        help="Maximum HTML/meta-refresh hops to follow per candidate when --follow-html-redirects is enabled.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry PMIDs that have a previous failed row in the attempts JSONL.",
    )
    parser.add_argument(
        "--retry-failed-http-status",
        type=int,
        action="append",
        help=(
            "Only retry records whose latest failed attempt has this HTTP status. "
            "Can be supplied multiple times; implies --retry-failed behavior for matching rows."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Redownload even when a successful PDF already exists.",
    )
    parser.add_argument(
        "--only-open-access",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Only try records OpenAlex marks as open access. Default true.",
    )
    parser.add_argument(
        "--public-urls-only",
        "--no-api-key-urls",
        action="store_true",
        help="Skip content.openalex.org URLs and try only publisher/repository URLs that do not need an OpenAlex API key.",
    )
    parser.add_argument(
        "--include-oa-landing-urls",
        action="store_true",
        help="Also try oa_url values that look like direct PDF URLs.",
    )
    parser.add_argument(
        "--shard-by-pmid-suffix",
        action="store_true",
        help="Store PDFs under pdf_dir/<last-two-pmid-digits>/<pmid>.pdf instead of flat pdf_dir/<pmid>.pdf.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report candidate counts without downloading PDFs.",
    )
    parser.add_argument(
        "--pmid",
        action="append",
        help="Only attempt this PMID. Can be supplied multiple times.",
    )
    return parser


def main() -> None:
    load_env_file(Path(".env"))
    args = build_arg_parser().parse_args()

    if args.limit_records < 0:
        raise SystemExit("--limit-records must be >= 0")
    if args.limit_downloads < 0:
        raise SystemExit("--limit-downloads must be >= 0")
    if args.requests_per_second <= 0:
        raise SystemExit("--requests-per-second must be positive")
    if args.per_host_requests_per_second < 0:
        raise SystemExit("--per-host-requests-per-second must be >= 0")
    if args.workers <= 0:
        raise SystemExit("--workers must be positive")
    if args.retries < 0:
        raise SystemExit("--retries must be >= 0")
    if args.retry_after_429_seconds < 0:
        raise SystemExit("--retry-after-429-seconds must be >= 0")
    if args.timeout_seconds <= 0:
        raise SystemExit("--timeout-seconds must be positive")
    if args.html_redirect_limit < 0:
        raise SystemExit("--html-redirect-limit must be >= 0")
    if args.probe_bytes <= 0:
        raise SystemExit("--probe-bytes must be positive")
    if args.max_bytes <= 0 or args.min_bytes <= 0 or args.min_bytes >= args.max_bytes:
        raise SystemExit("--min-bytes and --max-bytes must be positive, with min < max")
    if not args.input.exists():
        raise SystemExit(f"Input not found: {args.input}")

    output_dir = args.output_dir
    pdf_dir = output_dir / "pdfs"
    attempts_path = output_dir / "download_attempts_by_pmid.jsonl"
    mapping_path = output_dir / "pdf_file_mapping.jsonl"
    summary_path = output_dir / "summary.json"
    flat = not args.shard_by_pmid_suffix

    previous_success_by_pmid = previous_successes(attempts_path)
    previous_latest_by_pmid = previous_latest_attempts(attempts_path)
    rate_limiter = RateLimiter(args.requests_per_second)
    host_rate_limiter = HostRateLimiter(args.per_host_requests_per_second)
    selected_pmids = {str(pmid).strip() for pmid in args.pmid or [] if str(pmid).strip()}
    retry_failed_http_statuses = set(args.retry_failed_http_status or [])

    selected_records = 0
    records_with_candidates = 0
    records_skipped_existing = 0
    records_skipped_previous_failed = 0
    records_skipped_no_candidates = 0
    records_skipped_non_oa = 0
    records_planned = 0
    records_attempted = 0
    next_progress_report = 1000
    pending_futures: set[concurrent.futures.Future[dict[str, Any]]] = set()

    def write_completed_futures(
        futures: set[concurrent.futures.Future[dict[str, Any]]],
        block: bool,
    ) -> int:
        if not futures:
            return 0
        return_when = (
            concurrent.futures.FIRST_COMPLETED
            if block
            else concurrent.futures.FIRST_COMPLETED
        )
        done, pending = concurrent.futures.wait(
            futures,
            timeout=None if block else 0,
            return_when=return_when,
        )
        futures.clear()
        futures.update(pending)
        if done:
            write_jsonl(attempts_path, (future.result() for future in done), mode="a")
        return len(done)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        for record in read_jsonl(args.input):
            pmid = str(record.get("pmid") or "").strip()
            if not pmid:
                continue
            if selected_pmids and pmid not in selected_pmids:
                continue
            if args.limit_records and selected_records >= args.limit_records:
                break

            selected_records += 1

            candidates = candidate_urls(
                record,
                args.include_oa_landing_urls,
                args.public_urls_only,
            )
            if candidates:
                records_with_candidates += 1

            if args.only_open_access and not record.get("is_oa"):
                records_skipped_non_oa += 1
                continue

            if not candidates:
                records_skipped_no_candidates += 1
                continue

            destination = pdf_path_for_record(pdf_dir, pmid, flat)
            previous_success = previous_success_by_pmid.get(pmid)
            previous_latest = previous_latest_by_pmid.get(pmid)
            previous_latest_failed_status = latest_failed_http_status(previous_latest)
            if (
                previous_success
                and (args.probe_only or previous_pdf_exists(previous_success, destination))
                and not args.overwrite
            ):
                records_skipped_existing += 1
                continue
            if (
                retry_failed_http_statuses
                and previous_latest_failed_status not in retry_failed_http_statuses
                and not args.overwrite
            ):
                records_skipped_previous_failed += 1
                continue
            if (
                previous_latest
                and not previous_latest.get("success")
                and not args.retry_failed
                and not retry_failed_http_statuses
                and not args.overwrite
            ):
                records_skipped_previous_failed += 1
                continue

            if args.limit_downloads and records_planned >= args.limit_downloads:
                break
            records_planned += 1

            if args.dry_run:
                continue

            pending_futures.add(
                executor.submit(
                    attempt_record_download,
                    record,
                    candidates,
                    pdf_dir,
                    flat,
                    None if args.public_urls_only else args.api_key,
                    args,
                    rate_limiter,
                    host_rate_limiter,
                )
            )
            if len(pending_futures) >= max(args.workers * 4, 1):
                completed = write_completed_futures(pending_futures, block=True)
                records_attempted += completed
                if records_attempted >= next_progress_report:
                    print(f"records_attempted={records_attempted}")
                    next_progress_report += 1000

        while pending_futures:
            completed = write_completed_futures(pending_futures, block=True)
            records_attempted += completed
            if records_attempted >= next_progress_report:
                print(f"records_attempted={records_attempted}")
                next_progress_report += 1000

    if args.dry_run:
        print(f"selected_records={selected_records}")
        print(f"records_with_candidates={records_with_candidates}")
        print(f"records_skipped_non_oa={records_skipped_non_oa}")
        print(f"records_skipped_no_candidates={records_skipped_no_candidates}")
        print(f"records_skipped_existing={records_skipped_existing}")
        print(f"records_skipped_previous_failed={records_skipped_previous_failed}")
        print(f"would_attempt={records_planned}")
        return

    mapping_records = build_pdf_mapping(attempts_path, mapping_path)
    summary = build_summary(
        attempts_path,
        selected_records,
        records_with_candidates,
        records_skipped_existing,
        records_skipped_previous_failed,
        records_skipped_no_candidates,
        records_skipped_non_oa,
        mapping_path,
        mapping_records,
        flat,
        output_dir,
        pdf_dir,
        args,
    )
    write_json(summary_path, summary)

    counts = summary["counts"]
    print(f"selected_records={selected_records}")
    print(f"records_attempted_this_run={records_attempted}")
    print(f"records_successful_latest={counts['records_successful_latest']}")
    print(f"records_failed_latest={counts['records_failed_latest']}")
    print(f"bytes_downloaded_latest_successes={counts['bytes_downloaded_latest_successes']}")
    print(f"wrote_attempts={attempts_path}")
    print(f"wrote_mapping={mapping_path}")
    print(f"wrote_summary={summary_path}")


if __name__ == "__main__":
    main()
