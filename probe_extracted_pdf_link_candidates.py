from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.cookiejar
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator


BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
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
        host = safe_host(url)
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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    temp_path.replace(path)


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def quote_url(url: str) -> str:
    try:
        parsed = urllib.parse.urlsplit(url.strip())
    except ValueError:
        return url.strip()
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


def safe_host(url: str | None) -> str:
    if not url:
        return ""
    try:
        return urllib.parse.urlparse(url).netloc.lower()
    except ValueError:
        return ""


def is_pdf_bytes(payload: bytes) -> bool:
    return b"%PDF-" in payload[:2048]


def looks_like_pdf_content_type(content_type: str | None) -> bool:
    return bool(content_type and "pdf" in content_type.lower())


def sha256_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def request_headers(referer: str | None, use_range: bool, probe_bytes: int) -> dict[str, str]:
    headers = {
        "User-Agent": BROWSER_USER_AGENT,
        "Accept": "application/pdf,application/octet-stream,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Connection": "close",
    }
    if referer:
        headers["Referer"] = referer
    if use_range:
        headers["Range"] = f"bytes=0-{probe_bytes - 1}"
    return headers


def load_existing_success_pmids(mapping_path: Path) -> set[str]:
    pmids: set[str] = set()
    for row in read_jsonl(mapping_path):
        pmid = str(row.get("pmid") or "").strip()
        if pmid:
            pmids.add(pmid)
    return pmids


def load_candidate_rows(path: Path) -> list[dict[str, Any]]:
    return list(read_jsonl(path))


def selected_candidates(row: dict[str, Any], confidences: set[str], max_candidates: int) -> list[dict[str, Any]]:
    selected = []
    seen: set[str] = set()
    confidence_order = {"high": 0, "medium": 1, "low": 2}
    candidates = sorted(
        row.get("candidates", []),
        key=lambda candidate: (
            confidence_order.get(str(candidate.get("confidence")), 9),
            str(candidate.get("url") or ""),
        ),
    )
    for candidate in candidates:
        confidence = str(candidate.get("confidence") or "")
        url = str(candidate.get("url") or "").strip()
        if confidence not in confidences or not url or url in seen:
            continue
        seen.add(url)
        selected.append(candidate)
        if max_candidates and len(selected) >= max_candidates:
            break
    return selected


def record_path_for_pmid(record_dir: Path, pmid: str) -> Path:
    return record_dir / f"{pmid}.json"


def processed_record_files(record_dir: Path) -> set[str]:
    if not record_dir.exists():
        return set()
    return {path.stem for path in record_dir.glob("*.json") if path.stem}


def read_record_files(record_dir: Path) -> list[dict[str, Any]]:
    if not record_dir.exists():
        return []
    records = []
    for path in sorted(record_dir.glob("*.json")):
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return records


def probe_candidate_url(
    opener: urllib.request.OpenerDirector,
    url: str,
    referer: str | None,
    args: argparse.Namespace,
    rate_limiter: RateLimiter,
    host_rate_limiter: HostRateLimiter,
    use_range: bool,
) -> dict[str, Any]:
    request_url = quote_url(url)
    started_at = time.monotonic()
    host_rate_limiter.wait(request_url)
    rate_limiter.wait()
    try:
        request = urllib.request.Request(
            request_url,
            headers=request_headers(referer, use_range, args.probe_bytes),
        )
        with opener.open(request, timeout=args.timeout_seconds) as response:
            payload = response.read(args.probe_bytes)
            content_type = response.headers.get("Content-Type")
            looks_pdf = is_pdf_bytes(payload) or looks_like_pdf_content_type(content_type)
            return {
                "status": "success" if looks_pdf else "failed",
                "url": url,
                "request_url": request_url,
                "final_url": response.geturl(),
                "host": safe_host(response.geturl()),
                "http_status": response.status,
                "content_type": content_type,
                "bytes_read": len(payload),
                "probe_sha256": sha256_hex(payload),
                "verified_by": "pdf_signature"
                if is_pdf_bytes(payload)
                else "content_type"
                if looks_like_pdf_content_type(content_type)
                else None,
                "range_request": use_range,
                "elapsed_seconds": round(time.monotonic() - started_at, 3),
                "error": None if looks_pdf else f"response does not look like a PDF: content_type={content_type}",
                "error_type": None if looks_pdf else "RuntimeError",
            }
    except urllib.error.HTTPError as exc:
        body = exc.read(500).decode("utf-8", errors="replace")
        return {
            "status": "failed",
            "url": url,
            "request_url": request_url,
            "final_url": getattr(exc, "url", request_url),
            "host": safe_host(getattr(exc, "url", request_url)),
            "http_status": exc.code,
            "error_type": "HTTPError",
            "error": body or str(exc),
            "range_request": use_range,
            "elapsed_seconds": round(time.monotonic() - started_at, 3),
        }
    except Exception as exc:
        return {
            "status": "failed",
            "url": url,
            "request_url": request_url,
            "host": safe_host(request_url),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "range_request": use_range,
            "elapsed_seconds": round(time.monotonic() - started_at, 3),
        }


def should_try_no_range(result: dict[str, Any], args: argparse.Namespace) -> bool:
    if not args.no_range_fallback or not result.get("range_request"):
        return False
    if result.get("status") == "success":
        return False
    status = result.get("http_status")
    content_type = str(result.get("content_type") or "").lower()
    return status in {400, 405, 416} or (status in {200, 206} and "html" in content_type)


def process_row(
    row: dict[str, Any],
    candidates: list[dict[str, Any]],
    args: argparse.Namespace,
    rate_limiter: RateLimiter,
    host_rate_limiter: HostRateLimiter,
) -> dict[str, Any]:
    pmid = str(row.get("pmid") or "").strip()
    source_final_url = str(row.get("source_attempt", {}).get("final_url") or "")
    cookie_jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookie_jar))
    attempts = []

    for index, candidate in enumerate(candidates, start=1):
        url = str(candidate.get("url") or "")
        result = probe_candidate_url(
            opener,
            url,
            source_final_url,
            args,
            rate_limiter,
            host_rate_limiter,
            use_range=True,
        )
        result["candidate_index"] = index
        result["candidate_confidence"] = candidate.get("confidence")
        result["candidate_source"] = candidate.get("source")
        attempts.append(result)
        if result.get("status") == "success":
            break

        if should_try_no_range(result, args):
            no_range_result = probe_candidate_url(
                opener,
                url,
                source_final_url,
                args,
                rate_limiter,
                host_rate_limiter,
                use_range=False,
            )
            no_range_result["candidate_index"] = index
            no_range_result["candidate_confidence"] = candidate.get("confidence")
            no_range_result["candidate_source"] = candidate.get("source")
            attempts.append(no_range_result)
            if no_range_result.get("status") == "success":
                break

        if result.get("http_status") in {401, 403, 404, 410, 429}:
            continue

    success_attempt = next((attempt for attempt in attempts if attempt.get("status") == "success"), None)
    return {
        "pmid": pmid,
        "doi": row.get("doi"),
        "openalex_id": row.get("openalex_id"),
        "source_final_url": source_final_url,
        "candidate_count": len(candidates),
        "success": bool(success_attempt),
        "successful_url": success_attempt.get("url") if success_attempt else None,
        "successful_final_url": success_attempt.get("final_url") if success_attempt else None,
        "successful_host": success_attempt.get("host") if success_attempt else None,
        "successful_confidence": success_attempt.get("candidate_confidence") if success_attempt else None,
        "successful_source": success_attempt.get("candidate_source") if success_attempt else None,
        "verified_by": success_attempt.get("verified_by") if success_attempt else None,
        "bytes_read": success_attempt.get("bytes_read") if success_attempt else 0,
        "probe_sha256": success_attempt.get("probe_sha256") if success_attempt else None,
        "attempts": attempts,
        "probed_at_epoch": int(time.time()),
    }


def build_outputs(rows: list[dict[str, Any]], output_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    rows = sorted(rows, key=lambda row: str(row.get("pmid") or ""))
    successes = [row for row in rows if row.get("success")]
    failures = [row for row in rows if not row.get("success")]
    failure_http_status = Counter()
    failure_error_type = Counter()
    success_host = Counter(str(row.get("successful_host")) for row in successes if row.get("successful_host"))
    success_confidence = Counter(str(row.get("successful_confidence")) for row in successes if row.get("successful_confidence"))
    success_source = Counter(str(row.get("successful_source")) for row in successes if row.get("successful_source"))
    for row in failures:
        for attempt in row.get("attempts", []):
            if attempt.get("status") == "success":
                continue
            if attempt.get("http_status") is not None:
                failure_http_status[str(attempt.get("http_status"))] += 1
            if attempt.get("error_type"):
                failure_error_type[str(attempt.get("error_type"))] += 1

    mapping_rows = [
        {
            "pmid": row.get("pmid"),
            "openalex_id": row.get("openalex_id"),
            "doi": row.get("doi"),
            "pdf_path": None,
            "pdf_exists": False,
            "pdf_stored": False,
            "bytes": None,
            "bytes_read": row.get("bytes_read"),
            "sha256": None,
            "probe_sha256": row.get("probe_sha256"),
            "verified_by": row.get("verified_by"),
            "successful_url_type": "extracted_html_candidate",
            "successful_url": row.get("successful_url"),
            "successful_final_url": row.get("successful_final_url"),
            "successful_confidence": row.get("successful_confidence"),
            "successful_source": row.get("successful_source"),
            "downloaded_at_epoch": row.get("probed_at_epoch"),
        }
        for row in successes
    ]

    summary = {
        "created_at_epoch": int(time.time()),
        "paths": {
            "input": str(args.input),
            "existing_mapping": str(args.existing_mapping),
            "output_dir": str(output_dir),
            "record_dir": str(args.record_dir),
            "probe_records_jsonl": str(args.records_jsonl),
            "verified_mapping": str(args.mapping),
            "summary": str(args.summary),
        },
        "run_config": {
            "confidence": args.confidence,
            "max_candidates_per_pmid": args.max_candidates_per_pmid,
            "requests_per_second": args.requests_per_second,
            "per_host_requests_per_second": args.per_host_requests_per_second,
            "workers": args.workers,
            "timeout_seconds": args.timeout_seconds,
            "probe_bytes": args.probe_bytes,
            "no_range_fallback": args.no_range_fallback,
            "skip_existing_mapping": args.skip_existing_mapping,
            "limit": args.limit,
        },
        "counts": {
            "records_written": len(rows),
            "records_successful": len(successes),
            "records_failed": len(failures),
            "mapping_records": len(mapping_rows),
            "bytes_read_successes": sum(int(row.get("bytes_read") or 0) for row in successes),
        },
        "success_by_host": success_host.most_common(30),
        "success_by_confidence": dict(sorted(success_confidence.items())),
        "success_by_source": success_source.most_common(30),
        "failure_by_http_status": dict(sorted(failure_http_status.items())),
        "failure_by_error_type": dict(sorted(failure_error_type.items())),
        "examples_success": [
            {
                "pmid": row.get("pmid"),
                "doi": row.get("doi"),
                "successful_url": row.get("successful_url"),
                "successful_final_url": row.get("successful_final_url"),
                "verified_by": row.get("verified_by"),
            }
            for row in successes[:10]
        ],
    }

    write_jsonl(args.records_jsonl, rows)
    write_jsonl(args.mapping, mapping_rows)
    write_json(args.summary, summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Probe PDF links extracted from HTML failure pages without storing PDFs.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(".cache/openalex_pdf_html_link_extraction/pdf_link_candidates_by_pmid.jsonl"),
    )
    parser.add_argument(
        "--existing-mapping",
        type=Path,
        default=Path(".cache/openalex_pdf_public_url_probe/pdf_file_mapping.jsonl"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".cache/openalex_pdf_candidate_probe"),
    )
    parser.add_argument("--record-dir", type=Path, default=None)
    parser.add_argument("--records-jsonl", type=Path, default=None)
    parser.add_argument("--mapping", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument(
        "--confidence",
        action="append",
        default=None,
        help="Candidate confidence to probe. Can be supplied multiple times. Default: high.",
    )
    parser.add_argument("--max-candidates-per-pmid", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--requests-per-second", type=float, default=4.0)
    parser.add_argument("--per-host-requests-per-second", type=float, default=0.5)
    parser.add_argument("--timeout-seconds", type=int, default=20)
    parser.add_argument("--probe-bytes", type=int, default=8192)
    parser.add_argument("--no-range-fallback", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-existing-mapping", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.max_candidates_per_pmid < 0:
        raise SystemExit("--max-candidates-per-pmid must be >= 0")
    if args.limit < 0:
        raise SystemExit("--limit must be >= 0")
    if args.workers <= 0:
        raise SystemExit("--workers must be positive")
    if args.requests_per_second <= 0:
        raise SystemExit("--requests-per-second must be positive")
    if args.per_host_requests_per_second < 0:
        raise SystemExit("--per-host-requests-per-second must be >= 0")
    if args.timeout_seconds <= 0:
        raise SystemExit("--timeout-seconds must be positive")
    if args.probe_bytes <= 0:
        raise SystemExit("--probe-bytes must be positive")
    if not args.input.exists():
        raise SystemExit(f"Input not found: {args.input}")

    output_dir = args.output_dir
    args.record_dir = args.record_dir or output_dir / "records"
    args.records_jsonl = args.records_jsonl or output_dir / "candidate_probe_by_pmid.jsonl"
    args.mapping = args.mapping or output_dir / "pdf_file_mapping.jsonl"
    args.summary = args.summary or output_dir / "summary.json"
    confidences = set(args.confidence or ["high"])

    existing_pmids = (
        load_existing_success_pmids(args.existing_mapping)
        if args.skip_existing_mapping and args.existing_mapping.exists()
        else set()
    )
    processed_pmids = set() if args.overwrite else processed_record_files(args.record_dir)

    selected: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    skipped_existing = 0
    skipped_no_candidates = 0
    for row in load_candidate_rows(args.input):
        pmid = str(row.get("pmid") or "").strip()
        if not pmid:
            continue
        if pmid in existing_pmids:
            skipped_existing += 1
            continue
        candidates = selected_candidates(row, confidences, args.max_candidates_per_pmid)
        if not candidates:
            skipped_no_candidates += 1
            continue
        selected.append((row, candidates))
        if args.limit and len(selected) >= args.limit:
            break

    pending = [
        (row, candidates)
        for row, candidates in selected
        if str(row.get("pmid") or "").strip() not in processed_pmids
    ]

    if args.dry_run:
        print(f"input_records={sum(1 for _ in read_jsonl(args.input))}")
        print(f"selected_records={len(selected)}")
        print(f"already_processed={len(processed_pmids)}")
        print(f"would_probe={len(pending)}")
        print(f"skipped_existing_mapping={skipped_existing}")
        print(f"skipped_no_selected_candidates={skipped_no_candidates}")
        print(f"confidence={sorted(confidences)}")
        return

    rate_limiter = RateLimiter(args.requests_per_second)
    host_rate_limiter = HostRateLimiter(args.per_host_requests_per_second)
    futures: set[concurrent.futures.Future[dict[str, Any]]] = set()
    probed = 0
    next_progress_report = 250

    def write_completed(block: bool) -> int:
        nonlocal futures
        if not futures:
            return 0
        done, remaining = concurrent.futures.wait(
            futures,
            timeout=None if block else 0,
            return_when=concurrent.futures.FIRST_COMPLETED,
        )
        futures = remaining
        for future in done:
            result = future.result()
            pmid = str(result.get("pmid") or "").strip()
            if pmid:
                write_json_atomic(record_path_for_pmid(args.record_dir, pmid), result)
        return len(done)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        for row, candidates in pending:
            futures.add(
                executor.submit(
                    process_row,
                    row,
                    candidates,
                    args,
                    rate_limiter,
                    host_rate_limiter,
                )
            )
            if len(futures) >= args.workers * 4:
                probed += write_completed(block=True)
                if probed >= next_progress_report:
                    print(f"records_probed={probed}", flush=True)
                    next_progress_report += 250

        while futures:
            probed += write_completed(block=True)
            if probed >= next_progress_report:
                print(f"records_probed={probed}", flush=True)
                next_progress_report += 250

    rows = read_record_files(args.record_dir)
    summary = build_outputs(rows, output_dir, args)
    counts = summary["counts"]
    print(f"selected_records={len(selected)}")
    print(f"records_probed_this_run={probed}")
    print(f"records_written={counts['records_written']}")
    print(f"records_successful={counts['records_successful']}")
    print(f"records_failed={counts['records_failed']}")
    print(f"wrote_records_jsonl={args.records_jsonl}")
    print(f"wrote_mapping={args.mapping}")
    print(f"wrote_summary={args.summary}")


if __name__ == "__main__":
    main()
