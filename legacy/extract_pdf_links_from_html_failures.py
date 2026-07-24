from __future__ import annotations

import argparse
import concurrent.futures
import html
import http.cookiejar
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable, Iterator


BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

PDF_HINT_RE = re.compile(
    r"(?:^|[/_.?=&-])(?:pdf|epdf|pdfdirect|downloadpdf|runpdfhandler|article-pdf|"
    r"full\.pdf|viewcontent\.cgi|download)(?:$|[/_.?=&-])",
    flags=re.IGNORECASE,
)
ABSOLUTE_URL_RE = re.compile(r"https?://[^\s\"'<>\\)]+", flags=re.IGNORECASE)
QUOTED_PDFISH_RE = re.compile(
    r"(?P<quote>['\"])(?P<url>[^'\"]*(?:pdf|epdf|pdfdirect|downloadpdf|"
    r"runpdfhandler|article-pdf|viewcontent\.cgi|download)[^'\"]*)(?P=quote)",
    flags=re.IGNORECASE,
)
SKIP_EXTENSIONS = {
    ".css",
    ".js",
    ".mjs",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
    ".ico",
    ".woff",
    ".woff2",
    ".ttf",
    ".eot",
}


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


class PdfCandidateParser(HTMLParser):
    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.candidates: list[dict[str, str]] = []
        self.current_link: dict[str, str] | None = None
        self.current_link_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {name.lower(): value or "" for name, value in attrs}
        lower_tag = tag.lower()

        if lower_tag == "a":
            self.current_link = attr_map
            self.current_link_text = []

        for attr_name, raw_value in attr_map.items():
            if not raw_value:
                continue
            source = f"{lower_tag}.{attr_name}"
            if lower_tag == "meta":
                meta_name = (attr_map.get("name") or attr_map.get("property") or "").lower()
                if meta_name:
                    source = f"meta.{meta_name}"
            if attr_name in {
                "href",
                "src",
                "data",
                "content",
                "data-url",
                "data-pdf-url",
                "data-download-url",
                "data-fulltext-url",
                "data-file",
            }:
                for candidate_url in candidate_urls_from_text(raw_value, self.base_url):
                    self.candidates.append(
                        {
                            "url": candidate_url,
                            "source": source,
                            "text": "",
                        }
                    )

    def handle_data(self, data: str) -> None:
        if self.current_link is not None:
            self.current_link_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() != "a" or self.current_link is None:
            return
        link_text = " ".join(" ".join(self.current_link_text).split())[:240]
        href = self.current_link.get("href") or ""
        if href:
            text_hint = "pdf" in link_text.lower() or "download" in link_text.lower()
            if text_hint or is_pdfish_url(href):
                for candidate_url in candidate_urls_from_text(href, self.base_url):
                    self.candidates.append(
                        {
                            "url": candidate_url,
                            "source": "a.href_text_hint",
                            "text": link_text,
                        }
                    )
        self.current_link = None
        self.current_link_text = []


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


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    temp_path.replace(path)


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


def clean_candidate_url(value: str) -> str:
    text = html.unescape(value.strip())
    text = text.replace("\\/", "/")
    text = text.strip(" \t\r\n\"'<>),;")
    return text


def is_probably_asset(url: str) -> bool:
    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        return True
    path = parsed.path.lower()
    return any(path.endswith(extension) for extension in SKIP_EXTENSIONS)


def is_pdfish_url(url: str) -> bool:
    if not url:
        return False
    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        return False
    if parsed.scheme and parsed.scheme not in {"http", "https"}:
        return False
    combined = f"{parsed.path}?{parsed.query}".lower()
    if parsed.path.lower().endswith(".pdf"):
        return True
    return bool(PDF_HINT_RE.search(combined))


def candidate_urls_from_text(value: str, base_url: str) -> list[str]:
    text = clean_candidate_url(value)
    if not text:
        return []

    raw_candidates: list[str] = []
    if ABSOLUTE_URL_RE.search(text):
        raw_candidates.extend(match.group(0) for match in ABSOLUTE_URL_RE.finditer(text))
    else:
        raw_candidates.append(text)

    result = []
    for candidate in raw_candidates:
        candidate = clean_candidate_url(candidate)
        if not candidate or candidate.startswith(("mailto:", "javascript:", "#")):
            continue
        try:
            normalized = urllib.parse.urljoin(base_url, candidate)
        except ValueError:
            continue
        if not is_pdfish_url(normalized) or is_probably_asset(normalized):
            continue
        result.append(quote_url(normalized))

    return deduplicate(result)


def deduplicate(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def latest_attempts(path: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(path):
        pmid = str(record.get("pmid") or "").strip()
        if pmid:
            latest[pmid] = record
    return latest


def last_attempt(record: dict[str, Any]) -> dict[str, Any]:
    attempts = record.get("attempts") or []
    return attempts[-1] if attempts else {}


def select_html_200_failures(records: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    for record in records.values():
        if record.get("success") or record.get("skipped"):
            continue
        attempt = last_attempt(record)
        content_type = str(attempt.get("content_type") or "").lower()
        if attempt.get("http_status") == 200 and "html" in content_type:
            selected.append(record)
    return sorted(selected, key=lambda row: str(row.get("pmid") or ""))


def request_headers() -> dict[str, str]:
    return {
        "User-Agent": BROWSER_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Connection": "close",
    }


def fetch_html(
    url: str,
    timeout_seconds: int,
    max_html_bytes: int,
    rate_limiter: RateLimiter,
    host_rate_limiter: HostRateLimiter,
) -> dict[str, Any]:
    request_url = quote_url(url)
    cookie_jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookie_jar))
    started_at = time.monotonic()

    host_rate_limiter.wait(request_url)
    rate_limiter.wait()
    try:
        request = urllib.request.Request(request_url, headers=request_headers())
        with opener.open(request, timeout=timeout_seconds) as response:
            payload = response.read(max_html_bytes + 1)
            truncated = len(payload) > max_html_bytes
            if truncated:
                payload = payload[:max_html_bytes]
            return {
                "status": "success",
                "requested_url": request_url,
                "final_url": response.geturl(),
                "http_status": response.status,
                "content_type": response.headers.get("Content-Type"),
                "bytes_read": len(payload),
                "truncated": truncated,
                "elapsed_seconds": round(time.monotonic() - started_at, 3),
                "html": payload.decode("utf-8", errors="replace"),
            }
    except urllib.error.HTTPError as exc:
        body = exc.read(500).decode("utf-8", errors="replace")
        return {
            "status": "failed",
            "requested_url": request_url,
            "final_url": getattr(exc, "url", request_url),
            "http_status": exc.code,
            "error_type": "HTTPError",
            "error": body or str(exc),
            "elapsed_seconds": round(time.monotonic() - started_at, 3),
        }
    except Exception as exc:
        return {
            "status": "failed",
            "requested_url": request_url,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "elapsed_seconds": round(time.monotonic() - started_at, 3),
        }


def classify_candidate(url: str, source: str) -> str:
    parsed = urllib.parse.urlparse(url)
    path = parsed.path.lower()
    text = f"{path}?{parsed.query}".lower()
    if source.startswith("meta.citation_pdf_url"):
        return "high"
    if path.endswith(".pdf"):
        return "high"
    if any(token in text for token in ("pdfdirect", "downloadpdf", "runpdfhandler", "article-pdf", "epdf")):
        return "medium"
    if "viewcontent.cgi" in text or "download" in text:
        return "medium"
    return "low"


def extract_candidates(html_text: str, base_url: str) -> list[dict[str, str]]:
    parser = PdfCandidateParser(base_url)
    try:
        parser.feed(html_text)
    except Exception:
        pass

    candidates = list(parser.candidates)
    for match in ABSOLUTE_URL_RE.finditer(html_text):
        for candidate_url in candidate_urls_from_text(match.group(0), base_url):
            candidates.append({"url": candidate_url, "source": "regex.absolute_url", "text": ""})
    for match in QUOTED_PDFISH_RE.finditer(html_text):
        for candidate_url in candidate_urls_from_text(match.group("url"), base_url):
            candidates.append({"url": candidate_url, "source": "regex.quoted_pdfish", "text": ""})

    deduplicated: dict[str, dict[str, str]] = {}
    for candidate in candidates:
        url = candidate["url"]
        existing = deduplicated.get(url)
        confidence = classify_candidate(url, candidate.get("source", ""))
        candidate = {
            "url": url,
            "host": safe_host(url),
            "source": candidate.get("source", ""),
            "text": candidate.get("text", ""),
            "confidence": confidence,
        }
        if not existing:
            deduplicated[url] = candidate
            continue
        if confidence == "high" and existing.get("confidence") != "high":
            deduplicated[url] = candidate

    confidence_order = {"high": 0, "medium": 1, "low": 2}
    return sorted(
        deduplicated.values(),
        key=lambda item: (confidence_order.get(item["confidence"], 9), item["url"]),
    )


def safe_host(url: str) -> str:
    try:
        return urllib.parse.urlparse(url).netloc.lower()
    except ValueError:
        return ""


def process_record(
    record: dict[str, Any],
    args: argparse.Namespace,
    rate_limiter: RateLimiter,
    host_rate_limiter: HostRateLimiter,
) -> dict[str, Any]:
    attempt = last_attempt(record)
    source_url = str(attempt.get("final_url") or attempt.get("url") or "").strip()
    fetch_result = fetch_html(
        source_url,
        args.timeout_seconds,
        args.max_html_bytes,
        rate_limiter,
        host_rate_limiter,
    )

    candidates: list[dict[str, str]] = []
    if fetch_result.get("status") == "success":
        candidates = extract_candidates(
            str(fetch_result.pop("html")),
            str(fetch_result.get("final_url") or source_url),
        )

    return {
        "pmid": str(record.get("pmid") or ""),
        "doi": record.get("doi"),
        "openalex_id": record.get("openalex_id"),
        "source_attempt": {
            "url": attempt.get("url"),
            "final_url": attempt.get("final_url"),
            "http_status": attempt.get("http_status"),
            "content_type": attempt.get("content_type"),
            "error_type": attempt.get("error_type"),
            "error": attempt.get("error"),
        },
        "fetch": fetch_result,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "extracted_at_epoch": int(time.time()),
    }


def previous_processed(path: Path) -> set[str]:
    processed: set[str] = set()
    for record in read_jsonl(path):
        pmid = str(record.get("pmid") or "").strip()
        if pmid:
            processed.add(pmid)
    return processed


def record_path_for_pmid(record_dir: Path, pmid: str) -> Path:
    return record_dir / f"{pmid}.json"


def processed_record_files(record_dir: Path) -> set[str]:
    if not record_dir.exists():
        return set()
    return {path.stem for path in record_dir.glob("*.json") if path.stem}


def read_record_files(record_dir: Path) -> list[dict[str, Any]]:
    records = []
    if not record_dir.exists():
        return records
    for path in sorted(record_dir.glob("*.json")):
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return records


def build_summary(rows: list[dict[str, Any]], selected_records: int, output_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    fetch_status = Counter(str(row.get("fetch", {}).get("status")) for row in rows)
    fetch_http_status = Counter(
        str(row.get("fetch", {}).get("http_status"))
        for row in rows
        if row.get("fetch", {}).get("http_status") is not None
    )
    fetch_error_type = Counter(
        str(row.get("fetch", {}).get("error_type"))
        for row in rows
        if row.get("fetch", {}).get("error_type")
    )
    records_with_candidates = [row for row in rows if row.get("candidate_count", 0) > 0]
    all_candidates = [
        candidate
        for row in rows
        for candidate in row.get("candidates", [])
    ]
    unique_candidate_urls = {candidate.get("url") for candidate in all_candidates if candidate.get("url")}
    candidate_confidence = Counter(candidate.get("confidence") for candidate in all_candidates)
    candidate_source = Counter(candidate.get("source") for candidate in all_candidates)
    candidate_host = Counter(candidate.get("host") for candidate in all_candidates)

    summary = {
        "created_at_epoch": int(time.time()),
        "paths": {
            "attempts": str(args.attempts),
            "output_dir": str(output_dir),
            "record_dir": str(args.record_dir),
            "records_jsonl": str(args.records_jsonl),
            "records_json": str(args.records_json),
            "summary": str(args.summary),
        },
        "run_config": {
            "limit": args.limit,
            "requests_per_second": args.requests_per_second,
            "per_host_requests_per_second": args.per_host_requests_per_second,
            "workers": args.workers,
            "timeout_seconds": args.timeout_seconds,
            "max_html_bytes": args.max_html_bytes,
        },
        "counts": {
            "selected_html_200_failures": selected_records,
            "records_written": len(rows),
            "records_with_candidates": len(records_with_candidates),
            "records_without_candidates": len(rows) - len(records_with_candidates),
            "total_candidate_occurrences": len(all_candidates),
            "unique_candidate_urls": len(unique_candidate_urls),
        },
        "fetch_status": dict(sorted(fetch_status.items())),
        "fetch_http_status": dict(sorted(fetch_http_status.items())),
        "fetch_error_type": dict(sorted(fetch_error_type.items())),
        "candidate_confidence": dict(sorted(candidate_confidence.items())),
        "top_candidate_sources": candidate_source.most_common(30),
        "top_candidate_hosts": candidate_host.most_common(30),
        "examples_with_candidates": [
            {
                "pmid": row.get("pmid"),
                "doi": row.get("doi"),
                "source_final_url": row.get("source_attempt", {}).get("final_url"),
                "candidate_count": row.get("candidate_count"),
                "candidates": row.get("candidates", [])[:5],
            }
            for row in records_with_candidates[:10]
        ],
    }

    write_json(args.summary, summary)
    write_json(args.records_json, {"summary": summary, "records": rows})
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch HTML failures and extract potential PDF links.",
    )
    parser.add_argument(
        "--attempts",
        type=Path,
        default=Path(".cache/openalex_pdf_public_url_probe/download_attempts_by_pmid.jsonl"),
        help="Downloader attempts JSONL.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".cache/openalex_pdf_html_link_extraction"),
    )
    parser.add_argument(
        "--records-jsonl",
        type=Path,
        default=None,
        help="Output JSONL path. Defaults under --output-dir.",
    )
    parser.add_argument(
        "--record-dir",
        type=Path,
        default=None,
        help="Directory for per-PMID result JSON files. Defaults under --output-dir.",
    )
    parser.add_argument(
        "--records-json",
        type=Path,
        default=None,
        help="Output JSON path containing summary and records. Defaults under --output-dir.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="Summary JSON path. Defaults under --output-dir.",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--requests-per-second", type=float, default=4.0)
    parser.add_argument("--per-host-requests-per-second", type=float, default=0.5)
    parser.add_argument("--timeout-seconds", type=int, default=20)
    parser.add_argument("--max-html-bytes", type=int, default=2 * 1024 * 1024)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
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
    if args.max_html_bytes <= 0:
        raise SystemExit("--max-html-bytes must be positive")
    if not args.attempts.exists():
        raise SystemExit(f"Attempts file not found: {args.attempts}")

    output_dir = args.output_dir
    args.records_jsonl = args.records_jsonl or output_dir / "pdf_link_candidates_by_pmid.jsonl"
    args.record_dir = args.record_dir or output_dir / "records"
    args.records_json = args.records_json or output_dir / "pdf_link_candidates.json"
    args.summary = args.summary or output_dir / "summary.json"

    latest = latest_attempts(args.attempts)
    selected = select_html_200_failures(latest)
    selected_count = len(selected)
    if args.limit:
        selected = selected[: args.limit]

    processed = set() if args.overwrite else processed_record_files(args.record_dir)
    pending = [record for record in selected if str(record.get("pmid") or "") not in processed]

    if args.dry_run:
        print(f"selected_html_200_failures={selected_count}")
        print(f"selected_after_limit={len(selected)}")
        print(f"already_processed={len(processed)}")
        print(f"would_fetch={len(pending)}")
        return

    rate_limiter = RateLimiter(args.requests_per_second)
    host_rate_limiter = HostRateLimiter(args.per_host_requests_per_second)
    futures: set[concurrent.futures.Future[dict[str, Any]]] = set()
    fetched = 0
    next_progress_report = 500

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
            if not pmid:
                continue
            write_json_atomic(record_path_for_pmid(args.record_dir, pmid), result)
        return len(done)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        for record in pending:
            futures.add(
                executor.submit(
                    process_record,
                    record,
                    args,
                    rate_limiter,
                    host_rate_limiter,
                )
            )
            if len(futures) >= args.workers * 4:
                fetched += write_completed(block=True)
                if fetched >= next_progress_report:
                    print(f"records_fetched={fetched}", flush=True)
                    next_progress_report += 500

        while futures:
            fetched += write_completed(block=True)
            if fetched >= next_progress_report:
                print(f"records_fetched={fetched}", flush=True)
                next_progress_report += 500

    rows = read_record_files(args.record_dir)
    write_jsonl(args.records_jsonl, rows, mode="w")
    summary = build_summary(rows, selected_count, output_dir, args)
    counts = summary["counts"]
    print(f"selected_html_200_failures={selected_count}")
    print(f"records_fetched_this_run={fetched}")
    print(f"records_written={counts['records_written']}")
    print(f"records_with_candidates={counts['records_with_candidates']}")
    print(f"unique_candidate_urls={counts['unique_candidate_urls']}")
    print(f"wrote_records_jsonl={args.records_jsonl}")
    print(f"wrote_records_json={args.records_json}")
    print(f"wrote_summary={args.summary}")


if __name__ == "__main__":
    main()
