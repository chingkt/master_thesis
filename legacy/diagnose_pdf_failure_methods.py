from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator


PDF_PREFIX_BYTES = 8192


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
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


def is_pdf_bytes(payload: bytes) -> bool:
    return b"%PDF-" in payload[:2048]


def quote_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            urllib.parse.quote(parsed.path, safe="/%:"),
            urllib.parse.quote(parsed.query, safe="=&%:/?+;,"),
            parsed.fragment,
        )
    )


def browser_headers(range_request: bool) -> dict[str, str]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/pdf,application/octet-stream,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Connection": "close",
    }
    if range_request:
        headers["Range"] = f"bytes=0-{PDF_PREFIX_BYTES - 1}"
    return headers


def current_headers(range_request: bool) -> dict[str, str]:
    headers = {
        "User-Agent": "master_thesis_openalex_pdf_downloader/1.0",
        "Accept": "application/pdf,application/octet-stream,*/*;q=0.8",
    }
    if range_request:
        headers["Range"] = f"bytes=0-{PDF_PREFIX_BYTES - 1}"
    return headers


def probe_url(url: str, headers: dict[str, str], timeout: int) -> dict[str, Any]:
    request = urllib.request.Request(url, headers=headers)
    started_at = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read(PDF_PREFIX_BYTES)
            return {
                "ok": is_pdf_bytes(payload),
                "http_status": response.status,
                "content_type": response.headers.get("Content-Type"),
                "final_url": response.geturl(),
                "bytes_read": len(payload),
                "elapsed_seconds": round(time.monotonic() - started_at, 3),
                "looks_like_pdf": is_pdf_bytes(payload),
                "prefix_text": payload[:120].decode("utf-8", errors="replace"),
            }
    except urllib.error.HTTPError as exc:
        body = exc.read(300).decode("utf-8", errors="replace")
        return {
            "ok": False,
            "http_status": exc.code,
            "final_url": getattr(exc, "url", url),
            "error_type": "HTTPError",
            "error": body,
            "elapsed_seconds": round(time.monotonic() - started_at, 3),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "elapsed_seconds": round(time.monotonic() - started_at, 3),
        }


def classify_failure(record: dict[str, Any]) -> str:
    attempt = record.get("attempts", [{}])[-1]
    error = str(attempt.get("error") or "")
    final_url = str(attempt.get("final_url") or "")
    error_type = str(attempt.get("error_type") or "")
    status = attempt.get("http_status")
    if status == 403 and "Just a moment" in error:
        return "cloudflare_403"
    if "cookieAbsent" in final_url:
        return "cookie_absent"
    if "cookies_not_supported" in final_url:
        return "cookies_not_supported"
    if error_type == "InvalidURL":
        return "invalid_url"
    if status == 404:
        return "not_found_404"
    if status in {200, 202, 206} and "does not look like a PDF" in error:
        return f"not_pdf_http_{status}"
    if error_type in {"TimeoutError", "URLError", "ConnectionResetError", "RemoteDisconnected"}:
        return "network_error"
    return "other"


def sample_failures(path: Path, per_class: int) -> dict[str, list[dict[str, Any]]]:
    samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in read_jsonl(path):
        if record.get("success"):
            continue
        bucket = classify_failure(record)
        if len(samples[bucket]) < per_class:
            samples[bucket].append(record)
    return samples


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Probe failed public PDF URLs with alternative safe request methods.",
    )
    parser.add_argument(
        "--attempts",
        type=Path,
        default=Path(".cache/openalex_pdf_public_url_probe/download_attempts_by_pmid.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".cache/openalex_pdf_public_url_probe/failure_method_diagnostics.json"),
    )
    parser.add_argument("--per-class", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=20)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    samples = sample_failures(args.attempts, args.per_class)
    methods = [
        ("current_range", lambda url: (url, current_headers(True))),
        ("current_no_range", lambda url: (url, current_headers(False))),
        ("browser_range", lambda url: (url, browser_headers(True))),
        ("browser_no_range", lambda url: (url, browser_headers(False))),
        ("encoded_browser_range", lambda url: (quote_url(url), browser_headers(True))),
    ]

    results = []
    for bucket, records in sorted(samples.items()):
        for record in records:
            original_attempt = record.get("attempts", [{}])[-1]
            url = str(original_attempt.get("url") or "")
            method_results = {}
            for method_name, make_request in methods:
                request_url, headers = make_request(url)
                method_results[method_name] = probe_url(request_url, headers, args.timeout)
            results.append(
                {
                    "bucket": bucket,
                    "pmid": record.get("pmid"),
                    "doi": record.get("doi"),
                    "original": {
                        "url": url,
                        "final_url": original_attempt.get("final_url"),
                        "http_status": original_attempt.get("http_status"),
                        "error_type": original_attempt.get("error_type"),
                        "error": original_attempt.get("error"),
                    },
                    "methods": method_results,
                }
            )

    summary = defaultdict(int)
    for row in results:
        for method_name, result in row["methods"].items():
            if result.get("ok"):
                summary[method_name] += 1

    write_json(
        args.output,
        {
            "created_at_epoch": int(time.time()),
            "attempts": str(args.attempts),
            "per_class": args.per_class,
            "success_by_method": dict(sorted(summary.items())),
            "results": results,
        },
    )
    print(f"wrote={args.output}")
    print(json.dumps(dict(sorted(summary.items())), sort_keys=True))


if __name__ == "__main__":
    main()
