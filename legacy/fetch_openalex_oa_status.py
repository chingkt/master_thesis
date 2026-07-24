from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator


OPENALEX_WORKS_URL = "https://api.openalex.org/works"


class FatalOpenAlexRequestError(RuntimeError):
    pass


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


def load_pmid_index(path: Path, limit_records: int | None) -> dict[str, dict[str, Any]]:
    pmid_index: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(path):
        pmid = normalize_pmid(record.get("pmid"))
        if not pmid:
            continue
        if limit_records is not None and len(pmid_index) >= limit_records:
            break
        pmid_index[pmid] = record
    return pmid_index


def completed_pmids(path: Path, retry_errors: bool) -> set[str]:
    done: set[str] = set()
    for record in read_jsonl(path):
        pmid = normalize_pmid(record.get("pmid"))
        if not pmid:
            continue
        if retry_errors and record.get("fetch_error"):
            continue
        done.add(pmid)
    return done


def batched(values: list[str], size: int) -> Iterator[list[str]]:
    for index in range(0, len(values), size):
        yield values[index : index + size]


class RateLimiter:
    def __init__(self, requests_per_second: float) -> None:
        if requests_per_second <= 0:
            raise ValueError("requests_per_second must be positive")
        self.interval_seconds = 1.0 / requests_per_second
        self.last_request_at = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        sleep_for = self.interval_seconds - (now - self.last_request_at)
        if sleep_for > 0:
            time.sleep(sleep_for)
        self.last_request_at = time.monotonic()


def normalize_pmid(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    matches = re.findall(r"\d+", text)
    return matches[-1] if matches else None


def request_openalex_json(
    params: dict[str, str],
    tool: str,
    rate_limiter: RateLimiter,
    retries: int,
) -> dict[str, Any]:
    url = f"{OPENALEX_WORKS_URL}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": f"{tool}/1.0"})
    last_error: Exception | None = None

    for attempt in range(retries + 1):
        rate_limiter.wait()
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in {400, 401, 403}:
                error_body = exc.read().decode("utf-8", errors="replace")[:1000]
                raise FatalOpenAlexRequestError(
                    f"OpenAlex rejected the request with HTTP {exc.code}: {error_body}"
                ) from exc
            retryable = not isinstance(exc, urllib.error.HTTPError) or exc.code in {
                408,
                429,
                500,
                502,
                503,
                504,
            }
            if attempt >= retries or not retryable:
                break
            time.sleep(min(60, 2**attempt))

    raise RuntimeError(f"OpenAlex request failed: {last_error}") from last_error


def location_pdf_url(location: dict[str, Any] | None) -> str | None:
    if not isinstance(location, dict):
        return None
    pdf_url = location.get("pdf_url")
    if not pdf_url:
        return None
    return str(pdf_url)


def unique_nonempty(values: Iterable[str | None]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def normalize_content_urls(value: Any) -> tuple[dict[str, str], str | None]:
    if isinstance(value, dict):
        content_urls = {
            str(key): str(url)
            for key, url in value.items()
            if url
        }
        content_url = content_urls.get("pdf") or next(iter(content_urls.values()), None)
        return content_urls, content_url

    if isinstance(value, list):
        urls = [str(url) for url in value if url]
        content_urls = {f"url_{index}": url for index, url in enumerate(urls, start=1)}
        return content_urls, urls[0] if urls else None

    if value:
        url = str(value)
        return {"url_1": url}, url

    return {}, None


def extract_pdf_urls(work: dict[str, Any]) -> dict[str, Any]:
    best_oa_pdf_url = location_pdf_url(work.get("best_oa_location"))
    primary_pdf_url = location_pdf_url(work.get("primary_location"))
    location_pdf_urls = unique_nonempty(
        location_pdf_url(location)
        for location in work.get("locations", [])
        if isinstance(location, dict)
    )
    all_pdf_urls = unique_nonempty([best_oa_pdf_url, primary_pdf_url, *location_pdf_urls])

    has_content = work.get("has_content") if isinstance(work.get("has_content"), dict) else {}
    has_openalex_content_pdf = bool(has_content.get("pdf"))

    return {
        "best_oa_pdf_url": best_oa_pdf_url,
        "primary_pdf_url": primary_pdf_url,
        "location_pdf_urls": location_pdf_urls,
        "pdf_urls": all_pdf_urls,
        "has_any_pdf_url": bool(all_pdf_urls),
        "has_openalex_content_pdf": has_openalex_content_pdf,
        "has_pdf_available": bool(all_pdf_urls) or has_openalex_content_pdf,
    }


def summarize_work(
    pmid: str,
    work: dict[str, Any] | None,
    occurrence_count: int,
    fetched_at_epoch: int,
    fetch_error: str | None = None,
) -> dict[str, Any]:
    if fetch_error:
        return {
            "pmid": pmid,
            "occurrence_count": occurrence_count,
            "fetched_at_epoch": fetched_at_epoch,
            "matched": False,
            "is_oa": False,
            "oa_status": None,
            "oa_url": None,
            "has_any_pdf_url": False,
            "has_openalex_content_pdf": False,
            "has_pdf_available": False,
            "pdf_urls": [],
            "best_oa_pdf_url": None,
            "primary_pdf_url": None,
            "location_pdf_urls": [],
            "content_urls": {},
            "content_url": None,
            "content_pdf_url": None,
            "has_pdf_url_filter_match": False,
            "matches_oa_content_pdf_filter": False,
            "matches_oa_pdf_url_filter": False,
            "fetch_error": fetch_error,
        }

    if work is None:
        return {
            "pmid": pmid,
            "occurrence_count": occurrence_count,
            "fetched_at_epoch": fetched_at_epoch,
            "matched": False,
            "is_oa": False,
            "oa_status": None,
            "oa_url": None,
            "has_any_pdf_url": False,
            "has_openalex_content_pdf": False,
            "has_pdf_available": False,
            "pdf_urls": [],
            "best_oa_pdf_url": None,
            "primary_pdf_url": None,
            "location_pdf_urls": [],
            "content_urls": {},
            "content_url": None,
            "content_pdf_url": None,
            "has_pdf_url_filter_match": False,
            "matches_oa_content_pdf_filter": False,
            "matches_oa_pdf_url_filter": False,
        }

    open_access = work.get("open_access") if isinstance(work.get("open_access"), dict) else {}
    pdf_fields = extract_pdf_urls(work)
    ids = work.get("ids") if isinstance(work.get("ids"), dict) else {}
    content_urls, content_url = normalize_content_urls(work.get("content_urls"))

    return {
        "pmid": pmid,
        "occurrence_count": occurrence_count,
        "fetched_at_epoch": fetched_at_epoch,
        "matched": True,
        "openalex_id": work.get("id"),
        "doi": work.get("doi") or ids.get("doi"),
        "title": work.get("display_name") or work.get("title"),
        "publication_year": work.get("publication_year"),
        "type": work.get("type"),
        "is_oa": bool(open_access.get("is_oa")),
        "oa_status": open_access.get("oa_status"),
        "oa_url": open_access.get("oa_url"),
        "content_urls": content_urls,
        "content_url": content_url,
        "content_pdf_url": content_urls.get("pdf"),
        "locations_count": work.get("locations_count"),
        "has_pdf_url_filter_match": False,
        "matches_oa_content_pdf_filter": False,
        "matches_oa_pdf_url_filter": False,
        **pdf_fields,
    }


def filter_string(pmids: list[str], extra_filters: list[str] | None = None) -> str:
    filters = [f"pmid:{'|'.join(pmids)}"]
    if extra_filters:
        filters.extend(extra_filters)
    return ",".join(filters)


def fetch_pmids_matching_filters(
    pmids: list[str],
    extra_filters: list[str],
    api_key: str,
    tool: str,
    rate_limiter: RateLimiter,
    retries: int,
) -> set[str]:
    params = {
        "filter": filter_string(pmids, extra_filters),
        "per_page": str(len(pmids)),
        "select": "id,ids",
        "api_key": api_key,
    }
    payload = request_openalex_json(params, tool, rate_limiter, retries)
    matches: set[str] = set()
    for work in payload.get("results", []):
        if not isinstance(work, dict):
            continue
        ids = work.get("ids") if isinstance(work.get("ids"), dict) else {}
        result_pmid = normalize_pmid(ids.get("pmid"))
        if result_pmid:
            matches.add(result_pmid)
    return matches


def fetch_openalex_batch(
    pmids: list[str],
    pmid_index: dict[str, dict[str, Any]],
    api_key: str,
    tool: str,
    rate_limiter: RateLimiter,
    retries: int,
    include_locations: bool,
) -> list[dict[str, Any]]:
    selected_fields = [
        "id",
        "doi",
        "ids",
        "display_name",
        "publication_year",
        "type",
        "open_access",
        "best_oa_location",
        "primary_location",
        "locations_count",
        "has_content",
        "content_urls",
    ]
    if include_locations:
        selected_fields.append("locations")

    params = {
        "filter": filter_string(pmids),
        "per_page": str(len(pmids)),
        "select": ",".join(selected_fields),
        "api_key": api_key,
    }
    payload = request_openalex_json(params, tool, rate_limiter, retries)
    has_pdf_url_pmids = fetch_pmids_matching_filters(
        pmids,
        ["has_pdf_url:true"],
        api_key,
        tool,
        rate_limiter,
        retries,
    )
    oa_content_pdf_pmids = fetch_pmids_matching_filters(
        pmids,
        ["open_access.is_oa:true", "has_content.pdf:true"],
        api_key,
        tool,
        rate_limiter,
        retries,
    )
    oa_pdf_url_pmids = fetch_pmids_matching_filters(
        pmids,
        ["open_access.is_oa:true", "has_pdf_url:true"],
        api_key,
        tool,
        rate_limiter,
        retries,
    )

    works_by_pmid: dict[str, dict[str, Any]] = {}
    duplicate_pmids: set[str] = set()
    for work in payload.get("results", []):
        if not isinstance(work, dict):
            continue
        ids = work.get("ids") if isinstance(work.get("ids"), dict) else {}
        result_pmid = normalize_pmid(ids.get("pmid"))
        if not result_pmid:
            continue
        if result_pmid in works_by_pmid:
            duplicate_pmids.add(result_pmid)
            continue
        works_by_pmid[result_pmid] = work

    fetched_at_epoch = int(time.time())
    records = []
    for pmid in pmids:
        occurrence_count = int(pmid_index[pmid].get("occurrence_count") or 0)
        record = summarize_work(pmid, works_by_pmid.get(pmid), occurrence_count, fetched_at_epoch)
        record["has_pdf_url_filter_match"] = pmid in has_pdf_url_pmids
        record["matches_oa_content_pdf_filter"] = pmid in oa_content_pdf_pmids
        record["matches_oa_pdf_url_filter"] = pmid in oa_pdf_url_pmids
        if record["has_pdf_url_filter_match"]:
            record["has_any_pdf_url"] = True
            record["has_pdf_available"] = True
        if record["matches_oa_content_pdf_filter"]:
            record["is_oa"] = True
            record["has_openalex_content_pdf"] = True
            record["has_pdf_available"] = True
        if pmid in duplicate_pmids:
            record["duplicate_openalex_results"] = True
        records.append(record)
    return records


def error_records_for_batch(
    pmids: list[str],
    pmid_index: dict[str, dict[str, Any]],
    error: Exception,
) -> list[dict[str, Any]]:
    fetched_at_epoch = int(time.time())
    return [
        summarize_work(
            pmid,
            None,
            int(pmid_index[pmid].get("occurrence_count") or 0),
            fetched_at_epoch,
            fetch_error=str(error),
        )
        for pmid in pmids
    ]


def build_summary(
    pmid_index: dict[str, dict[str, Any]],
    output_path: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    records_by_pmid = {
        str(record["pmid"]): record
        for record in read_jsonl(output_path)
        if record.get("pmid")
    }
    selected_pmids = list(pmid_index)
    selected_records = [
        records_by_pmid[pmid]
        for pmid in selected_pmids
        if pmid in records_by_pmid
    ]

    def count_records(field: str) -> int:
        return sum(1 for record in selected_records if record.get(field))

    def count_publication_rows(field: str) -> int:
        return sum(int(record.get("occurrence_count") or 0) for record in selected_records if record.get(field))

    oa_status_counts = Counter(
        str(record.get("oa_status"))
        for record in selected_records
        if record.get("oa_status")
    )
    fetch_error_examples = [
        {"pmid": record["pmid"], "fetch_error": record.get("fetch_error")}
        for record in selected_records
        if record.get("fetch_error")
    ][:10]
    unmatched_examples = [
        {"pmid": record["pmid"]}
        for record in selected_records
        if not record.get("matched") and not record.get("fetch_error")
    ][:10]

    return {
        "created_at_epoch": int(time.time()),
        "input_index": str(args.input_index),
        "output_dir": str(args.output_dir),
        "paths": {
            "openalex_works_by_pmid": str(output_path),
            "summary": str(args.output_dir / "summary.json"),
        },
        "run_config": {
            "limit_records": args.limit_records,
            "batch_size": args.batch_size,
            "requests_per_second": args.requests_per_second,
            "api_key_used": bool(args.api_key),
            "retry_errors": args.retry_errors,
            "include_locations": args.include_locations,
        },
        "unique_pmid_counts": {
            "selected": len(selected_pmids),
            "records_written_for_selected": len(selected_records),
            "matched_openalex": count_records("matched"),
            "not_matched_openalex": sum(
                1
                for record in selected_records
                if not record.get("matched") and not record.get("fetch_error")
            ),
            "fetch_errors": count_records("fetch_error"),
            "open_access": count_records("is_oa"),
            "with_any_pdf_url": count_records("has_any_pdf_url"),
            "matching_has_pdf_url_filter": count_records("has_pdf_url_filter_match"),
            "with_openalex_content_pdf": count_records("has_openalex_content_pdf"),
            "with_pdf_available": count_records("has_pdf_available"),
            "with_open_access_and_pdf_available": sum(
                1
                for record in selected_records
                if record.get("is_oa") and record.get("has_pdf_available")
            ),
            "with_open_access_and_any_pdf_url": sum(
                1
                for record in selected_records
                if record.get("is_oa") and record.get("has_any_pdf_url")
            ),
            "with_open_access_and_openalex_content_pdf": sum(
                1
                for record in selected_records
                if record.get("is_oa") and record.get("has_openalex_content_pdf")
            ),
            "matching_oa_content_pdf_filter": count_records("matches_oa_content_pdf_filter"),
            "matching_oa_pdf_url_filter": count_records("matches_oa_pdf_url_filter"),
        },
        "publication_row_counts": {
            "selected": sum(int(record.get("occurrence_count") or 0) for record in selected_records),
            "matched_openalex": count_publication_rows("matched"),
            "open_access": count_publication_rows("is_oa"),
            "with_any_pdf_url": count_publication_rows("has_any_pdf_url"),
            "matching_has_pdf_url_filter": count_publication_rows("has_pdf_url_filter_match"),
            "with_openalex_content_pdf": count_publication_rows("has_openalex_content_pdf"),
            "with_pdf_available": count_publication_rows("has_pdf_available"),
            "with_open_access_and_pdf_available": sum(
                int(record.get("occurrence_count") or 0)
                for record in selected_records
                if record.get("is_oa") and record.get("has_pdf_available")
            ),
            "with_open_access_and_any_pdf_url": sum(
                int(record.get("occurrence_count") or 0)
                for record in selected_records
                if record.get("is_oa") and record.get("has_any_pdf_url")
            ),
            "with_open_access_and_openalex_content_pdf": sum(
                int(record.get("occurrence_count") or 0)
                for record in selected_records
                if record.get("is_oa") and record.get("has_openalex_content_pdf")
            ),
            "matching_oa_content_pdf_filter": count_publication_rows("matches_oa_content_pdf_filter"),
            "matching_oa_pdf_url_filter": count_publication_rows("matches_oa_pdf_url_filter"),
        },
        "oa_status_counts": dict(sorted(oa_status_counts.items())),
        "examples": {
            "fetch_errors": fetch_error_examples,
            "not_matched_openalex": unmatched_examples,
        },
        "schema_notes": {
            "openalex_works_by_pmid": (
                "One row per selected PMID. has_pdf_available is true when OpenAlex reports "
                "at least one PDF URL via selected locations/has_pdf_url:true or has_content.pdf."
            ),
            "matches_oa_content_pdf_filter": (
                "True when the PMID is returned by the OpenAlex filter "
                "open_access.is_oa:true,has_content.pdf:true. This mirrors the OpenAlex GUI query."
            ),
            "publication_row_counts": (
                "Occurrence-weighted counts using occurrence_count from the local PMID publication index."
            ),
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check OpenAlex open-access and PDF availability for PMIDs.",
    )
    parser.add_argument(
        "--input-index",
        type=Path,
        default=Path(".cache/pubmed_mesh_terms/pmid_publication_index.jsonl"),
        help="JSONL PMID publication index produced by fetch_all_pubmed_mesh_terms.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".cache/openalex_oa_status"),
        help="Directory for OpenAlex OA/PDF JSONL and summary outputs.",
    )
    parser.add_argument(
        "--limit-records",
        type=int,
        default=0,
        help="Number of PMIDs from the index to check. Default 0 means all records.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="PMIDs per OpenAlex OR-filter request. OpenAlex allows at most 100.",
    )
    parser.add_argument(
        "--requests-per-second",
        type=float,
        default=5.0,
        help="Client-side request throttle.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=4,
        help="Retries per failed OpenAlex request.",
    )
    parser.add_argument(
        "--tool",
        default="master_thesis_openalex_oa_checker",
        help="User-Agent tool name.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENALEX_API_KEY"),
        help="OpenAlex API key. Defaults to OPENALEX_API_KEY from .env/environment.",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Retry rows already written with fetch_error.",
    )
    parser.add_argument(
        "--include-locations",
        action="store_true",
        help="Also fetch all OpenAlex locations. Larger responses, but stores all known location PDF URLs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Read local input and print planned work without making API calls.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Regenerate summary.json from existing JSONL output without making API calls.",
    )
    return parser


def main() -> None:
    load_env_file(Path(".env"))
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.limit_records < 0:
        raise SystemExit("--limit-records must be >= 0")
    if args.batch_size <= 0 or args.batch_size > 100:
        raise SystemExit("--batch-size must be between 1 and 100")
    if args.requests_per_second <= 0:
        raise SystemExit("--requests-per-second must be positive")
    if not args.input_index.exists():
        raise SystemExit(f"Input index not found: {args.input_index}")

    limit_records = None if args.limit_records == 0 else args.limit_records
    pmid_index = load_pmid_index(args.input_index, limit_records)
    pmids = list(pmid_index)
    output_path = args.output_dir / "openalex_works_by_pmid.jsonl"
    summary_path = args.output_dir / "summary.json"

    done_pmids = completed_pmids(output_path, args.retry_errors)
    pending_pmids = [pmid for pmid in pmids if pmid not in done_pmids]

    print(f"unique_pmids_selected={len(pmids)}")
    print(f"pmids_already_checked={len(done_pmids.intersection(pmids))}")
    print(f"pmids_pending={len(pending_pmids)}")
    print(f"batch_size={args.batch_size}")
    print(f"estimated_batches={(len(pending_pmids) + args.batch_size - 1) // args.batch_size}")
    print(
        "estimated_openalex_requests="
        f"{4 * ((len(pending_pmids) + args.batch_size - 1) // args.batch_size)}"
    )
    print(f"requests_per_second={args.requests_per_second}")

    if args.dry_run:
        return

    if args.summary_only:
        summary = build_summary(pmid_index, output_path, args)
        write_json(summary_path, summary)
        unique_counts = summary["unique_pmid_counts"]
        row_counts = summary["publication_row_counts"]
        print(f"openalex_matched_pmids={unique_counts['matched_openalex']}")
        print(f"open_access_pmids={unique_counts['open_access']}")
        print(f"pmids_with_pdf_available={unique_counts['with_pdf_available']}")
        print(f"pmids_matching_has_pdf_url_filter={unique_counts['matching_has_pdf_url_filter']}")
        print(f"pmids_with_openalex_content_pdf={unique_counts['with_openalex_content_pdf']}")
        print(
            "pmids_with_open_access_and_pdf_available="
            f"{unique_counts['with_open_access_and_pdf_available']}"
        )
        print(
            "pmids_matching_oa_content_pdf_filter="
            f"{unique_counts['matching_oa_content_pdf_filter']}"
        )
        print(f"publication_rows_open_access={row_counts['open_access']}")
        print(f"publication_rows_with_pdf_available={row_counts['with_pdf_available']}")
        print(f"wrote_summary={summary_path}")
        return

    if not args.api_key:
        raise SystemExit("Set OPENALEX_API_KEY in .env or pass --api-key.")

    rate_limiter = RateLimiter(args.requests_per_second)
    for batch_number, pmid_batch in enumerate(batched(pending_pmids, args.batch_size), start=1):
        try:
            records = fetch_openalex_batch(
                pmid_batch,
                pmid_index,
                args.api_key,
                args.tool,
                rate_limiter,
                args.retries,
                args.include_locations,
            )
        except FatalOpenAlexRequestError as exc:
            raise SystemExit(str(exc)) from exc
        except Exception as exc:
            records = error_records_for_batch(pmid_batch, pmid_index, exc)

        write_jsonl(output_path, records, mode="a")
        if batch_number % 10 == 0:
            print(f"batches_completed={batch_number}")

    summary = build_summary(pmid_index, output_path, args)
    write_json(summary_path, summary)

    unique_counts = summary["unique_pmid_counts"]
    row_counts = summary["publication_row_counts"]
    print(f"openalex_matched_pmids={unique_counts['matched_openalex']}")
    print(f"open_access_pmids={unique_counts['open_access']}")
    print(f"pmids_with_pdf_available={unique_counts['with_pdf_available']}")
    print(f"pmids_matching_has_pdf_url_filter={unique_counts['matching_has_pdf_url_filter']}")
    print(f"pmids_with_openalex_content_pdf={unique_counts['with_openalex_content_pdf']}")
    print(
        "pmids_with_open_access_and_pdf_available="
        f"{unique_counts['with_open_access_and_pdf_available']}"
    )
    print(
        "pmids_matching_oa_content_pdf_filter="
        f"{unique_counts['matching_oa_content_pdf_filter']}"
    )
    print(f"publication_rows_open_access={row_counts['open_access']}")
    print(f"publication_rows_with_pdf_available={row_counts['with_pdf_available']}")
    print(f"wrote_openalex_records={output_path}")
    print(f"wrote_summary={summary_path}")


if __name__ == "__main__":
    main()
