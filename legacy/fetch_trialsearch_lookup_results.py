from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Iterator
from urllib.parse import quote

import requests


DEFAULT_CANDIDATES = Path(
    ".cache/trial_registration_candidates/study_trial_registration_candidates.jsonl"
)
DEFAULT_OUTPUT_DIR = Path(".cache/trial_registration_lookup")
TRIALSEARCH_URL_TEMPLATE = "https://trialsearch.who.int/Trial2.aspx?TrialID={trial_id}"
VALID_PAGE_MARKERS = ("Main ID", "Public title", "Recruitment status")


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


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def load_trial_id_records(path: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    ids: dict[str, dict[str, Any]] = {}
    study_rows = []
    for row in read_jsonl(path):
        study_rows.append(row)
        for trial_id in row.get("trial_registration_ids") or []:
            entry = ids.setdefault(
                trial_id,
                {
                    "trial_registration_id": trial_id,
                    "registries": set(),
                    "candidate_reasons": set(),
                    "study_ids": set(),
                    "good_fit_study_ids": set(),
                    "study_record_count": 0,
                    "good_fit_study_record_count": 0,
                },
            )
            entry["study_record_count"] += 1
            entry["study_ids"].add(row["study_id"])
            entry["candidate_reasons"].add(row["candidate_reason"])
            entry["registries"].update(row.get("registries") or [])
            if row["candidate_reason"] == "single_final_publication_with_trial_registration_id":
                entry["good_fit_study_record_count"] += 1
                entry["good_fit_study_ids"].add(row["study_id"])

    for entry in ids.values():
        entry["registries"] = sorted(entry["registries"])
        entry["candidate_reasons"] = sorted(entry["candidate_reasons"])
        entry["study_ids"] = sorted(entry["study_ids"])
        entry["good_fit_study_ids"] = sorted(entry["good_fit_study_ids"])
    return ids, study_rows


def lookup_trial_id(
    entry: dict[str, Any],
    timeout_seconds: float,
    retries: int,
) -> dict[str, Any]:
    trial_id = entry["trial_registration_id"]
    url = TRIALSEARCH_URL_TEMPLATE.format(trial_id=quote(trial_id, safe=""))
    headers = {
        "User-Agent": (
            "master-thesis-trialsearch-validator/1.0 "
            "(metadata-only validation; no HTML stored)"
        )
    }
    started_at = time.monotonic()
    last_error = None
    response = None
    for attempt in range(1, retries + 2):
        try:
            response = requests.get(
                url,
                headers=headers,
                timeout=timeout_seconds,
                allow_redirects=True,
            )
            break
        except requests.RequestException as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt <= retries:
                time.sleep(min(2.0, 0.25 * attempt))

    elapsed_ms = round((time.monotonic() - started_at) * 1000)
    result = {
        **entry,
        "lookup_url": url,
        "fetched_at_epoch": int(time.time()),
        "elapsed_ms": elapsed_ms,
        "request_error": last_error if response is None else None,
        "http_status": response.status_code if response is not None else None,
        "effective_url": response.url if response is not None else None,
        "content_type": (
            response.headers.get("content-type") if response is not None else None
        ),
        "content_length_bytes": None,
        "content_sha256": None,
        "contains_original_id": False,
        "contains_original_id_case_insensitive": False,
        "original_id_occurrence_count": 0,
        "has_valid_trial_page_markers": False,
        "marker_count": 0,
        "worked_by_requested_contains_id_check": False,
        "worked_by_strict_trial_page_check": False,
    }
    if response is None:
        return result

    text = response.text or ""
    encoded_content = response.content or b""
    exact_count = text.count(trial_id)
    lower_count = text.lower().count(trial_id.lower())
    marker_count = sum(1 for marker in VALID_PAGE_MARKERS if marker in text)
    contains_original_id = exact_count > 0
    contains_original_id_case_insensitive = lower_count > 0
    has_valid_trial_page_markers = marker_count == len(VALID_PAGE_MARKERS)

    result.update(
        {
            "content_length_bytes": len(encoded_content),
            "content_sha256": hashlib.sha256(encoded_content).hexdigest(),
            "contains_original_id": contains_original_id,
            "contains_original_id_case_insensitive": (
                contains_original_id_case_insensitive
            ),
            "original_id_occurrence_count": exact_count,
            "marker_count": marker_count,
            "has_valid_trial_page_markers": has_valid_trial_page_markers,
            "worked_by_requested_contains_id_check": (
                response.status_code == 200 and contains_original_id
            ),
            "worked_by_strict_trial_page_check": (
                response.status_code == 200
                and contains_original_id_case_insensitive
                and has_valid_trial_page_markers
            ),
        }
    )
    return result


def summarize_results(
    results: list[dict[str, Any]],
    study_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    by_id = {row["trial_registration_id"]: row for row in results}
    study_record_requested_success = 0
    study_record_strict_success = 0
    good_fit_requested_success = 0
    good_fit_strict_success = 0
    good_fit_records = 0

    for study_row in study_rows:
        trial_ids = study_row.get("trial_registration_ids") or []
        requested_ok = any(
            by_id[trial_id]["worked_by_requested_contains_id_check"]
            for trial_id in trial_ids
            if trial_id in by_id
        )
        strict_ok = any(
            by_id[trial_id]["worked_by_strict_trial_page_check"]
            for trial_id in trial_ids
            if trial_id in by_id
        )
        study_record_requested_success += int(requested_ok)
        study_record_strict_success += int(strict_ok)
        if (
            study_row["candidate_reason"]
            == "single_final_publication_with_trial_registration_id"
        ):
            good_fit_records += 1
            good_fit_requested_success += int(requested_ok)
            good_fit_strict_success += int(strict_ok)

    counters = {
        "http_status_counts": Counter(
            str(row["http_status"]) for row in results
        ),
        "registry_counts": Counter(
            registry for row in results for registry in row.get("registries") or []
        ),
        "requested_check_registry_success_counts": Counter(
            registry
            for row in results
            if row["worked_by_requested_contains_id_check"]
            for registry in row.get("registries") or []
        ),
        "strict_check_registry_success_counts": Counter(
            registry
            for row in results
            if row["worked_by_strict_trial_page_check"]
            for registry in row.get("registries") or []
        ),
    }
    return {
        "unique_trial_ids_checked": len(results),
        "unique_trial_ids_http_200": sum(1 for row in results if row["http_status"] == 200),
        "unique_trial_ids_with_request_error": sum(
            1 for row in results if row["request_error"]
        ),
        "unique_trial_ids_worked_by_requested_contains_id_check": sum(
            1 for row in results if row["worked_by_requested_contains_id_check"]
        ),
        "unique_trial_ids_worked_by_strict_trial_page_check": sum(
            1 for row in results if row["worked_by_strict_trial_page_check"]
        ),
        "study_records_checked": len(study_rows),
        "study_records_with_any_trial_id_worked_by_requested_contains_id_check": (
            study_record_requested_success
        ),
        "study_records_with_any_trial_id_worked_by_strict_trial_page_check": (
            study_record_strict_success
        ),
        "good_fit_study_records_checked": good_fit_records,
        "good_fit_study_records_with_any_trial_id_worked_by_requested_contains_id_check": (
            good_fit_requested_success
        ),
        "good_fit_study_records_with_any_trial_id_worked_by_strict_trial_page_check": (
            good_fit_strict_success
        ),
        **{key: dict(counter.most_common()) for key, counter in counters.items()},
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Check accepted trial registration IDs against WHO TrialSearch without "
            "storing returned HTML."
        )
    )
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--timeout-seconds", type=float, default=20.0)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument(
        "--existing-results",
        type=Path,
        default=None,
        help="Existing lookup JSONL to merge with a retry subset.",
    )
    parser.add_argument(
        "--retry-request-errors",
        action="store_true",
        help="When --existing-results is set, retry only rows with request_error.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit for probing/debugging.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    started_at = time.monotonic()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    trial_id_entries, study_rows = load_trial_id_records(args.candidates)
    entries = sorted(
        trial_id_entries.values(),
        key=lambda row: row["trial_registration_id"],
    )
    existing_results_by_id = {}
    if args.existing_results is not None:
        existing_results_by_id = {
            row["trial_registration_id"]: row for row in read_jsonl(args.existing_results)
        }
        if args.retry_request_errors:
            retry_ids = {
                trial_id
                for trial_id, row in existing_results_by_id.items()
                if row.get("request_error")
            }
            entries = [
                entry
                for entry in entries
                if entry["trial_registration_id"] in retry_ids
            ]

    if args.limit is not None:
        entries = entries[: args.limit]
        limited_ids = {row["trial_registration_id"] for row in entries}
        study_rows = [
            row
            for row in study_rows
            if any(trial_id in limited_ids for trial_id in row.get("trial_registration_ids") or [])
        ]

    results = []
    completed = 0
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(
                lookup_trial_id,
                entry,
                args.timeout_seconds,
                args.retries,
            ): entry["trial_registration_id"]
            for entry in entries
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            completed += 1
            if completed == 1 or completed % 100 == 0 or completed == len(entries):
                print(
                    f"completed={completed}/{len(entries)} "
                    f"requested_ok={sum(r['worked_by_requested_contains_id_check'] for r in results)} "
                    f"strict_ok={sum(r['worked_by_strict_trial_page_check'] for r in results)}",
                    flush=True,
                )

    if existing_results_by_id:
        merged_results_by_id = dict(existing_results_by_id)
        for row in results:
            merged_results_by_id[row["trial_registration_id"]] = row
        results = list(merged_results_by_id.values())

    results.sort(key=lambda row: row["trial_registration_id"])
    summary = {
        "created_at_epoch": int(time.time()),
        "elapsed_seconds": round(time.monotonic() - started_at, 3),
        "paths": {
            "candidates": str(args.candidates),
            "lookup_results_jsonl": str(output_dir / "trialsearch_lookup_results.jsonl"),
            "summary": str(output_dir / "summary.json"),
        },
        "method": {
            "html_storage": "Returned HTML is not stored.",
            "requested_check": (
                "HTTP 200 and response body contains the original trial_registration_id "
                "with exact case."
            ),
            "strict_check": (
                "HTTP 200, response body contains the trial_registration_id "
                "case-insensitively, and the page includes all markers: "
                f"{', '.join(VALID_PAGE_MARKERS)}."
            ),
            "important_note": (
                "WHO TrialSearch echoes invalid TrialID query values in its HTML form, "
                "so the requested contains-ID check can overcount. The strict check is "
                "more meaningful for valid trial detail pages."
            ),
        },
        "parameters": {
            "max_workers": args.max_workers,
            "timeout_seconds": args.timeout_seconds,
            "retries": args.retries,
            "existing_results": str(args.existing_results)
            if args.existing_results
            else None,
            "retry_request_errors": args.retry_request_errors,
            "limit": args.limit,
        },
        "summary": summarize_results(results, study_rows),
    }
    write_jsonl(output_dir / "trialsearch_lookup_results.jsonl", results)
    write_json(output_dir / "summary.json", summary)
    print(f"wrote={output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
