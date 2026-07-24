from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Iterator
from urllib.parse import quote

import requests


DEFAULT_LOOKUP_RESULTS = Path(
    ".cache/trial_registration_lookup/trialsearch_lookup_results.jsonl"
)
DEFAULT_OUTPUT_DIR = Path(".cache/trial_registration_lookup/html")
TRIALSEARCH_URL_TEMPLATE = "https://trialsearch.who.int/Trial2.aspx?TrialID={trial_id}"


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


def safe_filename(trial_id: str) -> str:
    filename = re.sub(r"[^A-Za-z0-9._-]+", "_", trial_id)
    return f"{filename}.html"


def load_target_rows(
    lookup_results_path: Path,
    success_field: str,
) -> list[dict[str, Any]]:
    rows = []
    for row in read_jsonl(lookup_results_path):
        if row.get(success_field):
            rows.append(row)
    return sorted(rows, key=lambda row: row["trial_registration_id"])


def fetch_and_store(
    row: dict[str, Any],
    output_dir: Path,
    timeout_seconds: float,
    retries: int,
    overwrite: bool,
) -> dict[str, Any]:
    trial_id = row["trial_registration_id"]
    output_path = output_dir / safe_filename(trial_id)
    url = TRIALSEARCH_URL_TEMPLATE.format(trial_id=quote(trial_id, safe=""))

    manifest_row = {
        "trial_registration_id": trial_id,
        "lookup_url": url,
        "html_path": str(output_path),
        "source_lookup_contains_original_id": row.get("contains_original_id"),
        "source_lookup_strict_trial_page": row.get(
            "worked_by_strict_trial_page_check"
        ),
        "registries": row.get("registries") or [],
        "candidate_reasons": row.get("candidate_reasons") or [],
        "study_ids": row.get("study_ids") or [],
        "good_fit_study_ids": row.get("good_fit_study_ids") or [],
        "stored": False,
        "skipped_existing": False,
        "http_status": None,
        "effective_url": None,
        "content_type": None,
        "content_length_bytes": None,
        "contains_original_id": False,
        "request_error": None,
        "elapsed_ms": None,
    }

    if output_path.exists() and not overwrite:
        text = output_path.read_text(encoding="utf-8", errors="ignore")
        manifest_row.update(
            {
                "stored": True,
                "skipped_existing": True,
                "content_length_bytes": output_path.stat().st_size,
                "contains_original_id": trial_id.lower() in text.lower(),
            }
        )
        return manifest_row

    headers = {
        "User-Agent": (
            "master-thesis-trialsearch-html-cache/1.0 "
            "(stores TrialSearch HTML for local analysis)"
        )
    }
    response = None
    last_error = None
    started_at = time.monotonic()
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
    manifest_row["elapsed_ms"] = elapsed_ms
    if response is None:
        manifest_row["request_error"] = last_error
        return manifest_row

    text = response.text or ""
    contains_original_id = trial_id.lower() in text.lower()
    manifest_row.update(
        {
            "http_status": response.status_code,
            "effective_url": response.url,
            "content_type": response.headers.get("content-type"),
            "content_length_bytes": len(response.content or b""),
            "contains_original_id": contains_original_id,
        }
    )
    if response.status_code == 200 and contains_original_id:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding=response.encoding or "utf-8")
        manifest_row["stored"] = True
    return manifest_row


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Store WHO TrialSearch HTML pages for successful lookup results."
    )
    parser.add_argument("--lookup-results", type=Path, default=DEFAULT_LOOKUP_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--success-field",
        default="worked_by_requested_contains_id_check",
        choices=[
            "worked_by_requested_contains_id_check",
            "worked_by_strict_trial_page_check",
        ],
    )
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    started_at = time.monotonic()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    target_rows = load_target_rows(args.lookup_results, args.success_field)
    if args.limit is not None:
        target_rows = target_rows[: args.limit]

    manifest_rows = []
    completed = 0
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(
                fetch_and_store,
                row,
                output_dir,
                args.timeout_seconds,
                args.retries,
                args.overwrite,
            ): row["trial_registration_id"]
            for row in target_rows
        }
        for future in as_completed(futures):
            manifest_rows.append(future.result())
            completed += 1
            if completed == 1 or completed % 100 == 0 or completed == len(target_rows):
                stored = sum(1 for row in manifest_rows if row["stored"])
                print(
                    f"completed={completed}/{len(target_rows)} stored={stored}",
                    flush=True,
                )

    manifest_rows.sort(key=lambda row: row["trial_registration_id"])
    manifest_path = output_dir / "manifest.jsonl"
    summary_path = output_dir / "summary.json"
    write_jsonl(manifest_path, manifest_rows)
    summary = {
        "created_at_epoch": int(time.time()),
        "elapsed_seconds": round(time.monotonic() - started_at, 3),
        "paths": {
            "lookup_results": str(args.lookup_results),
            "output_dir": str(output_dir),
            "manifest": str(manifest_path),
            "summary": str(summary_path),
        },
        "parameters": {
            "success_field": args.success_field,
            "max_workers": args.max_workers,
            "timeout_seconds": args.timeout_seconds,
            "retries": args.retries,
            "overwrite": args.overwrite,
            "limit": args.limit,
        },
        "counts": {
            "target_lookup_rows": len(target_rows),
            "stored_html_files": sum(1 for row in manifest_rows if row["stored"]),
            "skipped_existing_html_files": sum(
                1 for row in manifest_rows if row["skipped_existing"]
            ),
            "request_errors": sum(1 for row in manifest_rows if row["request_error"]),
            "http_200": sum(1 for row in manifest_rows if row["http_status"] == 200),
            "responses_containing_original_id": sum(
                1 for row in manifest_rows if row["contains_original_id"]
            ),
        },
    }
    write_json(summary_path, summary)
    print(f"wrote={summary_path}")


if __name__ == "__main__":
    main()
