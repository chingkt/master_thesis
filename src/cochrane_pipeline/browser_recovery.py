from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

from .config import PipelineConfig, load_config, load_environment_file
from .io import read_jsonl, write_json, write_jsonl
from .pdf_store import (
    OPENALEX_CONTENT_HOST,
    PdfCandidate,
    PdfTarget,
    build_public_pdf_targets,
    download_status_path,
    is_public_pdf_url,
    pdf_relative_path,
    publication_file_manifest_path,
    redact_url,
    validate_pdf_store,
    verify_pdf_file,
)


RECOVERY_DIR = "browser_recovery"
RECOVERY_FILES = "publication_files.jsonl"
RECOVERY_STATUS = "recovery_status.jsonl"
RECOVERY_SUMMARY = "summary.json"
RECOVERY_PROFILE = "chrome_profile"


@dataclass(frozen=True)
class RecoveryPlan:
    targets: tuple[PdfTarget, ...]
    failed_status_count: int
    already_downloaded_count: int
    already_recovered_count: int
    already_attempted_count: int


def _recovery_root(config: PipelineConfig) -> Path:
    return config.paths.pdf_store_dir / RECOVERY_DIR


def _recovery_pdf_path(config: PipelineConfig, pmid: str) -> Path:
    return _recovery_root(config) / pdf_relative_path(pmid)


def _relative_recovery_path(pmid: str) -> str:
    return f"{RECOVERY_DIR}/{pdf_relative_path(pmid)}"


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return list(read_jsonl(path)) if path.is_file() else []


def _rows_by_id(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        publication_id = str(row.get("publication_id") or "")
        if publication_id:
            result[publication_id] = row
    return result


def _candidate_matches_hosts(candidate: PdfCandidate, hosts: set[str]) -> bool:
    if not hosts:
        return True
    hostname = str(urlparse(candidate.url).hostname or "").casefold()
    return any(hostname == host or hostname.endswith(f".{host}") for host in hosts)


def build_recovery_plan(
    config: PipelineConfig,
    *,
    hosts: Iterable[str] = (),
    limit: int = 0,
    resume: bool = True,
    retry_failed: bool = False,
    max_candidates: int = 0,
    pmids: Iterable[str] = (),
) -> RecoveryPlan:
    if limit < 0:
        raise ValueError("Recovery limit must be non-negative")
    if max_candidates < 0:
        raise ValueError("Maximum candidate count must be non-negative")
    host_filter = {str(host).strip().casefold() for host in hosts if str(host).strip()}
    pmid_filter = {str(pmid).strip() for pmid in pmids if str(pmid).strip()}
    statuses = _rows_by_id(_read_rows(download_status_path(config)))
    failed_ids = {
        publication_id
        for publication_id, row in statuses.items()
        if row.get("status") == "unavailable"
    }
    downloaded_ids = set(
        _rows_by_id(_read_rows(publication_file_manifest_path(config)))
    )
    recovery_manifest = _recovery_root(config) / RECOVERY_FILES
    recovered_rows = _rows_by_id(_read_rows(recovery_manifest)) if resume else {}
    recovery_statuses = (
        _rows_by_id(_read_rows(_recovery_root(config) / RECOVERY_STATUS))
        if resume
        else {}
    )
    attempted_ids = {
        publication_id
        for publication_id, row in recovery_statuses.items()
        if row.get("status") == "unavailable"
    }
    recovered_ids: set[str] = set()
    for publication_id, row in recovered_rows.items():
        path = config.paths.pdf_store_dir / str(row.get("relative_path") or "")
        try:
            verify_pdf_file(
                path,
                min_bytes=config.pdf_download.min_pdf_size_bytes,
                max_bytes=config.pdf_download.max_pdf_size_bytes,
                expected_size=int(row["size_bytes"]),
                expected_sha256=str(row["sha256"]),
            )
        except (KeyError, TypeError, ValueError):
            continue
        recovered_ids.add(publication_id)

    candidates: list[PdfTarget] = []
    for target in build_public_pdf_targets(config):
        if pmid_filter and target.pmid not in pmid_filter:
            continue
        if target.publication_id not in failed_ids:
            continue
        if target.publication_id in downloaded_ids or target.publication_id in recovered_ids:
            continue
        if not retry_failed and target.publication_id in attempted_ids:
            continue
        filtered_candidates = tuple(
            candidate
            for candidate in target.candidates
            if _candidate_matches_hosts(candidate, host_filter)
        )
        if max_candidates:
            filtered_candidates = filtered_candidates[:max_candidates]
        if not filtered_candidates:
            continue
        candidates.append(
            PdfTarget(
                publication_id=target.publication_id,
                pmid=target.pmid,
                openalex_id=target.openalex_id,
                candidates=filtered_candidates,
            )
        )
    candidates.sort(key=lambda target: target.publication_id)
    if limit:
        candidates = candidates[:limit]
    return RecoveryPlan(
        targets=tuple(candidates),
        failed_status_count=len(failed_ids),
        already_downloaded_count=len(failed_ids & downloaded_ids),
        already_recovered_count=len(failed_ids & recovered_ids),
        already_attempted_count=len(failed_ids & attempted_ids),
    )


def _challenge_detected(page: Any, response: Any | None) -> bool:
    if response is not None:
        headers = {str(k).casefold(): str(v) for k, v in response.headers.items()}
        if headers.get("cf-mitigated", "").casefold() == "challenge":
            return True
    try:
        title = page.title().casefold()
        html = page.content().casefold()
    except Exception:
        return False
    return (
        "just a moment" in title
        or "challenges.cloudflare.com" in html
        or "cf-chl-" in html
    )


def _write_response_body(response: Any, part_path: Path, max_bytes: int) -> bool:
    if not 200 <= int(response.status) <= 299:
        return False
    headers = {str(k).casefold(): str(v) for k, v in response.headers.items()}
    content_type = headers.get("content-type", "").casefold()
    content_length = headers.get("content-length", "")
    if content_length.isdigit() and int(content_length) > max_bytes:
        return False
    if "pdf" not in content_type and not urlparse(response.url).path.casefold().endswith(".pdf"):
        return False
    body = response.body()
    if len(body) > max_bytes:
        return False
    part_path.parent.mkdir(parents=True, exist_ok=True)
    part_path.write_bytes(body)
    return True


def _attempt_candidate(
    page: Any,
    candidate: PdfCandidate,
    part_path: Path,
    *,
    page_timeout_ms: int,
    challenge_wait_ms: int,
    settle_ms: int,
    max_bytes: int,
    headed: bool,
) -> dict[str, Any]:
    if not is_public_pdf_url(candidate.url):
        return {"success": False, "reason": "prohibited_or_invalid_url"}

    part_path.unlink(missing_ok=True)
    pdf_responses: list[Any] = []
    downloads: list[Any] = []

    def on_response(response: Any) -> None:
        content_type = str(response.headers.get("content-type") or "").casefold()
        successful = 200 <= int(response.status) <= 299
        pdf_path = urlparse(response.url).path.casefold().endswith(".pdf")
        if successful and ("pdf" in content_type or pdf_path):
            pdf_responses.append(response)

    def on_download(download: Any) -> None:
        downloads.append(download)

    page.on("response", on_response)
    page.on("download", on_download)
    response = None
    navigation_error: str | None = None
    try:
        try:
            response = page.goto(
                candidate.url,
                wait_until="domcontentloaded",
                timeout=page_timeout_ms,
            )
        except Exception as exc:
            navigation_error = f"{type(exc).__name__}: {exc}"

        challenged = _challenge_detected(page, response)
        if challenged and headed and challenge_wait_ms:
            print(
                "Browser recovery: challenge detected; complete it in Chrome if prompted "
                f"({challenge_wait_ms // 1000}s window)",
                flush=True,
            )
            deadline = time.monotonic() + challenge_wait_ms / 1000
            while time.monotonic() < deadline and not pdf_responses and not downloads:
                page.wait_for_timeout(1000)
        elif settle_ms:
            page.wait_for_timeout(settle_ms)

        if downloads:
            downloads[-1].save_as(part_path)
        else:
            for pdf_response in reversed(pdf_responses):
                try:
                    fetched = page.context.request.get(
                        pdf_response.url,
                        timeout=page_timeout_ms,
                        fail_on_status_code=False,
                    )
                    if _write_response_body(fetched, part_path, max_bytes):
                        break
                except Exception as exc:
                    navigation_error = f"response_body_error: {exc}"
                finally:
                    if "fetched" in locals():
                        fetched.dispose()
                        del fetched

        final_url = page.url
        if not part_path.is_file():
            return {
                "success": False,
                "reason": "challenge_not_resolved" if challenged else "no_pdf_response",
                "navigation_error": navigation_error,
                "http_status": response.status if response is not None else None,
                "requested_url": str(redact_url(candidate.url)),
                "final_url": str(redact_url(final_url)),
                "interactive_challenge": challenged,
            }
        return {
            "success": True,
            "requested_url": str(redact_url(candidate.url)),
            "final_url": str(redact_url(final_url)),
            "http_status": response.status if response is not None else None,
            "interactive_challenge": challenged,
        }
    finally:
        page.remove_listener("response", on_response)
        page.remove_listener("download", on_download)


def recover_failed_pdfs(
    config: PipelineConfig,
    *,
    hosts: Iterable[str] = (),
    limit: int = 0,
    resume: bool = True,
    headed: bool = False,
    page_timeout_seconds: int = 60,
    challenge_wait_seconds: int = 0,
    settle_seconds: int = 3,
    plan_only: bool = False,
    retry_failed: bool = False,
    max_candidates: int = 0,
    pmids: Iterable[str] = (),
) -> dict[str, Any]:
    validate_pdf_store(config, require_writable=True)
    root = _recovery_root(config)
    root.mkdir(exist_ok=True)
    plan = build_recovery_plan(
        config,
        hosts=hosts,
        limit=limit,
        resume=resume,
        retry_failed=retry_failed,
        max_candidates=max_candidates,
        pmids=pmids,
    )
    summary: dict[str, Any] = {
        "failed_status_count": plan.failed_status_count,
        "already_downloaded_count": plan.already_downloaded_count,
        "already_recovered_count": plan.already_recovered_count,
        "already_attempted_count": plan.already_attempted_count,
        "pending_recovery_count": len(plan.targets),
        "host_filter": sorted({str(host).casefold() for host in hosts}),
        "headed": headed,
        "max_candidates_per_publication": max_candidates or None,
        "staging_directory": RECOVERY_DIR,
    }
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    if plan_only or not plan.targets:
        return summary

    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Playwright is not installed; run: .venv/bin/pip install playwright==1.61.0"
        ) from exc

    files_path = root / RECOVERY_FILES
    status_path = root / RECOVERY_STATUS
    files_by_id = _rows_by_id(_read_rows(files_path)) if resume else {}
    statuses_by_id = _rows_by_id(_read_rows(status_path)) if resume else {}
    recovered_this_run = 0
    failed_this_run = 0
    profile = root / RECOVERY_PROFILE

    with sync_playwright() as playwright:
        context = playwright.chromium.launch_persistent_context(
            user_data_dir=str(profile),
            channel="chrome",
            headless=not headed,
            accept_downloads=True,
        )
        try:
            page = context.pages[0] if context.pages else context.new_page()
            browser_version = context.browser.version if context.browser else "unknown"
            for index, target in enumerate(plan.targets, 1):
                print(
                    f"Browser recovery item: {index}/{len(plan.targets)} "
                    f"{target.publication_id}",
                    flush=True,
                )
                destination = _recovery_pdf_path(config, target.pmid)
                part_path = destination.with_suffix(".pdf.part")
                attempts: list[dict[str, Any]] = []
                success: dict[str, Any] | None = None
                for candidate in target.candidates:
                    result = _attempt_candidate(
                        page,
                        candidate,
                        part_path,
                        page_timeout_ms=page_timeout_seconds * 1000,
                        challenge_wait_ms=challenge_wait_seconds * 1000,
                        settle_ms=settle_seconds * 1000,
                        max_bytes=config.pdf_download.max_pdf_size_bytes,
                        headed=headed,
                    )
                    attempts.append(
                        {
                            **result,
                            "candidate_source_type": candidate.source_type,
                        }
                    )
                    if not result["success"]:
                        continue
                    try:
                        verified = verify_pdf_file(
                            part_path,
                            min_bytes=config.pdf_download.min_pdf_size_bytes,
                            max_bytes=config.pdf_download.max_pdf_size_bytes,
                        )
                    except ValueError as exc:
                        part_path.unlink(missing_ok=True)
                        attempts[-1] = {
                            **attempts[-1],
                            "success": False,
                            "reason": "pdf_verification_failed",
                            "error": str(exc),
                        }
                        continue
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(part_path, destination)
                    success = {
                        **result,
                        **verified,
                        "candidate_source_type": candidate.source_type,
                    }
                    break

                if success is not None:
                    row = {
                        "publication_id": target.publication_id,
                        "pmid": target.pmid,
                        "store_id": config.pdf_download.store_id,
                        "relative_path": _relative_recovery_path(target.pmid),
                        "sha256": success["sha256"],
                        "size_bytes": success["size_bytes"],
                        "page_count": success["page_count"],
                        "media_type": "application/pdf",
                        "source_type": "browser_recovered_public_url",
                        "original_candidate_source_type": success["candidate_source_type"],
                        "browser": "chrome",
                        "browser_version": browser_version,
                        "requested_url": success["requested_url"],
                        "final_url": success["final_url"],
                        "interactive_challenge_completed": bool(
                            success["interactive_challenge"]
                        ),
                        "openalex_id": target.openalex_id,
                        "verification_status": "verified",
                    }
                    files_by_id[target.publication_id] = row
                    statuses_by_id[target.publication_id] = {
                        "publication_id": target.publication_id,
                        "pmid": target.pmid,
                        "status": "recovered",
                        "attempts": attempts,
                    }
                    recovered_this_run += 1
                    print(
                        f"Browser recovery result: {target.publication_id} verified",
                        flush=True,
                    )
                else:
                    statuses_by_id[target.publication_id] = {
                        "publication_id": target.publication_id,
                        "pmid": target.pmid,
                        "status": "unavailable",
                        "attempts": attempts,
                    }
                    failed_this_run += 1
                    reason = attempts[-1].get("reason", "unknown") if attempts else "unknown"
                    print(
                        f"Browser recovery result: {target.publication_id} failed ({reason})",
                        flush=True,
                    )
                write_jsonl(
                    files_path,
                    sorted(files_by_id.values(), key=lambda row: row["publication_id"]),
                )
                write_jsonl(
                    status_path,
                    sorted(statuses_by_id.values(), key=lambda row: row["publication_id"]),
                )
        finally:
            context.close()

    summary.update(
        {
            "recovered_this_run": recovered_this_run,
            "failed_this_run": failed_this_run,
            "verified_recovery_total": len(files_by_id),
        }
    )
    write_json(root / RECOVERY_SUMMARY, summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def _record_watchdog_failure(
    config: PipelineConfig,
    target: PdfTarget,
    *,
    reason: str,
    timeout_seconds: int,
    exit_code: int | None = None,
) -> None:
    path = _recovery_root(config) / RECOVERY_STATUS
    statuses = _rows_by_id(_read_rows(path))
    attempt: dict[str, Any] = {
        "status": "failed",
        "reason": reason,
        "timeout_seconds": timeout_seconds,
    }
    if exit_code is not None:
        attempt["exit_code"] = exit_code
    statuses[target.publication_id] = {
        "publication_id": target.publication_id,
        "pmid": target.pmid,
        "status": "unavailable",
        "attempts": [attempt],
    }
    write_jsonl(
        path,
        sorted(statuses.values(), key=lambda row: row["publication_id"]),
    )


def recover_with_watchdog(
    config: PipelineConfig,
    args: argparse.Namespace,
) -> dict[str, Any]:
    validate_pdf_store(config, require_writable=True)
    root = _recovery_root(config)
    root.mkdir(exist_ok=True)
    plan = build_recovery_plan(
        config,
        hosts=args.host,
        limit=args.limit,
        resume=args.resume,
        retry_failed=args.retry_failed,
        max_candidates=args.max_candidates,
        pmids=args.pmid,
    )
    total = len(plan.targets)
    timed_out = 0
    process_failures = 0
    entry_point = Path(__file__).resolve().parents[2] / "recover_failed_pdfs_browser.py"
    for index, target in enumerate(plan.targets, 1):
        print(
            f"Browser watchdog item: {index}/{total} {target.publication_id}",
            flush=True,
        )
        command = [
            sys.executable,
            str(entry_point),
            "--config",
            str(config.config_path),
            "--pmid",
            target.pmid,
            "--watchdog-seconds",
            "0",
            "--page-timeout-seconds",
            str(args.page_timeout_seconds),
            "--challenge-wait-seconds",
            str(args.challenge_wait_seconds),
            "--settle-seconds",
            str(args.settle_seconds),
            "--max-candidates",
            str(args.max_candidates),
            "--resume" if args.resume else "--no-resume",
            "--headed" if args.headed else "--no-headed",
        ]
        if args.retry_failed:
            command.append("--retry-failed")
        for host in args.host:
            command.extend(("--host", host))
        process = subprocess.Popen(command, start_new_session=True)
        try:
            exit_code = process.wait(timeout=args.watchdog_seconds)
        except subprocess.TimeoutExpired:
            timed_out += 1
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            _record_watchdog_failure(
                config,
                target,
                reason="browser_watchdog_timeout",
                timeout_seconds=args.watchdog_seconds,
            )
            print(
                f"Browser watchdog result: {target.publication_id} timed out",
                flush=True,
            )
            continue
        if exit_code != 0:
            process_failures += 1
            _record_watchdog_failure(
                config,
                target,
                reason="browser_worker_process_error",
                timeout_seconds=args.watchdog_seconds,
                exit_code=exit_code,
            )
    files = _rows_by_id(_read_rows(root / RECOVERY_FILES))
    statuses = _rows_by_id(_read_rows(root / RECOVERY_STATUS))
    summary = {
        "watchdog_target_count": total,
        "watchdog_timeout_seconds": args.watchdog_seconds,
        "watchdog_timeouts": timed_out,
        "worker_process_failures": process_failures,
        "verified_recovery_total": len(files),
        "attempted_recovery_total": len(statuses),
        "unavailable_recovery_total": sum(
            row.get("status") == "unavailable" for row in statuses.values()
        ),
    }
    write_json(root / RECOVERY_SUMMARY, summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recover failed public PDF URLs through an isolated Chrome session"
    )
    parser.add_argument("--config", type=Path, default=Path("pipeline.toml"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--host", action="append", default=[])
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--headed", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--page-timeout-seconds", type=int, default=60)
    parser.add_argument("--challenge-wait-seconds", type=int, default=0)
    parser.add_argument("--settle-seconds", type=int, default=3)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--max-candidates", type=int, default=1)
    parser.add_argument("--pmid", action="append", default=[])
    parser.add_argument("--watchdog-seconds", type=int, default=45)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        config_path = args.config.resolve()
        load_environment_file(config_path.parent / ".env")
        config = load_config(config_path)
        if args.watchdog_seconds < 0:
            raise ValueError("Watchdog timeout must be non-negative")
        if args.watchdog_seconds and not args.plan:
            recover_with_watchdog(config, args)
        else:
            recover_failed_pdfs(
                config,
                hosts=args.host,
                limit=args.limit,
                resume=args.resume,
                headed=args.headed,
                page_timeout_seconds=args.page_timeout_seconds,
                challenge_wait_seconds=args.challenge_wait_seconds,
                settle_seconds=args.settle_seconds,
                plan_only=args.plan,
                retry_failed=args.retry_failed,
                max_candidates=args.max_candidates,
                pmids=args.pmid,
            )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
