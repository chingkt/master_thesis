from __future__ import annotations

import re
from pathlib import Path
from functools import lru_cache
from typing import Any, Callable

from pypdf import PdfReader

from .config import EvidenceConfig, MatcherConfig
from .io import sha256_file
from .retrieval import lexical_tokens


FULL_TEXT_EVIDENCE_SCHEMA_VERSION = "study-matcher-full-text-evidence-v1"
EVIDENCE_COVERAGE_SCHEMA_VERSION = "study-matcher-evidence-coverage-v1"


def evidence_coverage_report(trace: Any, config: EvidenceConfig) -> dict[str, Any]:
    search_depths = [int(value) for value in getattr(trace, "search_depths", [])]
    routes = sorted(set(getattr(trace, "search_routes_attempted", set())))
    required_routes = sorted(
        set(
            getattr(
                trace,
                "required_search_routes",
                {"dense", "lexical", "identifier"},
            )
        )
    )
    search_results = list(getattr(trace, "search_results", []) or [])
    disclosed = {str(row["study_id"]) for row in search_results}
    inspected = set(getattr(trace, "inspected_study_ids", set())) & disclosed
    compared = set(getattr(trace, "compared_study_ids", set())) & disclosed
    required_inspections = min(config.minimum_candidates_to_inspect, len(disclosed))
    comparison_enabled = getattr(trace, "comparison_enabled", True)
    comparison_required = comparison_enabled and config.require_comparison_for_create_new and bool(inspected)
    checks = {
        "coverage_check_called": int(
            getattr(trace, "evidence_coverage_calls", 0)
        ) > 0,
        "search_performed": bool(search_depths),
        "adequate_search_depth": bool(search_depths)
        and max(search_depths) >= config.minimum_create_new_search_depth,
        **{
            f"{route}_route_attempted": route in routes
            for route in required_routes
        },
        "enough_candidates_inspected": len(inspected) >= required_inspections,
        "inspected_candidates_compared": not comparison_required
        or bool(inspected & compared),
    }
    return {
        "schema_version": EVIDENCE_COVERAGE_SCHEMA_VERSION,
        "comparison_mode": "subagent" if comparison_enabled else "manager_direct",
        "sufficient_for_create_new": all(checks.values()),
        "checks": checks,
        "maximum_search_depth": max(search_depths, default=0),
        "routes_attempted": routes,
        "required_routes": required_routes,
        "candidate_studies_disclosed": len(disclosed),
        "candidate_studies_inspected": len(inspected),
        "candidate_studies_compared": len(compared),
        "minimum_search_depth": config.minimum_create_new_search_depth,
        "minimum_candidates_to_inspect": required_inspections,
        "missing_requirements": sorted(
            name for name, satisfied in checks.items() if not satisfied
        ),
    }


@lru_cache(maxsize=4096)
def _verified_file_digest(path: str, size: int, modified: int, changed: int) -> str:
    # Stat values are part of the cache key so modified files are rechecked.
    digest = sha256_file(Path(path))
    current = Path(path).stat()
    if (current.st_size, current.st_mtime_ns, current.st_ctime_ns) != (size, modified, changed):
        raise OSError("PDF changed during integrity verification")
    return digest


def _resolve_pdf_path(
    config: MatcherConfig,
    profile: dict[str, Any],
) -> tuple[Path | None, dict[str, Any], str | None]:
    local_pdf = profile.get("local_pdf")
    if not isinstance(local_pdf, dict) or not local_pdf.get("relative_path"):
        return None, {}, "no_local_pdf"
    if config.paths.pdf_store_dir is None:
        return None, local_pdf, "pdf_store_unconfigured"
    relative = Path(str(local_pdf["relative_path"]))
    if relative.is_absolute() or ".." in relative.parts:
        return None, local_pdf, "invalid_relative_path"
    root = config.paths.pdf_store_dir.resolve()
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None, local_pdf, "path_outside_pdf_store"
    if not candidate.is_file():
        return None, local_pdf, "pdf_file_missing"
    expected_size = local_pdf.get("size_bytes")
    if expected_size is not None and candidate.stat().st_size != int(expected_size):
        return None, local_pdf, "pdf_size_mismatch"
    expected_hash = local_pdf.get("sha256")
    if expected_hash:
        try:
            stat = candidate.stat()
            actual = _verified_file_digest(str(candidate), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if actual != expected_hash:
                return None, local_pdf, "pdf_hash_mismatch"
        except OSError:
            return None, local_pdf, "pdf_read_error"
    return candidate, local_pdf, None


def _excerpt(text: str, positions: list[int], limit: int) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    center = positions[0] if positions else 0
    start = max(0, center - limit // 3)
    end = min(len(normalized), start + limit)
    start = max(0, end - limit)
    excerpt = normalized[start:end]
    if start:
        excerpt = "..." + excerpt
    if end < len(normalized):
        excerpt += "..."
    return excerpt


def read_full_text_evidence(
    config: MatcherConfig,
    profile: dict[str, Any],
    *,
    question: str,
    max_snippets: int | None = None,
    reader_factory: Callable[[Path], Any] = PdfReader,
) -> dict[str, Any]:
    publication_id = str(profile.get("publication_id") or "")
    requested_snippets = max_snippets or config.evidence.full_text_max_snippets
    bounded_snippets = max(
        1,
        min(int(requested_snippets), config.evidence.full_text_max_snippets),
    )
    query_terms = sorted(
        {
            token
            for token in lexical_tokens(question)
            if len(token) >= 3
        }
    )
    base = {
        "schema_version": FULL_TEXT_EVIDENCE_SCHEMA_VERSION,
        "publication_id": publication_id,
        "question": " ".join(question.split()),
        "query_terms": query_terms,
        "max_snippets": bounded_snippets,
    }
    if not query_terms:
        return {**base, "status": "invalid_question", "snippets": []}
    path, local_pdf, error = _resolve_pdf_path(config, profile)
    if error:
        return {**base, "status": "unavailable", "failure_reason": error, "snippets": []}
    assert path is not None
    try:
        reader = reader_factory(path)
        encrypted = bool(getattr(reader, "is_encrypted", False))
        if encrypted:
            try:
                if not reader.decrypt(""):
                    return {
                        **base,
                        "status": "unavailable",
                        "failure_reason": "encrypted_pdf",
                        "snippets": [],
                    }
            except Exception:
                return {
                    **base,
                    "status": "unavailable",
                    "failure_reason": "encrypted_pdf",
                    "snippets": [],
                }
        page_limit = min(len(reader.pages), config.evidence.full_text_max_pages)
        candidates: list[dict[str, Any]] = []
        for page_index in range(page_limit):
            text = " ".join(str(reader.pages[page_index].extract_text() or "").split())
            if not text:
                continue
            folded = text.casefold()
            matched_terms = [term for term in query_terms if term in folded]
            if not matched_terms:
                continue
            positions = [folded.find(term) for term in matched_terms if folded.find(term) >= 0]
            candidates.append(
                {
                    "page_number": page_index + 1,
                    "matched_terms": matched_terms,
                    "term_coverage": len(matched_terms) / len(query_terms),
                    "excerpt": _excerpt(
                        text,
                        positions,
                        config.evidence.full_text_excerpt_chars,
                    ),
                }
            )
        snippets = sorted(
            candidates,
            key=lambda row: (-row["term_coverage"], row["page_number"]),
        )[:bounded_snippets]
    except Exception as exc:
        return {
            **base,
            "status": "unavailable",
            "failure_reason": "pdf_parse_error",
            "error_type": exc.__class__.__name__,
            "snippets": [],
        }
    relative_path = str(local_pdf["relative_path"])
    stored_sha256 = str(local_pdf.get("sha256") or "")
    return {
        **base,
        "status": "evidence_found" if snippets else "no_matching_text",
        "relative_path": relative_path,
        "pdf_sha256": stored_sha256 or sha256_file(path),
        "pdf_hash_source": "verified_file_manifest" if stored_sha256 else "computed",
        "pages_examined": page_limit,
        "extraction_method": "pypdf_text",
        "snippets": snippets,
    }
