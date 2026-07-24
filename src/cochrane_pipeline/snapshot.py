from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import PipelineConfig
from .io import path_fingerprint, read_json, read_jsonl, utc_now, write_json


JSONL_SCHEMAS = {
    "pubmed_abstracts": ("pmid",),
    "pubmed_mesh_terms": ("pmid", "mesh_terms"),
    "mesh_descriptors": ("descriptor_ui", "tree_numbers"),
    "openalex_works": (
        "pmid",
        "has_any_pdf_url",
        "has_openalex_content_pdf",
        "has_pdf_url_filter_match",
        "matches_oa_content_pdf_filter",
    ),
    "verified_pdf_direct": ("pmid", "verified_by", "probe_sha256"),
    "verified_pdf_high": ("pmid", "verified_by", "probe_sha256"),
    "verified_pdf_medium_audit": ("pmid", "verified_by", "probe_sha256"),
    "who_manifest": ("trial_registration_id",),
    "managed_who_manifest": ("trial_registration_id",),
    "downloaded_pdf_manifest": (
        "publication_id",
        "store_id",
        "relative_path",
        "sha256",
        "size_bytes",
        "page_count",
        "verification_status",
    ),
    "pdf_download_status": ("publication_id", "pmid", "status"),
}


def _validate_jsonl(path: Path, required_fields: tuple[str, ...]) -> dict[str, Any]:
    row_count = 0
    for row_count, row in enumerate(read_jsonl(path), start=1):
        missing = [field for field in required_fields if field not in row]
        if missing:
            raise ValueError(
                f"Snapshot row {row_count} in {path} lacks fields: {missing}"
            )
    return {"kind": "jsonl", "row_count": row_count, "required_fields": list(required_fields)}


def _validate_parsed_reviews(path: Path) -> dict[str, Any]:
    files = sorted(
        candidate
        for candidate in path.glob("*.json")
        if candidate.name not in {"_batch_summary.json", "summary.json"}
    )
    for candidate in files:
        payload = read_json(candidate)
        if not isinstance(payload, dict) or not isinstance(payload.get("review"), dict):
            raise ValueError(f"Invalid parsed review snapshot: {candidate}")
        if not isinstance(payload.get("studies"), list):
            raise ValueError(f"Invalid parsed review studies: {candidate}")
    return {"kind": "parsed_reviews", "review_count": len(files)}


def snapshot_sources(config: PipelineConfig) -> dict[str, Path | None]:
    managed_who_dir = config.paths.work_dir / "05_who"
    legacy_managed_who_dir = config.paths.work_dir / "06_who"
    return {
        "input_html": config.paths.input_html,
        "parsed_reviews": config.paths.parsed_reviews_snapshot,
        "pubmed_abstracts": config.paths.pubmed_abstracts,
        "pubmed_mesh_terms": config.paths.pubmed_mesh_terms,
        "mesh_descriptors": config.paths.mesh_descriptors,
        "openalex_works": config.paths.openalex_works,
        "verified_pdf_direct": config.paths.verified_pdf_direct,
        "verified_pdf_high": config.paths.verified_pdf_high,
        "verified_pdf_medium_audit": config.paths.verified_pdf_medium,
        "who_html": config.paths.who_html_dir,
        "who_manifest": config.paths.who_manifest,
        "pdf_store_marker": config.paths.pdf_store_dir / ".cochrane-pdf-store.json",
        "downloaded_pdf_manifest": config.paths.pdf_store_dir
        / "publication_files.jsonl",
        "pdf_download_status": config.paths.pdf_store_dir / "download_status.jsonl",
        # Live collection expands the legacy WHO cache. Include the managed copy
        # so the completed snapshot can be replayed on a clean machine.
        "managed_who_html": managed_who_dir / "html",
        "managed_who_manifest": managed_who_dir / "manifest.jsonl",
        "legacy_managed_who_html": legacy_managed_who_dir / "html",
        "legacy_managed_who_manifest": legacy_managed_who_dir / "manifest.jsonl",
    }


def create_snapshot_manifest(
    config: PipelineConfig,
    *,
    kind: str = "local",
) -> dict[str, Any]:
    sources = snapshot_sources(config)
    fingerprints = {
        name: path_fingerprint(path) if path is not None else None
        for name, path in sources.items()
    }
    required = [
        "pubmed_abstracts",
        "pubmed_mesh_terms",
        "mesh_descriptors",
        "openalex_works",
        "verified_pdf_direct",
        "pdf_store_marker",
        "downloaded_pdf_manifest",
        "pdf_download_status",
    ]
    if config.include_high_confidence_pdf_recovery:
        required.append("verified_pdf_high")
    missing = [
        name
        for name in required
        if not fingerprints[name] or not fingerprints[name].get("exists")
    ]
    schemas: dict[str, Any] = {}
    for name, required_fields in JSONL_SCHEMAS.items():
        path = sources.get(name)
        if path is not None and path.exists():
            schemas[name] = _validate_jsonl(path, required_fields)
    parsed_path = sources.get("parsed_reviews")
    if parsed_path is not None and parsed_path.exists():
        schemas["parsed_reviews"] = _validate_parsed_reviews(parsed_path)
    payload = {
        "snapshot_format_version": 1,
        "kind": kind,
        "created_at": utc_now(),
        "config_hash": config.config_hash,
        "portable": False,
        "sources": fingerprints,
        "schemas": schemas,
        "missing_required_sources": missing,
        "note": (
            "This manifest references local data. Reproduction on another machine "
            "requires transferring every listed source path."
        ),
    }
    config.paths.snapshot_dir.mkdir(parents=True, exist_ok=True)
    write_json(config.paths.snapshot_dir / "manifest.json", payload)
    return payload
