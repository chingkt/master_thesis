from __future__ import annotations

import hashlib
import json
import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Category:
    category_id: str
    name: str
    tree_prefixes: tuple[str, ...]


@dataclass(frozen=True)
class Paths:
    input_html: Path
    parsed_reviews_snapshot: Path | None
    work_dir: Path
    snapshot_dir: Path
    pubmed_abstracts: Path
    pubmed_mesh_terms: Path
    mesh_descriptors: Path
    openalex_works: Path
    verified_pdf_direct: Path
    verified_pdf_high: Path
    verified_pdf_medium: Path | None
    who_html_dir: Path
    who_manifest: Path
    pdf_store_dir: Path
    legacy_dir: Path


@dataclass(frozen=True)
class Network:
    requests_per_second: float
    per_host_requests_per_second: float
    workers: int
    retries: int
    timeout_seconds: float


@dataclass(frozen=True)
class PdfDownload:
    store_id: str
    require_external_volume: bool
    public_urls_only: bool
    min_pdf_size_bytes: int
    max_pdf_size_bytes: int
    reserve_free_space_bytes: int
    estimated_pdf_size_bytes: int
    workers: int
    requests_per_second: float
    per_host_requests_per_second: float
    retries: int
    timeout_seconds: float
    html_redirect_limit: int


@dataclass(frozen=True)
class PipelineConfig:
    config_path: Path
    paths: Paths
    categories: tuple[Category, ...]
    max_publication_year: int
    require_one_to_one_publication_links: bool
    jaccard_threshold: float
    include_high_confidence_pdf_recovery: bool
    require_complete_snapshot: bool
    network: Network
    pdf_download: PdfDownload
    raw: dict[str, Any]

    @property
    def config_hash(self) -> str:
        payload = json.dumps(self.raw, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _resolved(base: Path, value: str | None) -> Path | None:
    if value is None or not str(value).strip():
        return None
    expanded_text = os.path.expandvars(os.path.expanduser(str(value)))
    if re.search(r"\$(?:[A-Za-z_][A-Za-z0-9_]*|\{[^}]+\})", expanded_text):
        raise ValueError(f"Unresolved environment variable in path: {value}")
    expanded = Path(expanded_text)
    return expanded if expanded.is_absolute() else (base / expanded).resolve()


def _required(table: dict[str, Any], key: str, section: str) -> Any:
    if key not in table:
        raise ValueError(f"Missing required configuration key [{section}].{key}")
    return table[key]


def load_environment_file(path: Path) -> None:
    if not path.exists():
        return
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not key.replace("_", "").isalnum() or key[0].isdigit():
            raise ValueError(f"Invalid environment entry at {path}:{line_number}")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def load_config(path: str | Path) -> PipelineConfig:
    config_path = Path(path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)

    base = config_path.parent
    path_values = raw.get("paths") or {}
    selection = raw.get("selection") or {}
    behavior = raw.get("pipeline") or {}
    network_values = raw.get("network") or {}
    pdf_download_values = raw.get("pdf_download") or {}

    category_rows = selection.get("categories") or []
    if not category_rows:
        raise ValueError("At least one [[selection.categories]] entry is required")
    categories = tuple(
        Category(
            category_id=str(_required(row, "id", "selection.categories")),
            name=str(_required(row, "name", "selection.categories")),
            tree_prefixes=tuple(str(value) for value in row.get("tree_prefixes") or []),
        )
        for row in category_rows
    )
    if any(not category.tree_prefixes for category in categories):
        raise ValueError("Every selected category must define at least one tree prefix")
    if len({category.category_id for category in categories}) != len(categories):
        raise ValueError("Selected category IDs must be unique")

    paths = Paths(
        input_html=_resolved(base, _required(path_values, "input_html", "paths")),
        parsed_reviews_snapshot=_resolved(base, path_values.get("parsed_reviews_snapshot")),
        work_dir=_resolved(base, _required(path_values, "work_dir", "paths")),
        snapshot_dir=_resolved(base, _required(path_values, "snapshot_dir", "paths")),
        pubmed_abstracts=_resolved(base, _required(path_values, "pubmed_abstracts", "paths")),
        pubmed_mesh_terms=_resolved(base, _required(path_values, "pubmed_mesh_terms", "paths")),
        mesh_descriptors=_resolved(base, _required(path_values, "mesh_descriptors", "paths")),
        openalex_works=_resolved(base, _required(path_values, "openalex_works", "paths")),
        verified_pdf_direct=_resolved(base, _required(path_values, "verified_pdf_direct", "paths")),
        verified_pdf_high=_resolved(base, _required(path_values, "verified_pdf_high", "paths")),
        verified_pdf_medium=_resolved(base, path_values.get("verified_pdf_medium")),
        who_html_dir=_resolved(base, _required(path_values, "who_html_dir", "paths")),
        who_manifest=_resolved(base, _required(path_values, "who_manifest", "paths")),
        pdf_store_dir=_resolved(base, _required(path_values, "pdf_store_dir", "paths")),
        legacy_dir=_resolved(base, path_values.get("legacy_dir", "legacy")),
    )

    config = PipelineConfig(
        config_path=config_path,
        paths=paths,
        categories=categories,
        max_publication_year=int(selection.get("max_publication_year", 2026)),
        require_one_to_one_publication_links=bool(
            behavior.get(
                "require_one_to_one_publication_links",
                selection.get("require_one_to_one_publication_links", True),
            )
        ),
        jaccard_threshold=float(behavior.get("jaccard_threshold", 0.5)),
        include_high_confidence_pdf_recovery=bool(
            behavior.get("include_high_confidence_pdf_recovery", True)
        ),
        require_complete_snapshot=bool(behavior.get("require_complete_snapshot", True)),
        network=Network(
            requests_per_second=float(network_values.get("requests_per_second", 4.0)),
            per_host_requests_per_second=float(
                network_values.get("per_host_requests_per_second", 0.5)
            ),
            workers=int(network_values.get("workers", 8)),
            retries=int(network_values.get("retries", 2)),
            timeout_seconds=float(network_values.get("timeout_seconds", 60.0)),
        ),
        pdf_download=PdfDownload(
            store_id=str(
                pdf_download_values.get(
                    "store_id", "cochrane-thesis-public-pdfs-v1"
                )
            ),
            require_external_volume=bool(
                pdf_download_values.get("require_external_volume", True)
            ),
            public_urls_only=bool(
                pdf_download_values.get("public_urls_only", True)
            ),
            min_pdf_size_bytes=int(
                float(pdf_download_values.get("min_pdf_size_kb", 1)) * 1024
            ),
            max_pdf_size_bytes=int(
                float(pdf_download_values.get("max_pdf_size_mb", 250))
                * 1024
                * 1024
            ),
            reserve_free_space_bytes=int(
                float(pdf_download_values.get("reserve_free_space_gb", 20))
                * 1024
                * 1024
                * 1024
            ),
            estimated_pdf_size_bytes=int(
                float(pdf_download_values.get("estimated_pdf_size_mb", 4.2))
                * 1024
                * 1024
            ),
            workers=int(pdf_download_values.get("workers", 8)),
            requests_per_second=float(
                pdf_download_values.get("requests_per_second", 6.0)
            ),
            per_host_requests_per_second=float(
                pdf_download_values.get("per_host_requests_per_second", 1.5)
            ),
            retries=int(pdf_download_values.get("retries", 2)),
            timeout_seconds=float(
                pdf_download_values.get("timeout_seconds", 60.0)
            ),
            html_redirect_limit=int(
                pdf_download_values.get("html_redirect_limit", 3)
            ),
        ),
        raw=raw,
    )
    if not 0 < config.jaccard_threshold <= 1:
        raise ValueError("[pipeline].jaccard_threshold must be in (0, 1]")
    if config.network.workers <= 0 or config.network.requests_per_second <= 0:
        raise ValueError("Network workers and requests_per_second must be positive")
    if not config.pdf_download.store_id.strip():
        raise ValueError("[pdf_download].store_id must not be empty")
    if not config.pdf_download.public_urls_only:
        raise ValueError(
            "[pdf_download].public_urls_only must be true; paid OpenAlex downloads "
            "are intentionally unsupported"
        )
    if (
        config.pdf_download.workers <= 0
        or config.pdf_download.requests_per_second <= 0
        or config.pdf_download.per_host_requests_per_second <= 0
    ):
        raise ValueError("PDF download workers and request rates must be positive")
    if config.pdf_download.retries < 0 or config.pdf_download.timeout_seconds <= 0:
        raise ValueError("PDF download retries/timeout settings are invalid")
    if not (
        0
        < config.pdf_download.min_pdf_size_bytes
        < config.pdf_download.max_pdf_size_bytes
    ):
        raise ValueError("PDF minimum size must be positive and below maximum size")
    return config
