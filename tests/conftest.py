from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pypdf import PdfWriter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cochrane_pipeline.config import PipelineConfig, load_config  # noqa: E402
from cochrane_pipeline.io import write_jsonl  # noqa: E402
from cochrane_pipeline.pdf_store import (  # noqa: E402
    download_status_path,
    initialize_pdf_store,
    pdf_relative_path,
    publication_file_manifest_path,
    verify_pdf_file,
)


FIXTURES = PROJECT_ROOT / "tests" / "fixtures"
SNAPSHOT = FIXTURES / "snapshot"


@pytest.fixture
def snapshot_config(tmp_path: Path) -> PipelineConfig:
    work_dir = tmp_path / "work"
    config_path = tmp_path / "pipeline.toml"
    config_path.write_text(
        f"""
[paths]
input_html = "{(FIXTURES / 'html').as_posix()}"
parsed_reviews_snapshot = "{(SNAPSHOT / 'parsed').as_posix()}"
work_dir = "{work_dir.as_posix()}"
snapshot_dir = "{(tmp_path / 'snapshot_manifest').as_posix()}"
pubmed_abstracts = "{(SNAPSHOT / 'abstracts.jsonl').as_posix()}"
pubmed_mesh_terms = "{(SNAPSHOT / 'mesh_terms.jsonl').as_posix()}"
mesh_descriptors = "{(SNAPSHOT / 'mesh_descriptors.jsonl').as_posix()}"
openalex_works = "{(SNAPSHOT / 'openalex.jsonl').as_posix()}"
verified_pdf_direct = "{(SNAPSHOT / 'pdf_direct.jsonl').as_posix()}"
verified_pdf_high = "{(SNAPSHOT / 'pdf_high.jsonl').as_posix()}"
verified_pdf_medium = "{(SNAPSHOT / 'pdf_medium.jsonl').as_posix()}"
who_html_dir = "{(SNAPSHOT / 'who').as_posix()}"
who_manifest = "{(SNAPSHOT / 'who_manifest.jsonl').as_posix()}"
pdf_store_dir = "{(tmp_path / 'pdf_store').as_posix()}"
legacy_dir = "{(PROJECT_ROOT / 'legacy').as_posix()}"

[pipeline]
jaccard_threshold = 0.5
include_high_confidence_pdf_recovery = true
require_complete_snapshot = true

[selection]
max_publication_year = 2026

[[selection.categories]]
id = "mental_disorders_f03"
name = "Mental disorders (F03)"
tree_prefixes = ["F03"]

[[selection.categories]]
id = "cancer"
name = "Cancer / neoplasms"
tree_prefixes = ["C04"]

[[selection.categories]]
id = "cardiovascular_diseases"
name = "Cardiovascular diseases"
tree_prefixes = ["C14"]

[[selection.categories]]
id = "infections"
name = "Infections"
tree_prefixes = ["C01"]

[network]
requests_per_second = 100.0
per_host_requests_per_second = 100.0
workers = 2
retries = 1
timeout_seconds = 2.0

[pdf_download]
store_id = "test-public-pdfs-v1"
require_external_volume = false
public_urls_only = true
min_pdf_size_kb = 1
max_pdf_size_mb = 10
estimated_pdf_size_mb = 0.01
reserve_free_space_gb = 0
workers = 2
requests_per_second = 100.0
per_host_requests_per_second = 100.0
retries = 1
timeout_seconds = 2.0
""".strip()
        + "\n",
        encoding="utf-8",
    )
    config = load_config(config_path)
    initialize_pdf_store(config)
    file_rows = []
    for pmid in ("100", "101", "102", "103", "104"):
        relative_path = pdf_relative_path(pmid)
        path = config.paths.pdf_store_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        writer.add_metadata({"/Title": f"Fixture publication {pmid} " + "x" * 2048})
        with path.open("wb") as handle:
            writer.write(handle)
        verified = verify_pdf_file(
            path,
            min_bytes=config.pdf_download.min_pdf_size_bytes,
            max_bytes=config.pdf_download.max_pdf_size_bytes,
        )
        file_rows.append(
            {
                "publication_id": f"pmid:{pmid}",
                "pmid": pmid,
                "store_id": config.pdf_download.store_id,
                "relative_path": relative_path,
                "sha256": verified["sha256"],
                "size_bytes": verified["size_bytes"],
                "page_count": verified["page_count"],
                "media_type": "application/pdf",
                "source_type": "fixture_public_url",
                "source_host": "example.org",
                "transport_type": "standard",
                "openalex_id": f"W{pmid}",
                "verification_status": "verified",
            }
        )
    write_jsonl(publication_file_manifest_path(config), file_rows)
    write_jsonl(
        download_status_path(config),
        [
            {
                "publication_id": row["publication_id"],
                "pmid": row["pmid"],
                "status": "downloaded",
                "relative_path": row["relative_path"],
            }
            for row in file_rows
        ],
    )
    return config
