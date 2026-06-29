from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterable, Iterator


EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"


def iter_review_json_files(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.glob("*.json")
        if path.name != "_batch_summary.json"
    )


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


def iter_publications(input_dir: Path) -> Iterator[dict[str, Any]]:
    for path in iter_review_json_files(input_dir):
        data = json.loads(path.read_text(encoding="utf-8"))
        for study_index, study in enumerate(data.get("studies", [])):
            for publication_index, publication in enumerate(study.get("publications", [])):
                yield {
                    "source_file": path.name,
                    "study_index": study_index,
                    "publication_index": publication_index,
                    "publication": publication,
                }


def collect_pmid_publication_index(
    input_dir: Path,
    limit_pmids: int | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    pmid_index: dict[str, dict[str, Any]] = {}
    stats = {
        "publication_records_seen": 0,
        "publications_with_pmid": 0,
    }

    for item in iter_publications(input_dir):
        stats["publication_records_seen"] += 1
        publication = item["publication"]
        pmid = str(publication.get("pmid") or "").strip()
        if not pmid:
            continue

        stats["publications_with_pmid"] += 1
        if limit_pmids is not None and pmid not in pmid_index and len(pmid_index) >= limit_pmids:
            continue

        entry = pmid_index.setdefault(
            pmid,
            {
                "pmid": pmid,
                "occurrence_count": 0,
                "occurrences": [],
            },
        )
        entry["occurrence_count"] += 1
        entry["occurrences"].append(
            {
                "source_file": item["source_file"],
                "study_index": item["study_index"],
                "publication_index": item["publication_index"],
                "source_section": publication.get("source_section"),
                "source_type": publication.get("source_type"),
                "title": publication.get("title"),
                "year": publication.get("year"),
                "journal": publication.get("journal"),
                "doi": publication.get("doi"),
            }
        )

    stats["unique_pmids"] = len(pmid_index)
    return pmid_index, stats


def write_jsonl(path: Path, records: Iterable[dict[str, Any]], mode: str = "w") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode, encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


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


def compact_jsonl_by_key(path: Path, key: str, drop_errors: bool) -> None:
    if not path.exists():
        return

    records_by_key = {}
    for record in read_jsonl(path):
        value = str(record.get(key) or "").strip()
        if not value:
            continue
        if drop_errors and record.get("fetch_error"):
            continue
        records_by_key[value] = record

    temp_path = path.with_suffix(f"{path.suffix}.tmp")
    write_jsonl(temp_path, records_by_key.values())
    temp_path.replace(path)


def completed_pmids(path: Path, retry_errors: bool) -> set[str]:
    done = set()
    for record in read_jsonl(path):
        pmid = str(record.get("pmid") or "").strip()
        if not pmid:
            continue
        if retry_errors and record.get("fetch_error"):
            continue
        done.add(pmid)
    return done


def completed_descriptor_uis(path: Path, retry_errors: bool) -> set[str]:
    done = set()
    for record in read_jsonl(path):
        descriptor_ui = str(record.get("descriptor_ui") or "").strip()
        if not descriptor_ui:
            continue
        if retry_errors and record.get("fetch_error"):
            continue
        done.add(descriptor_ui)
    return done


def descriptor_uis_from_mesh_terms(path: Path) -> set[str]:
    descriptor_uis = set()
    for record in read_jsonl(path):
        for mesh_term in record.get("mesh_terms", []):
            descriptor_ui = mesh_term.get("descriptor_ui")
            if descriptor_ui:
                descriptor_uis.add(descriptor_ui)
    return descriptor_uis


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


def request_bytes(
    endpoint: str,
    params: dict[str, str],
    tool: str,
    rate_limiter: RateLimiter,
    retries: int,
) -> bytes:
    url = f"{endpoint}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": f"{tool}/1.0"})
    last_error: Exception | None = None

    for attempt in range(retries + 1):
        rate_limiter.wait()
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                return response.read()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if attempt >= retries:
                break
            time.sleep(min(60, 2**attempt))

    raise RuntimeError(f"Request failed after {retries + 1} attempts: {last_error}")


def request_json(
    endpoint: str,
    params: dict[str, str],
    tool: str,
    rate_limiter: RateLimiter,
    retries: int,
) -> dict[str, Any]:
    return json.loads(request_bytes(endpoint, params, tool, rate_limiter, retries).decode("utf-8"))


def eutils_params(
    base: dict[str, str],
    tool: str,
    email: str | None,
    api_key: str | None,
) -> dict[str, str]:
    params = {**base, "tool": tool}
    if email:
        params["email"] = email
    if api_key:
        params["api_key"] = api_key
    return params


def text_or_none(element: ET.Element | None) -> str | None:
    if element is None or element.text is None:
        return None
    text = element.text.strip()
    return text or None


def parse_pubmed_mesh_xml(xml_bytes: bytes) -> dict[str, dict[str, Any]]:
    root = ET.fromstring(xml_bytes)
    records = {}

    for article in root.findall(".//PubmedArticle"):
        medline_citation = article.find("MedlineCitation")
        if medline_citation is None:
            continue

        pmid = text_or_none(medline_citation.find("PMID"))
        if not pmid:
            continue

        mesh_terms = []
        for mesh_heading in medline_citation.findall("./MeshHeadingList/MeshHeading"):
            descriptor = mesh_heading.find("DescriptorName")
            qualifiers = [
                {
                    "ui": qualifier.attrib.get("UI"),
                    "name": text_or_none(qualifier),
                    "major_topic": qualifier.attrib.get("MajorTopicYN") == "Y",
                }
                for qualifier in mesh_heading.findall("QualifierName")
            ]

            mesh_terms.append(
                {
                    "descriptor_ui": descriptor.attrib.get("UI") if descriptor is not None else None,
                    "descriptor_name": text_or_none(descriptor),
                    "major_topic": (
                        descriptor.attrib.get("MajorTopicYN") == "Y"
                        if descriptor is not None
                        else False
                    ),
                    "qualifiers": qualifiers,
                }
            )

        records[pmid] = {
            "pmid": pmid,
            "fetched_at_epoch": int(time.time()),
            "citation_status": medline_citation.attrib.get("Status"),
            "has_mesh_terms": bool(mesh_terms),
            "mesh_terms": mesh_terms,
        }

    return records


def fetch_pubmed_mesh_batch(
    pmids: list[str],
    tool: str,
    email: str | None,
    api_key: str | None,
    rate_limiter: RateLimiter,
    retries: int,
) -> list[dict[str, Any]]:
    params = eutils_params(
        {
            "db": "pubmed",
            "id": ",".join(pmids),
            "retmode": "xml",
        },
        tool,
        email,
        api_key,
    )
    parsed = parse_pubmed_mesh_xml(
        request_bytes(EFETCH_URL, params, tool, rate_limiter, retries)
    )
    records = []
    for pmid in pmids:
        records.append(
            parsed.get(
                pmid,
                {
                    "pmid": pmid,
                    "fetched_at_epoch": int(time.time()),
                    "citation_status": None,
                    "has_mesh_terms": False,
                    "mesh_terms": [],
                    "fetch_error": "PMID not found in EFetch response",
                },
            )
        )
    return records


def mesh_descriptor_ui_to_entrez_id(descriptor_ui: str) -> str | None:
    if not re.fullmatch(r"D\d{6}", descriptor_ui):
        return None
    return f"68{descriptor_ui[1:]}"


def search_mesh_entrez_id_by_descriptor_ui(
    descriptor_ui: str,
    tool: str,
    email: str | None,
    api_key: str | None,
    rate_limiter: RateLimiter,
    retries: int,
) -> str | None:
    payload = request_json(
        ESEARCH_URL,
        eutils_params(
            {
                "db": "mesh",
                "term": f"{descriptor_ui}[All Fields]",
                "retmode": "json",
                "retmax": "1",
            },
            tool,
            email,
            api_key,
        ),
        tool,
        rate_limiter,
        retries,
    )
    idlist = payload.get("esearchresult", {}).get("idlist") or []
    return str(idlist[0]) if idlist else None


def resolve_mesh_entrez_ids(
    descriptor_uis: list[str],
    tool: str,
    email: str | None,
    api_key: str | None,
    rate_limiter: RateLimiter,
    retries: int,
) -> tuple[dict[str, str], dict[str, str]]:
    entrez_id_by_descriptor_ui = {}
    errors = {}

    for descriptor_ui in descriptor_uis:
        if entrez_id := mesh_descriptor_ui_to_entrez_id(descriptor_ui):
            entrez_id_by_descriptor_ui[descriptor_ui] = entrez_id
            continue

        try:
            entrez_id = search_mesh_entrez_id_by_descriptor_ui(
                descriptor_ui,
                tool,
                email,
                api_key,
                rate_limiter,
                retries,
            )
        except Exception as exc:
            errors[descriptor_ui] = f"Descriptor ID lookup failed: {exc}"
            continue

        if entrez_id:
            entrez_id_by_descriptor_ui[descriptor_ui] = entrez_id
        else:
            errors[descriptor_ui] = "Descriptor not found in ESearch response"

    return entrez_id_by_descriptor_ui, errors


def normalize_mesh_idxlinks(idxlinks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = []
    for link in idxlinks:
        normalized.append(
            {
                "tree_number": link.get("treenum"),
                "parent_entrez_id": str(link["parent"]) if link.get("parent") else None,
                "child_entrez_ids": [str(child) for child in link.get("children", [])],
            }
        )
    return normalized


def normalize_mesh_summary(record: dict[str, Any]) -> dict[str, Any]:
    terms = record.get("ds_meshterms") or []
    idxlinks = normalize_mesh_idxlinks(record.get("ds_idxlinks") or [])
    return {
        "descriptor_ui": record.get("ds_meshui"),
        "fetched_at_epoch": int(time.time()),
        "entrez_uid": record.get("uid"),
        "record_type": record.get("ds_recordtype"),
        "preferred_term": terms[0] if terms else None,
        "entry_terms": terms[1:],
        "scope_note": record.get("ds_scopenote") or None,
        "registry_number": record.get("ds_registrynumber") or None,
        "year_introduced": record.get("ds_yearintroduced") or None,
        "entry_date": record.get("ds_entrydate") or None,
        "revision_date": record.get("ds_revisiondate") or None,
        "allowable_subheadings": record.get("ds_subheading") or [],
        "tree_numbers": [
            link["tree_number"]
            for link in idxlinks
            if link.get("tree_number")
        ],
        "tree_links": idxlinks,
        "previous_indexing": record.get("ds_previousindexing") or [],
        "see_related_entrez_ids": [str(value) for value in record.get("ds_seerelated") or []],
        "pharmacological_actions": record.get("ds_palist") or [],
        "heading_mapped_to": record.get("ds_headingmappedto") or None,
        "heading_mapped_to_list": record.get("ds_headingmappedtolist") or [],
    }


def fetch_mesh_descriptor_batch(
    descriptor_uis: list[str],
    tool: str,
    email: str | None,
    api_key: str | None,
    rate_limiter: RateLimiter,
    retries: int,
) -> list[dict[str, Any]]:
    entrez_id_by_descriptor_ui, errors = resolve_mesh_entrez_ids(
        descriptor_uis,
        tool,
        email,
        api_key,
        rate_limiter,
        retries,
    )
    if not entrez_id_by_descriptor_ui:
        return [
            {
                "descriptor_ui": descriptor_ui,
                "fetched_at_epoch": int(time.time()),
                "fetch_error": errors.get(
                    descriptor_ui,
                    "Descriptor has no resolvable Entrez ID",
                ),
            }
            for descriptor_ui in descriptor_uis
        ]

    params = eutils_params(
        {
            "db": "mesh",
            "id": ",".join(entrez_id_by_descriptor_ui.values()),
            "retmode": "json",
        },
        tool,
        email,
        api_key,
    )
    payload = request_json(ESUMMARY_URL, params, tool, rate_limiter, retries)
    result = payload.get("result", {})
    records = {}
    for uid in result.get("uids", []):
        record = result.get(uid)
        if not isinstance(record, dict) or not record.get("ds_meshui"):
            continue
        records[record["ds_meshui"]] = normalize_mesh_summary(record)

    return [
        records.get(
            descriptor_ui,
            {
                "descriptor_ui": descriptor_ui,
                "fetched_at_epoch": int(time.time()),
                "fetch_error": errors.get(
                    descriptor_ui,
                    "Descriptor not found in ESummary response",
                ),
            },
        )
        for descriptor_ui in descriptor_uis
    ]


def summarize_mesh_terms(mesh_terms_path: Path) -> dict[str, int]:
    stats = {
        "pmid_records_written": 0,
        "pmid_records_with_mesh_terms": 0,
        "pmid_records_without_mesh_terms": 0,
        "pmid_records_with_fetch_error": 0,
        "mesh_assignments": 0,
        "major_topic_assignments": 0,
    }
    for record in read_jsonl(mesh_terms_path):
        stats["pmid_records_written"] += 1
        stats["mesh_assignments"] += len(record.get("mesh_terms", []))
        stats["major_topic_assignments"] += sum(
            1
            for mesh_term in record.get("mesh_terms", [])
            if mesh_term.get("major_topic")
        )
        if record.get("fetch_error"):
            stats["pmid_records_with_fetch_error"] += 1
        elif record.get("has_mesh_terms"):
            stats["pmid_records_with_mesh_terms"] += 1
        else:
            stats["pmid_records_without_mesh_terms"] += 1
    return stats


def write_summary(
    summary_path: Path,
    payload: dict[str, Any],
) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )


def default_requests_per_second(api_key: str | None) -> float:
    return 9.0 if api_key else 2.5


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch PubMed article MeSH terms for all locally extracted publication PMIDs."
    )
    parser.add_argument(
        "--input-dir",
        default=".cache/cochrane_study_json_data",
        type=Path,
        help="Directory containing parsed Cochrane study JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        default=".cache/pubmed_mesh_terms",
        type=Path,
        help="Directory for JSONL outputs and summary.",
    )
    parser.add_argument(
        "--batch-size",
        default=200,
        type=int,
        help="PMIDs/descriptors per EFetch or ESummary request.",
    )
    parser.add_argument(
        "--requests-per-second",
        type=float,
        help="Throttle for all NCBI E-utility requests. Defaults to 2.5 without API key, 9 with one.",
    )
    parser.add_argument(
        "--retries",
        default=4,
        type=int,
        help="Retries per failed network request.",
    )
    parser.add_argument(
        "--limit-pmids",
        type=int,
        help="Optional cap for test runs. Omit for the full corpus.",
    )
    parser.add_argument(
        "--tool",
        default="master_thesis_pubmed_mesh_harvester",
        help="NCBI E-utilities tool name.",
    )
    parser.add_argument(
        "--email",
        default=os.environ.get("NCBI_EMAIL"),
        help="NCBI contact email. Defaults to NCBI_EMAIL.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("NCBI_API_KEY"),
        help="Optional NCBI API key. Defaults to NCBI_API_KEY.",
    )
    parser.add_argument(
        "--descriptor-summaries",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Also fetch de-duplicated MeSH descriptor metadata with ESummary.",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Retry records already present in JSONL outputs with fetch_error.",
    )
    parser.add_argument(
        "--allow-missing-email",
        action="store_true",
        help="Allow network requests without an email. Use only for small tests.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Read local files and print/write no network data.",
    )
    parser.add_argument(
        "--compact-only",
        action="store_true",
        help="Compact existing JSONL outputs and remove error rows when used with --retry-errors.",
    )
    return parser


def main() -> None:
    load_env_file(Path(".env"))
    args = build_arg_parser().parse_args()
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    if not args.email and not args.allow_missing_email and not args.dry_run and not args.compact_only:
        raise SystemExit(
            "Set NCBI_EMAIL or pass --email before running. "
            "For a tiny test only, use --allow-missing-email."
        )

    output_dir = args.output_dir
    index_path = output_dir / "pmid_publication_index.jsonl"
    mesh_terms_path = output_dir / "mesh_terms_by_pmid.jsonl"
    descriptors_path = output_dir / "mesh_descriptors.jsonl"
    summary_path = output_dir / "summary.json"

    pmid_index, source_stats = collect_pmid_publication_index(
        args.input_dir,
        args.limit_pmids,
    )
    pmids = sorted(pmid_index)
    if not args.dry_run:
        write_jsonl(index_path, (pmid_index[pmid] for pmid in pmids))
        compact_jsonl_by_key(mesh_terms_path, "pmid", args.retry_errors)
        compact_jsonl_by_key(descriptors_path, "descriptor_ui", args.retry_errors)

    rps = args.requests_per_second or default_requests_per_second(args.api_key)
    rate_limiter = RateLimiter(rps)
    done_pmids = completed_pmids(mesh_terms_path, args.retry_errors)
    pending_pmids = [pmid for pmid in pmids if pmid not in done_pmids]

    print(f"publication_records_seen={source_stats['publication_records_seen']}")
    print(f"publications_with_pmid={source_stats['publications_with_pmid']}")
    print(f"unique_pmids_selected={len(pmids)}")
    print(f"pmids_already_fetched={len(done_pmids)}")
    print(f"pmids_pending={len(pending_pmids)}")
    print(f"requests_per_second={rps}")

    if args.dry_run or args.compact_only:
        return

    for batch_number, pmid_batch in enumerate(batched(pending_pmids, args.batch_size), start=1):
        try:
            records = fetch_pubmed_mesh_batch(
                pmid_batch,
                args.tool,
                args.email,
                args.api_key,
                rate_limiter,
                args.retries,
            )
        except Exception as exc:
            records = [
                {
                    "pmid": pmid,
                    "fetched_at_epoch": int(time.time()),
                    "citation_status": None,
                    "has_mesh_terms": False,
                    "mesh_terms": [],
                    "fetch_error": str(exc),
                }
                for pmid in pmid_batch
            ]

        write_jsonl(mesh_terms_path, records, mode="a")
        if batch_number % 25 == 0:
            print(f"pmid_batches_completed={batch_number}")

    descriptor_uis = sorted(descriptor_uis_from_mesh_terms(mesh_terms_path))
    done_descriptors = completed_descriptor_uis(descriptors_path, args.retry_errors)
    pending_descriptors = [
        descriptor_ui
        for descriptor_ui in descriptor_uis
        if descriptor_ui not in done_descriptors
    ]

    if args.descriptor_summaries:
        for batch_number, descriptor_batch in enumerate(
            batched(pending_descriptors, args.batch_size),
            start=1,
        ):
            try:
                records = fetch_mesh_descriptor_batch(
                    descriptor_batch,
                    args.tool,
                    args.email,
                    args.api_key,
                    rate_limiter,
                    args.retries,
                )
            except Exception as exc:
                records = [
                    {
                        "descriptor_ui": descriptor_ui,
                        "fetched_at_epoch": int(time.time()),
                        "fetch_error": str(exc),
                    }
                    for descriptor_ui in descriptor_batch
                ]

            write_jsonl(descriptors_path, records, mode="a")
            if batch_number % 25 == 0:
                print(f"descriptor_batches_completed={batch_number}")

    mesh_stats = summarize_mesh_terms(mesh_terms_path)
    summary = {
        "created_at_epoch": int(time.time()),
        "input_dir": str(args.input_dir),
        "output_dir": str(output_dir),
        "paths": {
            "pmid_publication_index": str(index_path),
            "mesh_terms_by_pmid": str(mesh_terms_path),
            "mesh_descriptors": str(descriptors_path),
            "summary": str(summary_path),
        },
        "source_stats": source_stats,
        "run_config": {
            "batch_size": args.batch_size,
            "requests_per_second": rps,
            "descriptor_summaries": args.descriptor_summaries,
            "limit_pmids": args.limit_pmids,
            "api_key_used": bool(args.api_key),
            "email_supplied": bool(args.email),
        },
        "fetch_stats": {
            **mesh_stats,
            "unique_descriptor_uis_seen": len(descriptor_uis),
            "descriptor_summaries_written": len(completed_descriptor_uis(descriptors_path, False)),
        },
        "schema_notes": {
            "mesh_terms_by_pmid": (
                "One row per unique PMID. major_topic is article-specific and comes from "
                "PubMed MeshHeading/DescriptorName MajorTopicYN."
            ),
            "pmid_publication_index": (
                "One row per unique PMID, with all local publication occurrences that share it."
            ),
            "mesh_descriptors": (
                "Optional de-duplicated MeSH descriptor metadata for descriptor UIs observed "
                "in mesh_terms_by_pmid. These are not all MeSH descriptors."
            ),
        },
    }
    write_summary(summary_path, summary)

    print(f"wrote_index={index_path}")
    print(f"wrote_mesh_terms={mesh_terms_path}")
    print(f"wrote_descriptors={descriptors_path}")
    print(f"wrote_summary={summary_path}")


if __name__ == "__main__":
    main()
