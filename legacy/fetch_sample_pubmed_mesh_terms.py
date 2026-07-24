from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"


def iter_review_json_files(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.glob("*.json")
        if path.name != "_batch_summary.json"
    )


def sample_pmids(input_dir: Path, limit: int) -> list[dict[str, Any]]:
    seen: set[str] = set()
    samples: list[dict[str, Any]] = []

    for path in iter_review_json_files(input_dir):
        data = json.loads(path.read_text(encoding="utf-8"))
        for study in data.get("studies", []):
            for publication in study.get("publications", []):
                pmid = str(publication.get("pmid") or "").strip()
                if not pmid or pmid in seen:
                    continue

                seen.add(pmid)
                samples.append(
                    {
                        "pmid": pmid,
                        "source_file": path.name,
                        "title": publication.get("title"),
                        "year": publication.get("year"),
                        "journal": publication.get("journal"),
                    }
                )

                if len(samples) >= limit:
                    return samples

    return samples


def fetch_pubmed_xml(pmids: list[str], tool: str, email: str | None, api_key: str | None) -> bytes:
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
        "tool": tool,
    }
    if email:
        params["email"] = email
    if api_key:
        params["api_key"] = api_key

    url = f"{EFETCH_URL}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": f"{tool}/1.0"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def fetch_eutils_json(
    endpoint: str,
    params: dict[str, str],
    tool: str,
) -> dict[str, Any]:
    url = f"{endpoint}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": f"{tool}/1.0"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def text_or_none(element: ET.Element | None) -> str | None:
    if element is None or element.text is None:
        return None
    text = element.text.strip()
    return text or None


def parse_mesh_terms(xml_bytes: bytes) -> dict[str, dict[str, Any]]:
    root = ET.fromstring(xml_bytes)
    records: dict[str, dict[str, Any]] = {}

    for article in root.findall(".//PubmedArticle"):
        medline_citation = article.find("MedlineCitation")
        if medline_citation is None:
            continue

        pmid = text_or_none(medline_citation.find("PMID"))
        if not pmid:
            continue

        citation_status = medline_citation.attrib.get("Status")
        mesh_terms = []
        for mesh_heading in medline_citation.findall("./MeshHeadingList/MeshHeading"):
            descriptor = mesh_heading.find("DescriptorName")
            qualifiers = []
            for qualifier in mesh_heading.findall("QualifierName"):
                qualifiers.append(
                    {
                        "ui": qualifier.attrib.get("UI"),
                        "name": text_or_none(qualifier),
                        "major_topic": qualifier.attrib.get("MajorTopicYN") == "Y",
                    }
                )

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
            "citation_status": citation_status,
            "has_mesh_terms": bool(mesh_terms),
            "mesh_terms": mesh_terms,
        }

    return records


def mesh_descriptor_ui_to_entrez_id(descriptor_ui: str) -> str | None:
    if not re.fullmatch(r"D\d{6}", descriptor_ui):
        return None
    return f"68{descriptor_ui[1:]}"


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


def fetch_mesh_descriptor_summaries(
    descriptor_uis: list[str],
    tool: str,
    email: str | None,
    api_key: str | None,
) -> dict[str, dict[str, Any]]:
    entrez_ids = [
        entrez_id
        for descriptor_ui in descriptor_uis
        if (entrez_id := mesh_descriptor_ui_to_entrez_id(descriptor_ui))
    ]
    if not entrez_ids:
        return {}

    params = {
        "db": "mesh",
        "id": ",".join(entrez_ids),
        "retmode": "json",
        "tool": tool,
    }
    if email:
        params["email"] = email
    if api_key:
        params["api_key"] = api_key

    payload = fetch_eutils_json(ESUMMARY_URL, params, tool)
    result = payload.get("result", {})
    summaries: dict[str, dict[str, Any]] = {}

    for uid in result.get("uids", []):
        record = result.get(uid)
        if not isinstance(record, dict):
            continue

        descriptor_ui = record.get("ds_meshui")
        if not descriptor_ui:
            continue

        terms = record.get("ds_meshterms") or []
        summaries[descriptor_ui] = {
            "descriptor_ui": descriptor_ui,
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
                for link in normalize_mesh_idxlinks(record.get("ds_idxlinks") or [])
                if link.get("tree_number")
            ],
            "tree_links": normalize_mesh_idxlinks(record.get("ds_idxlinks") or []),
            "previous_indexing": record.get("ds_previousindexing") or [],
            "see_related_entrez_ids": [str(value) for value in record.get("ds_seerelated") or []],
            "pharmacological_actions": record.get("ds_palist") or [],
            "heading_mapped_to": record.get("ds_headingmappedto") or None,
            "heading_mapped_to_list": record.get("ds_headingmappedtolist") or [],
        }

    return summaries


def collect_descriptor_uis(records: dict[str, dict[str, Any]]) -> list[str]:
    descriptor_uis = {
        mesh_term["descriptor_ui"]
        for record in records.values()
        for mesh_term in record.get("mesh_terms", [])
        if mesh_term.get("descriptor_ui")
    }
    return sorted(descriptor_uis)


def add_enriched_mesh_terms(
    records: dict[str, dict[str, Any]],
    mesh_descriptors: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    enriched_records = {}
    for pmid, record in records.items():
        enriched_mesh_terms = []
        for mesh_term in record.get("mesh_terms", []):
            descriptor_ui = mesh_term.get("descriptor_ui")
            enriched_mesh_terms.append(
                {
                    **mesh_term,
                    "descriptor_summary": (
                        mesh_descriptors.get(descriptor_ui)
                        if descriptor_ui
                        else None
                    ),
                }
            )

        enriched_records[pmid] = {
            **record,
            "mesh_terms_enriched": enriched_mesh_terms,
        }

    return enriched_records


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch a small PMID sample from parsed Cochrane JSON and write PubMed MeSH terms."
    )
    parser.add_argument(
        "--input-dir",
        default=".cache/cochrane_study_json_data",
        type=Path,
        help="Directory containing parsed Cochrane study JSON files.",
    )
    parser.add_argument(
        "--output-json",
        default=".cache/sample_pubmed_mesh_terms.json",
        type=Path,
        help="Path to write sampled PMID metadata and parsed MeSH terms.",
    )
    parser.add_argument(
        "--limit",
        default=5,
        type=int,
        choices=range(1, 6),
        metavar="1-5",
        help="Number of unique PMIDs to sample.",
    )
    parser.add_argument(
        "--tool",
        default="master_thesis_mesh_sample",
        help="NCBI E-utilities tool name.",
    )
    parser.add_argument(
        "--email",
        default=os.environ.get("NCBI_EMAIL"),
        help="Optional NCBI contact email. Defaults to NCBI_EMAIL.",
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
        help="Fetch richer MeSH descriptor metadata with NCBI ESummary.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    samples = sample_pmids(args.input_dir, args.limit)
    if not samples:
        raise SystemExit(f"No PMIDs found in {args.input_dir}")

    pmids = [sample["pmid"] for sample in samples]
    xml_bytes = fetch_pubmed_xml(pmids, args.tool, args.email, args.api_key)
    fetched_records = parse_mesh_terms(xml_bytes)
    mesh_descriptor_uis = collect_descriptor_uis(fetched_records)
    mesh_descriptors = (
        fetch_mesh_descriptor_summaries(
            mesh_descriptor_uis,
            args.tool,
            args.email,
            args.api_key,
        )
        if args.descriptor_summaries
        else {}
    )
    fetched_records = add_enriched_mesh_terms(fetched_records, mesh_descriptors)

    result = {
        "created_at_epoch": int(time.time()),
        "schema_notes": {
            "major_topic": (
                "Article-specific PubMed MeshHeading MajorTopicYN value from EFetch. "
                "It belongs on each article's MeSH assignment, not on the global MeSH descriptor summary."
            ),
            "mesh_descriptors": (
                "Deduplicated descriptor metadata from NCBI MeSH ESummary, keyed by descriptor UI."
            ),
            "mesh_terms_enriched": (
                "Convenience joined view that preserves article-level major_topic and embeds descriptor metadata."
            ),
        },
        "efetch": {
            "endpoint": EFETCH_URL,
            "db": "pubmed",
            "retmode": "xml",
            "pmids": pmids,
        },
        "mesh_esummary": {
            "endpoint": ESUMMARY_URL,
            "db": "mesh",
            "retmode": "json",
            "descriptor_summary_count": len(mesh_descriptors),
        },
        "mesh_descriptors": mesh_descriptors,
        "records": [
            {
                **sample,
                "pubmed": fetched_records.get(
                    sample["pmid"],
                    {
                        "pmid": sample["pmid"],
                        "citation_status": None,
                        "has_mesh_terms": False,
                        "mesh_terms": [],
                        "fetch_error": "PMID not found in EFetch response",
                    },
                ),
            }
            for sample in samples
        ],
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"sampled_pmids={','.join(pmids)}")
    print(f"wrote_json={args.output_json}")


if __name__ == "__main__":
    main()
