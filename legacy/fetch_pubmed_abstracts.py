from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterable, Iterator


EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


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


def append_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def compact_jsonl_by_pmid(path: Path, drop_errors: bool) -> None:
    if not path.exists():
        return
    records_by_pmid = {}
    for record in read_jsonl(path):
        pmid = str(record.get("pmid") or "").strip()
        if not pmid:
            continue
        if drop_errors and record.get("fetch_error"):
            continue
        records_by_pmid[pmid] = record
    temp_path = path.with_suffix(f"{path.suffix}.tmp")
    temp_path.parent.mkdir(parents=True, exist_ok=True)
    with temp_path.open("w", encoding="utf-8") as handle:
        for record in records_by_pmid.values():
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
    temp_path.replace(path)


def iter_pmids(path: Path) -> Iterator[str]:
    seen = set()
    for record in read_jsonl(path):
        pmid = str(record.get("pmid") or "").strip()
        if not pmid or pmid in seen:
            continue
        seen.add(pmid)
        yield pmid


def completed_pmids(path: Path, retry_errors: bool) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    for record in read_jsonl(path):
        pmid = str(record.get("pmid") or "").strip()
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


def request_bytes(
    params: dict[str, str],
    tool: str,
    rate_limiter: RateLimiter,
    retries: int,
) -> bytes:
    url = f"{EFETCH_URL}?{urllib.parse.urlencode(params)}"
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


def eutils_params(
    pmids: list[str],
    tool: str,
    email: str | None,
    api_key: str | None,
) -> dict[str, str]:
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
    return params


def text_or_none(element: ET.Element | None) -> str | None:
    if element is None:
        return None
    text = " ".join("".join(element.itertext()).split())
    return text or None


def find_text(root: ET.Element, path: str) -> str | None:
    return text_or_none(root.find(path))


def publication_year(article: ET.Element) -> str | None:
    year = find_text(article, ".//Journal/JournalIssue/PubDate/Year")
    if year:
        return year
    medline_date = find_text(article, ".//Journal/JournalIssue/PubDate/MedlineDate")
    if medline_date:
        return medline_date
    return find_text(article, ".//ArticleDate/Year")


def abstract_sections(article: ET.Element) -> list[dict[str, Any]]:
    sections = []
    for abstract_text in article.findall(".//Article/Abstract/AbstractText"):
        text = text_or_none(abstract_text)
        if not text:
            continue
        sections.append(
            {
                "label": abstract_text.attrib.get("Label"),
                "nlm_category": abstract_text.attrib.get("NlmCategory"),
                "text": text,
            }
        )
    return sections


def other_abstracts(article: ET.Element) -> list[dict[str, Any]]:
    rows = []
    for other_abstract in article.findall(".//Article/OtherAbstract"):
        sections = []
        for abstract_text in other_abstract.findall("AbstractText"):
            text = text_or_none(abstract_text)
            if not text:
                continue
            sections.append(
                {
                    "label": abstract_text.attrib.get("Label"),
                    "nlm_category": abstract_text.attrib.get("NlmCategory"),
                    "text": text,
                }
            )
        if sections:
            rows.append(
                {
                    "type": other_abstract.attrib.get("Type"),
                    "language": other_abstract.attrib.get("Language"),
                    "sections": sections,
                    "text": "\n".join(section["text"] for section in sections),
                }
            )
    return rows


def parse_pubmed_abstract_xml(xml_bytes: bytes, fetched_at_epoch: int) -> list[dict[str, Any]]:
    root = ET.fromstring(xml_bytes)
    records = []
    for pubmed_article in root.findall(".//PubmedArticle"):
        medline = pubmed_article.find("MedlineCitation")
        if medline is None:
            continue
        pmid = find_text(medline, "PMID")
        if not pmid:
            continue
        article = medline.find("Article")
        if article is None:
            records.append(
                {
                    "pmid": pmid,
                    "fetched_at_epoch": fetched_at_epoch,
                    "fetch_error": "missing_article_element",
                    "has_abstract": False,
                }
            )
            continue
        sections = abstract_sections(pubmed_article)
        other = other_abstracts(pubmed_article)
        abstract_text = "\n".join(section["text"] for section in sections) or None
        records.append(
            {
                "pmid": pmid,
                "fetched_at_epoch": fetched_at_epoch,
                "fetch_error": None,
                "citation_status": medline.attrib.get("Status"),
                "article_title": find_text(article, "ArticleTitle"),
                "journal_title": find_text(article, "Journal/Title"),
                "publication_year": publication_year(article),
                "language": [
                    text
                    for text in (text_or_none(node) for node in article.findall("Language"))
                    if text
                ],
                "publication_types": [
                    {
                        "ui": node.attrib.get("UI"),
                        "name": text_or_none(node),
                    }
                    for node in article.findall("PublicationTypeList/PublicationType")
                    if text_or_none(node)
                ],
                "has_abstract": bool(abstract_text),
                "abstract_text": abstract_text,
                "abstract_sections": sections,
                "other_abstracts": other,
            }
        )
    return records


def summarize_output(path: Path, input_unique_pmids: int, started_at: float) -> dict[str, Any]:
    records = 0
    fetch_errors = 0
    records_with_abstract = 0
    records_without_abstract = 0
    for record in read_jsonl(path):
        records += 1
        if record.get("fetch_error"):
            fetch_errors += 1
        elif record.get("has_abstract"):
            records_with_abstract += 1
        else:
            records_without_abstract += 1
    return {
        "created_at_epoch": int(time.time()),
        "elapsed_seconds": round(time.monotonic() - started_at, 3),
        "counts": {
            "input_unique_pmids": input_unique_pmids,
            "records_written": records,
            "records_with_abstract": records_with_abstract,
            "records_without_abstract": records_without_abstract,
            "fetch_errors": fetch_errors,
            "remaining_pmids": max(0, input_unique_pmids - records),
        },
        "paths": {},
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch PubMed abstracts for PMID-only Cochrane records using EFetch.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(".cache/cochrane_pmid_dataset/pmid_records_by_pmid.jsonl"),
        help="JSONL containing a pmid field.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".cache/pubmed_abstracts"),
    )
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--email", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--tool", default="master_thesis_pubmed_abstract_fetcher")
    parser.add_argument("--allow-missing-email", action="store_true")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--limit-pmids", type=int, default=0)
    parser.add_argument("--requests-per-second", type=float, default=3.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-errors", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    started_at = time.monotonic()
    load_env_file(args.env_file)
    email = args.email or os.environ.get("NCBI_EMAIL") or os.environ.get("ENTREZ_EMAIL")
    api_key = args.api_key or os.environ.get("NCBI_API_KEY")
    if not email and not args.allow_missing_email:
        raise SystemExit(
            "NCBI recommends sending an email with E-utilities requests. "
            "Set NCBI_EMAIL in .env, pass --email, or use --allow-missing-email."
        )

    output_path = args.output_dir / "abstracts_by_pmid.jsonl"
    summary_path = args.output_dir / "summary.json"
    compact_jsonl_by_pmid(output_path, drop_errors=args.retry_errors)

    input_pmids = list(iter_pmids(args.input))
    if args.limit_pmids > 0:
        input_pmids = input_pmids[: args.limit_pmids]
    done = completed_pmids(output_path, retry_errors=args.retry_errors)
    pending_pmids = [pmid for pmid in input_pmids if pmid not in done]
    rate_limiter = RateLimiter(args.requests_per_second)

    batches_completed = 0
    for batch in batched(pending_pmids, args.batch_size):
        fetched_at_epoch = int(time.time())
        try:
            xml_bytes = request_bytes(
                eutils_params(batch, args.tool, email, api_key),
                args.tool,
                rate_limiter,
                args.retries,
            )
            records = parse_pubmed_abstract_xml(xml_bytes, fetched_at_epoch)
            returned_pmids = {record["pmid"] for record in records}
            for missing_pmid in sorted(set(batch) - returned_pmids, key=int):
                records.append(
                    {
                        "pmid": missing_pmid,
                        "fetched_at_epoch": fetched_at_epoch,
                        "fetch_error": "not_returned_by_efetch",
                        "has_abstract": False,
                    }
                )
        except Exception as exc:  # noqa: BLE001 - persist batch-level errors.
            records = [
                {
                    "pmid": pmid,
                    "fetched_at_epoch": fetched_at_epoch,
                    "fetch_error": str(exc),
                    "has_abstract": False,
                }
                for pmid in batch
            ]
        append_jsonl(output_path, records)
        batches_completed += 1
        if batches_completed % 10 == 0:
            print(f"batches_completed={batches_completed}")

    summary = summarize_output(output_path, len(input_pmids), started_at)
    summary["paths"] = {
        "input": str(args.input),
        "output_dir": str(args.output_dir),
        "abstracts_by_pmid": str(output_path),
        "summary": str(summary_path),
    }
    summary["run_config"] = {
        "batch_size": args.batch_size,
        "limit_pmids": args.limit_pmids,
        "requests_per_second": args.requests_per_second,
        "retries": args.retries,
        "retry_errors": args.retry_errors,
        "has_email": bool(email),
        "has_api_key": bool(api_key),
    }
    write_json(summary_path, summary)
    print(f"wrote={output_path}")
    print(f"wrote_summary={summary_path}")
    for key, value in summary["counts"].items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
