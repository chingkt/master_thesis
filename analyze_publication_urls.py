from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse


URL_FIELDS = ("pubmed_url", "doi_url", "google_scholar_url")


DOI_PREFIX_PUBLISHERS = {
    "10.1001": "American Medical Association / JAMA Network",
    "10.1002": "Wiley",
    "10.1006": "Elsevier / Academic Press",
    "10.1007": "Springer",
    "10.1016": "Elsevier / ScienceDirect",
    "10.1017": "Cambridge University Press",
    "10.1037": "American Psychological Association",
    "10.1038": "Nature Portfolio / Springer Nature",
    "10.1046": "Wiley",
    "10.1055": "Thieme",
    "10.1056": "New England Journal of Medicine",
    "10.1080": "Taylor & Francis",
    "10.1089": "Mary Ann Liebert",
    "10.1093": "Oxford University Press",
    "10.1097": "Wolters Kluwer / Lippincott Williams & Wilkins",
    "10.1111": "Wiley",
    "10.1136": "BMJ",
    "10.1159": "Karger",
    "10.1161": "American Heart Association",
    "10.1176": "American Psychiatric Association Publishing",
    "10.1177": "SAGE",
    "10.1186": "BioMed Central / Springer Nature",
    "10.1192": "Royal College of Psychiatrists / Cambridge University Press",
    "10.1212": "American Academy of Neurology",
    "10.1378": "American College of Chest Physicians / CHEST",
    "10.1542": "American Academy of Pediatrics",
    "10.3109": "Informa Healthcare / Taylor & Francis",
    "10.4088": "Physicians Postgraduate Press",
    "10.4269": "Korean Academy of Medical Sciences",
    "10.7326": "American College of Physicians",
}


def likely_publisher_for_doi_prefix(prefix: str) -> str:
    return DOI_PREFIX_PUBLISHERS.get(prefix, "Unknown")


def clean_host(url: str) -> str:
    parsed = urlparse(url)
    return parsed.netloc.lower().removeprefix("www.") or "(relative)"


def iter_review_json_files(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.glob("*.json")
        if path.name != "_batch_summary.json"
    )


def analyze_publication_urls(input_dir: Path) -> dict:
    files = iter_review_json_files(input_dir)

    field_counts: Counter[str] = Counter()
    host_counts: Counter[str] = Counter()
    field_host_counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    doi_prefix_counts: Counter[str] = Counter()
    source_type_counts: Counter[str] = Counter()
    examples: dict[str, str] = {}

    publications = 0
    pubs_with_any_url = 0
    pubs_with_doi_url = 0
    pubs_with_pubmed_url = 0
    pubs_with_google_scholar_url = 0
    pubs_with_pmid = 0
    pubs_with_doi = 0
    pubs_without_any_url = 0

    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        for study in data.get("studies", []):
            for publication in study.get("publications", []):
                publications += 1
                source_type_counts[publication.get("source_type") or "(missing)"] += 1

                has_url = False
                doi = publication.get("doi")
                if doi:
                    pubs_with_doi += 1
                    prefix = str(doi).lower().split("/", 1)[0]
                    doi_prefix_counts[prefix] += 1

                if publication.get("pmid"):
                    pubs_with_pmid += 1

                for field in URL_FIELDS:
                    url = publication.get(field)
                    if not url:
                        continue

                    has_url = True
                    field_counts[field] += 1
                    host = clean_host(url)
                    host_counts[host] += 1
                    field_host_counts[field][host] += 1
                    examples.setdefault(host, url)
                    examples.setdefault(field, url)

                pubs_with_any_url += int(has_url)
                pubs_without_any_url += int(not has_url)
                pubs_with_doi_url += int(bool(publication.get("doi_url")))
                pubs_with_pubmed_url += int(bool(publication.get("pubmed_url")))
                pubs_with_google_scholar_url += int(bool(publication.get("google_scholar_url")))

    return {
        "summary": {
            "json_files": len(files),
            "publication_records": publications,
            "publications_with_any_url": pubs_with_any_url,
            "publications_without_any_url": pubs_without_any_url,
            "publications_with_doi_field": pubs_with_doi,
            "publications_with_pmid_field": pubs_with_pmid,
            "publications_with_doi_url": pubs_with_doi_url,
            "publications_with_pubmed_url": pubs_with_pubmed_url,
            "publications_with_google_scholar_url": pubs_with_google_scholar_url,
        },
        "url_fields": field_counts,
        "hosts": host_counts,
        "field_by_host": field_host_counts,
        "doi_prefixes": doi_prefix_counts,
        "source_types": source_type_counts,
        "examples": examples,
    }


def print_counter(title: str, counter: Counter[str], examples: dict[str, str], top_n: int) -> None:
    print(f"\n{title}")
    for key, count in counter.most_common(top_n):
        example = examples.get(key, "")
        print(f"{count}\t{key}\t{example}")


def print_report(result: dict, top_n: int) -> None:
    print("SUMMARY")
    for key, value in result["summary"].items():
        print(f"{key}={value}")

    print_counter("URL_FIELDS", result["url_fields"], result["examples"], top_n)
    print_counter("HOSTS", result["hosts"], result["examples"], top_n)

    print("\nFIELD_BY_HOST")
    for field in URL_FIELDS:
        print(f"[{field}]")
        for host, count in result["field_by_host"][field].most_common(top_n):
            print(f"{count}\t{host}")

    print("\nDOI_PREFIXES")
    for prefix, count in result["doi_prefixes"].most_common(top_n):
        publisher = likely_publisher_for_doi_prefix(prefix)
        print(f"{count}\t{prefix}\t{publisher}")

    print_counter("SOURCE_TYPES", result["source_types"], {}, top_n)


def counter_to_dict(counter: Counter[str]) -> dict[str, int]:
    return dict(counter.most_common())


def write_json_report(result: dict, output_path: Path) -> None:
    serializable = {
        "summary": result["summary"],
        "url_fields": counter_to_dict(result["url_fields"]),
        "hosts": counter_to_dict(result["hosts"]),
        "field_by_host": {
            field: counter_to_dict(counter)
            for field, counter in result["field_by_host"].items()
        },
        "doi_prefixes": [
            {
                "prefix": prefix,
                "count": count,
                "likely_publisher": likely_publisher_for_doi_prefix(prefix),
            }
            for prefix, count in result["doi_prefixes"].most_common()
        ],
        "source_types": counter_to_dict(result["source_types"]),
        "examples": result["examples"],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(serializable, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze publication URL/domain frequencies in parsed Cochrane study JSON files."
    )
    parser.add_argument(
        "--input-dir",
        default=".cache/cochrane_study_json_data",
        type=Path,
        help="Directory containing parsed Cochrane study JSON files.",
    )
    parser.add_argument(
        "--top-n",
        default=30,
        type=int,
        help="Number of top rows to print for each frequency table.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Optional path to write the full analysis as JSON.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    result = analyze_publication_urls(args.input_dir)
    print_report(result, args.top_n)

    if args.output_json:
        write_json_report(result, args.output_json)
        print(f"\nwrote_json={args.output_json}")


if __name__ == "__main__":
    main()
