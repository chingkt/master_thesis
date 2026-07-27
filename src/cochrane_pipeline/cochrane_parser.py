from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from bs4 import BeautifulSoup


@dataclass
class RiskOfBiasEntry:
    domain: str
    judgement: Optional[str] = None
    support: Optional[str] = None


@dataclass
class StudyCharacteristics:
    methods_raw: Optional[str] = None
    participants_raw: Optional[str] = None
    interventions_raw: Optional[str] = None
    outcomes_raw: Optional[str] = None
    notes_raw: Optional[str] = None
    risk_of_bias: list[RiskOfBiasEntry] = field(default_factory=list)


@dataclass
class Publication:
    source_section: str
    relationship_type: Optional[str]
    source_type: Optional[str]
    title: Optional[str]
    authors_raw: Optional[str]
    authors: list[str] = field(default_factory=list)
    journal: Optional[str] = None
    year: Optional[int] = None
    volume: Optional[str] = None
    issue: Optional[str] = None
    pages: Optional[str] = None
    publisher: Optional[str] = None
    city: Optional[str] = None
    pmid: Optional[str] = None
    doi: Optional[str] = None
    pubmed_url: Optional[str] = None
    doi_url: Optional[str] = None
    google_scholar_url: Optional[str] = None
    abstract: Optional[str] = None
    citation_text: Optional[str] = None


@dataclass
class Study:
    short_name: str
    canonical_key: str
    source_section: str
    included_in_review: bool
    relationship_type: Optional[str] = None
    status_of_study: Optional[str] = None
    number_of_participants: Optional[str] = None
    countries: Optional[list[str]] = None
    duration: Optional[str] = None
    comparison: Optional[str] = None
    trial_registration_id: Optional[str] = None
    isrctn: Optional[str] = None
    trialist_contact_details: Optional[str] = None
    characteristics: StudyCharacteristics = field(default_factory=StudyCharacteristics)
    publications: list[Publication] = field(default_factory=list)


@dataclass
class ReviewMetadata:
    title: Optional[str]
    doi: Optional[str]
    source_html_file: Optional[str] = None


@dataclass
class ReviewStudyCollection:
    review: ReviewMetadata
    studies: list[Study] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def clean_text(value: str | None) -> Optional[str]:
    if value is None:
        return None
    value = value.replace("\xa0", " ")
    value = re.sub(r"\s+", " ", value)
    value = value.strip(" .;\n\t")
    return value or None


def fragment_text(fragment: str) -> Optional[str]:
    return clean_text(BeautifulSoup(fragment, "html.parser").get_text(" ", strip=True))


def canonicalize_study_name(name: str) -> str:
    name = re.sub(r"\s*\{[^}]+\}.*$", "", name)
    name = clean_text(name) or ""
    return name.lower()


def split_study_title_and_relationship(
    raw_title: str,
) -> tuple[str, Optional[str], Optional[str]]:
    title = clean_text(raw_title) or ""
    relationship_match = re.search(r"\{([^}]+)\}", title)
    relationship_type = clean_text(relationship_match.group(1)) if relationship_match else None
    if relationship_match:
        short_name = clean_text(title[: relationship_match.start()]) or title
        trailing_evidence = clean_text(title[relationship_match.end() :])
    else:
        short_name = title
        trailing_evidence = None
    return short_name, relationship_type, trailing_evidence


def derive_comparison(interventions_raw: Optional[str]) -> Optional[str]:
    if not interventions_raw:
        return None

    text = interventions_raw.lower()
    if "compared with control" in text:
        left = re.split(r"compared with control group\.?", interventions_raw, flags=re.I)[0]
        left = clean_text(left)
        if left:
            left = re.sub(r"^(women|participants)\s+who\s+received\s+", "", left, flags=re.I)
            return f"{left} vs control"
        return "intervention vs control"
    if "to act as controls" in text:
        left = re.split(r",?\s*or to act as controls\.?", interventions_raw, flags=re.I)[0]
        left = re.sub(
            r"^participants were allocated either to receive\s+",
            "",
            clean_text(left) or "",
            flags=re.I,
        )
        return f"{left} vs control" if left else "intervention vs control"
    return None


def _extract_rows_from_characteristics_body(body_html: str) -> Iterable[list[str]]:
    row_pattern = re.compile(r"<tr>(.*?)</tr>", re.S)
    cell_pattern = re.compile(r"<td[^>]*>(.*?)</td>", re.S)
    for row_html in row_pattern.findall(body_html):
        cells = [fragment_text(cell_html) for cell_html in cell_pattern.findall(row_html)]
        cleaned_cells = [cell for cell in cells if cell]
        if cleaned_cells:
            yield cleaned_cells


def _characteristics_section_fragments(
    html: str, section_classes: tuple[str, ...]
) -> Iterable[str]:
    for section_class in section_classes:
        pattern = re.compile(
            r'<section[^>]*class="[^"]*\b'
            + re.escape(section_class)
            + r'\b[^"]*"[^>]*>(.*?)</section>',
            re.S,
        )
        yield from pattern.findall(html)


def parse_characteristics_tables(
    html: str, *, section_classes: tuple[str, ...]
) -> dict[str, StudyCharacteristics]:
    table_pattern = re.compile(
        r'<div class="table" id="[^"]*">\s*<table>\s*'
        r'<div class="table-heading"><span class="table-label"></span>'
        r'\s*<span class="table-title">(.*?)</span></div>\s*'
        r'<tbody>(.*?)</tbody>\s*</table>\s*</div>',
        re.S,
    )

    parsed: dict[str, StudyCharacteristics] = {}
    for section_html in _characteristics_section_fragments(
        html, section_classes
    ):
        for raw_title, body_html in table_pattern.findall(section_html):
            short_name = clean_text(fragment_text(raw_title)) or ""
            if not short_name:
                continue
            characteristics = StudyCharacteristics()
            for cells in _extract_rows_from_characteristics_body(body_html):
                if len(cells) == 2:
                    label, value = cells
                    label_key = label.lower()
                    if label_key == "methods":
                        characteristics.methods_raw = value
                    elif label_key == "participants":
                        characteristics.participants_raw = value
                    elif label_key == "interventions":
                        characteristics.interventions_raw = value
                    elif label_key == "outcomes":
                        characteristics.outcomes_raw = value
                    elif label_key == "notes":
                        characteristics.notes_raw = value
                elif len(cells) >= 3 and cells[0].lower() != "bias":
                    characteristics.risk_of_bias.append(
                        RiskOfBiasEntry(
                            domain=cells[0],
                            judgement=cells[1] if len(cells) > 1 else None,
                            support=cells[2] if len(cells) > 2 else None,
                        )
                    )
            parsed[canonicalize_study_name(short_name)] = characteristics
    return parsed


def _find_block_starts(html: str, section_class: str) -> list[int]:
    pattern = re.compile(fr'<div class="bibliographies {re.escape(section_class)}"')
    return [match.start() for match in pattern.finditer(html)]


def _slice_reference_blocks(html: str, section_class: str) -> list[str]:
    starts = _find_block_starts(html, section_class)
    if not starts:
        return []

    next_block_pattern = re.compile(
        r'<div class="bibliographies (?:references_includedStudies|references_excludedStudies|references_additionalReferences)"'
        r'|<section class="characteristicStudies"'
        r'|<div class="footer-wrapper"',
        re.S,
    )

    blocks: list[str] = []
    for index, start in enumerate(starts):
        if index + 1 < len(starts):
            end = starts[index + 1]
        else:
            next_match = next_block_pattern.search(html, start + 1)
            end = next_match.start() if next_match else len(html)
        blocks.append(html[start:end])
    return blocks


def _extract_anchor_href(citation_node: BeautifulSoup, label: str) -> Optional[str]:
    anchor = citation_node.find("a", string=re.compile(label, re.I))
    if anchor and anchor.get("href"):
        return clean_text(anchor["href"])
    for anchor in citation_node.find_all("a", href=True):
        text = clean_text(anchor.get_text(" ", strip=True)) or ""
        if re.search(label, text, re.I):
            return clean_text(anchor["href"])
    return None


def _extract_pre_title_text(citation_node: BeautifulSoup, title_node: Optional[BeautifulSoup]) -> Optional[str]:
    if title_node is None:
        return None

    parts: list[str] = []
    for child in citation_node.children:
        if child == title_node:
            break
        text = child.get_text(" ", strip=True) if hasattr(child, "get_text") else str(child)
        if text:
            parts.append(text)

    authors_raw = clean_text(" ".join(parts))
    if authors_raw and authors_raw.endswith("."):
        authors_raw = authors_raw[:-1].strip()
    return authors_raw


def _extract_post_title_text(citation_node: BeautifulSoup, title_node: Optional[BeautifulSoup]) -> Optional[str]:
    if title_node is None:
        return None

    parts: list[str] = []
    for sibling in title_node.next_siblings:
        if getattr(sibling, "name", None) == "ul":
            break
        text = sibling.get_text(" ", strip=True) if hasattr(sibling, "get_text") else str(sibling)
        if text:
            parts.append(text)
    return clean_text(" ".join(parts))


def _split_authors(authors_raw: Optional[str]) -> list[str]:
    if not authors_raw:
        return []
    return [author.strip() for author in authors_raw.split(",") if author.strip()]


def _parse_year(source_text: Optional[str], fallback_node: Optional[BeautifulSoup]) -> Optional[int]:
    if fallback_node:
        year_text = clean_text(fallback_node.get_text(" ", strip=True))
        if year_text and year_text.isdigit():
            return int(year_text)
    if not source_text:
        return None
    match = re.search(r"\b(18|19|20)\d{2}\b", source_text)
    if match:
        return int(match.group(0))
    return None


def _parse_journal_source_fields(source_text: Optional[str]) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    if not source_text:
        return None, None, None, None

    normalized = source_text.replace("‐", "-").replace("–", "-").replace("—", "-")
    match = re.search(
        r"^(?P<journal>.+?)\s+(?P<year>\d{4})\s*;\s*(?P<volume>[^:(;]+?)"
        r"(?:\((?P<issue>[^)]+)\))?\s*:\s*(?P<pages>[A-Za-z0-9\-]+)$",
        normalized,
    )
    if match:
        return (
            clean_text(match.group("journal")),
            clean_text(match.group("volume")),
            clean_text(match.group("issue")),
            clean_text(match.group("pages")),
        )

    match = re.search(
        r"^(?P<journal>.+?)\s+(?P<year>\d{4})\s*;\s*(?:Vol\.\s*)?(?P<volume>\d+)"
        r"(?:,\s*issue\s*(?P<issue>[^:]+))?\s*:\s*(?P<pages>[A-Za-z0-9\-]+)",
        normalized,
        re.I,
    )
    if match:
        return (
            clean_text(match.group("journal")),
            clean_text(match.group("volume")),
            clean_text(match.group("issue")),
            clean_text(match.group("pages")),
        )

    year_match = re.search(r"\b(18|19|20)\d{2}\b", normalized)
    if not year_match:
        return clean_text(normalized), None, None, None

    journal = clean_text(normalized[: year_match.start()])
    tail = clean_text(normalized[year_match.end() :]) or ""
    volume = issue = pages = None
    tail_match = re.search(r"^;?\s*(?P<volume>[^:(;]+?)?(?:\((?P<issue>[^)]+)\))?\s*:\s*(?P<pages>[A-Za-z0-9\-]+)$", tail)
    if tail_match:
        volume = clean_text(tail_match.group("volume"))
        issue = clean_text(tail_match.group("issue"))
        pages = clean_text(tail_match.group("pages"))
    return journal, volume, issue, pages


def _parse_book_source_fields(source_text: Optional[str], year: Optional[int]) -> tuple[Optional[str], Optional[str]]:
    if not source_text:
        return None, None

    normalized = source_text.replace("‐", "-").replace("–", "-").replace("—", "-")
    if year is not None:
        normalized = re.sub(fr"\b{year}\b", "", normalized)
    normalized = normalized.strip(" ,.;")
    if ":" in normalized:
        city, publisher = normalized.split(":", 1)
        return clean_text(city), clean_text(publisher.strip(" ,.;"))
    return None, clean_text(normalized)


def parse_publication_from_citation(
    citation_html: str,
    source_section: str,
    relationship_type: Optional[str],
) -> Publication:
    soup = BeautifulSoup(citation_html, "html.parser")
    citation_node = soup.find("div")
    citation_classes = citation_node.get("class", []) if citation_node else []

    source_type = None
    if "citation-journal" in citation_classes:
        source_type = "journal_article"
    elif "citation-book" in citation_classes:
        source_type = "book_or_thesis"
    elif citation_classes:
        source_type = citation_classes[0].replace("citation-", "")

    title_node = None
    if citation_node:
        title_node = citation_node.find("span", class_="citation-title")
        if title_node is None and "citation-book" in citation_classes:
            title_node = citation_node.find("span", class_="citation")

    title = clean_text(title_node.get_text(" ", strip=True)) if title_node else None
    authors_raw = _extract_pre_title_text(citation_node, title_node) if citation_node else None
    authors = _split_authors(authors_raw)
    source_text = _extract_post_title_text(citation_node, title_node) if citation_node and title_node else None

    pub_year_node = citation_node.find("span", class_="pubYear") if citation_node else None
    year = _parse_year(source_text, pub_year_node)

    journal = volume = issue = pages = publisher = city = None
    if source_type == "book_or_thesis":
        city, publisher = _parse_book_source_fields(source_text, year)
    else:
        journal, volume, issue, pages = _parse_journal_source_fields(source_text)

    pubmed_url = _extract_anchor_href(citation_node, r"pubmed") if citation_node else None
    doi_url = _extract_anchor_href(citation_node, r"link to article|doi") if citation_node else None
    google_scholar_url = _extract_anchor_href(citation_node, r"google scholar") if citation_node else None

    pmid = None
    if pubmed_url:
        pmid_match = re.search(r"/pubmed/(\d+)", pubmed_url)
        if pmid_match:
            pmid = pmid_match.group(1)

    doi = None
    if doi_url:
        doi_match = re.search(r"doi\.org/(.+)$", doi_url)
        if doi_match:
            doi = clean_text(doi_match.group(1))

    citation_text = clean_text(citation_node.get_text(" ", strip=True)) if citation_node else None

    return Publication(
        source_section=source_section,
        relationship_type=relationship_type,
        source_type=source_type,
        title=title,
        authors_raw=authors_raw,
        authors=authors,
        journal=journal,
        year=year,
        volume=volume,
        issue=issue,
        pages=pages,
        publisher=publisher,
        city=city,
        pmid=pmid,
        doi=doi,
        pubmed_url=pubmed_url,
        doi_url=doi_url,
        google_scholar_url=google_scholar_url,
        abstract=None,
        citation_text=citation_text,
    )


def parse_reference_blocks(html: str, section_class: str, included_in_review: bool) -> dict[str, Study]:
    if section_class == "references_includedStudies":
        source_section = "included_studies"
    elif section_class == "references_excludedStudies":
        source_section = "excluded_studies"
    else:
        source_section = section_class

    parsed: dict[str, Study] = {}
    for block_html in _slice_reference_blocks(html, section_class):
        title_match = re.search(r'<h4 class="title">(.*?)</h4>', block_html, re.S)
        if not title_match:
            continue

        short_name, relationship_type, trailing_evidence = split_study_title_and_relationship(
            fragment_text(title_match.group(1)) or ""
        )
        canonical_key = canonicalize_study_name(short_name)

        study = Study(
            short_name=short_name,
            canonical_key=canonical_key,
            source_section=source_section,
            included_in_review=included_in_review,
            relationship_type=relationship_type,
            trial_registration_id=trailing_evidence,
        )

        bibliography_match = re.search(
            r'<div class="bibliography-section"[^>]*>(.*?)</div>\s*</div>\s*$',
            block_html,
            re.S,
        )
        bibliography_html = bibliography_match.group(1) if bibliography_match else ""
        bibliography_soup = BeautifulSoup(bibliography_html, "html.parser")
        citation_nodes = bibliography_soup.find_all(
            "div",
            class_=lambda value: value and any(
                entry.startswith("citation-") for entry in (value if isinstance(value, list) else [value])
            ),
        )

        for citation_node in citation_nodes:
            publication = parse_publication_from_citation(
                str(citation_node),
                source_section=source_section,
                relationship_type=relationship_type,
            )
            study.publications.append(publication)

        parsed[canonical_key] = study
    return parsed


def parse_review_metadata(html: str, source_html_file: Optional[str] = None) -> ReviewMetadata:
    publication_title_match = re.search(
        r'<h1[^>]*class="[^"]*publication-title[^"]*"[^>]*>(.*?)</h1>',
        html,
        re.S | re.I,
    )
    title = fragment_text(publication_title_match.group(1)) if publication_title_match else None

    if title is None:
        title_match = re.search(r"<title>(.*?)</title>", html, re.S | re.I)
        title = fragment_text(title_match.group(1)) if title_match else None
        if title and " | Cochrane Library" in title:
            title = title.split(" | Cochrane Library", 1)[0].strip()

    doi_match = re.search(r'data-doi="([^"]+)"', html)
    doi = clean_text(doi_match.group(1)) if doi_match else None

    return ReviewMetadata(title=title, doi=doi, source_html_file=source_html_file)


def parse_cochrane_html(html: str, source_html_file: Optional[str] = None) -> ReviewStudyCollection:
    review = ReviewMetadata(title=None, doi=None, source_html_file=source_html_file)
    review = parse_review_metadata(html, source_html_file=source_html_file)

    included_characteristics = parse_characteristics_tables(
        html,
        section_classes=("characteristicIncludedStudiesContent",),
    )
    excluded_characteristics = parse_characteristics_tables(
        html,
        section_classes=("characteristicsOfExcludedStudies",),
    )
    included_studies = parse_reference_blocks(html, "references_includedStudies", included_in_review=True)
    excluded_studies = parse_reference_blocks(html, "references_excludedStudies", included_in_review=False)

    studies_by_key: dict[str, Study] = {}
    studies_by_key.update(excluded_studies)
    studies_by_key.update(included_studies)

    for key, characteristics in excluded_characteristics.items():
        if key not in studies_by_key:
            inferred_name = clean_text(key.title()) or key
            studies_by_key[key] = Study(
                short_name=inferred_name,
                canonical_key=key,
                source_section="excluded_studies",
                included_in_review=False,
            )
        studies_by_key[key].characteristics = characteristics
        if studies_by_key[key].comparison is None:
            studies_by_key[key].comparison = derive_comparison(characteristics.interventions_raw)

    for key, characteristics in included_characteristics.items():
        if key not in studies_by_key:
            inferred_name = clean_text(key.title()) or key
            studies_by_key[key] = Study(
                short_name=inferred_name,
                canonical_key=key,
                source_section="included_studies",
                included_in_review=True,
            )
        studies_by_key[key].characteristics = characteristics
        if studies_by_key[key].comparison is None:
            studies_by_key[key].comparison = derive_comparison(characteristics.interventions_raw)

    studies = sorted(studies_by_key.values(), key=lambda study: (not study.included_in_review, study.short_name.lower()))
    return ReviewStudyCollection(review=review, studies=studies)


def parse_cochrane_html_file(input_html_path: str | Path) -> ReviewStudyCollection:
    input_path = Path(input_html_path)
    html = input_path.read_text(encoding="utf-8")
    return parse_cochrane_html(html, source_html_file=str(input_path))


def write_review_studies_json(review_data: ReviewStudyCollection, output_json_path: str | Path) -> Path:
    output_path = Path(output_json_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(review_data.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def parse_and_write_html_file(
    input_html_path: str | Path,
    output_json_path: Optional[str | Path] = None,
) -> Path:
    input_path = Path(input_html_path)
    if output_json_path is None:
        output_json_path = input_path.with_suffix(".studies.json")
    review_data = parse_cochrane_html_file(input_path)
    return write_review_studies_json(review_data, output_json_path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Parse a Cochrane HTML file into study -> publication JSON."
    )
    parser.add_argument("input_html", help="Path to the cached Cochrane HTML file")
    parser.add_argument(
        "output_json",
        nargs="?",
        help="Output JSON path. Defaults to '<input>.studies.json'.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    output_path = parse_and_write_html_file(args.input_html, args.output_json)
    print(output_path)


if __name__ == "__main__":
    main()
