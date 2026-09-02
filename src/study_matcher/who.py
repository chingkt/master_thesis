from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup


FIELD_LABELS: tuple[tuple[str, str], ...] = (
    ("Public title:", "public_title"),
    ("Scientific title:", "scientific_title"),
    ("Target sample size:", "target_sample_size"),
    ("Study type:", "study_type"),
    ("Study design:", "study_design"),
    ("Countries of recruitment", "countries"),
    ("Age minimum:", "age_minimum"),
    ("Age maximum:", "age_maximum"),
    ("Gender:", "gender"),
    ("Health Condition(s) or Problem(s) studied", "conditions"),
    ("Health Condition(s)\nor Problem(s) studied", "conditions"),
    ("Intervention(s)", "interventions"),
    ("Primary Outcome(s)", "primary_outcomes"),
    ("Secondary Outcome(s)", "secondary_outcomes"),
)

SECTION_BOUNDARIES = {
    "Register:",
    "Last refreshed on:",
    "Main ID:",
    "Date of registration:",
    "Prospective Registration:",
    "Primary sponsor:",
    "Date of first enrolment:",
    "Recruitment status:",
    "URL:",
    "Phase:",
    "Contacts",
    "Contact type:",
    "Key inclusion & exclusion criteria",
    "Inclusion criteria:",
    "Exclusion criteria:",
    "Secondary ID(s)",
    "Source(s) of Monetary Support",
    "Secondary Sponsor(s)",
    "Ethics review",
    "Results",
}


def _normalize(value: str) -> str:
    return " ".join(value.replace("\xa0", " ").split())


def parse_who_html(path: Path) -> dict[str, Any]:
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for element in soup(["script", "style", "input", "noscript"]):
        element.decompose()
    tokens = [_normalize(value) for value in soup.stripped_strings]
    tokens = [value for value in tokens if value]
    label_to_field = {_normalize(label): field for label, field in FIELD_LABELS}
    boundaries = {_normalize(value) for value in SECTION_BOUNDARIES} | set(label_to_field)
    result: dict[str, Any] = {}
    for index, token in enumerate(tokens):
        field = label_to_field.get(token)
        if not field:
            continue
        values: list[str] = []
        for value in tokens[index + 1 :]:
            if value in boundaries:
                break
            if value.casefold().startswith("disclaimer:"):
                break
            values.append(value)
        normalized = _normalize(" ".join(values))
        if normalized and field not in result:
            result[field] = normalized
    return result


def who_embedding_text(fields: dict[str, Any]) -> str:
    ordered = (
        ("Public title", "public_title"),
        ("Scientific title", "scientific_title"),
        ("Conditions", "conditions"),
        ("Interventions", "interventions"),
        ("Primary outcomes", "primary_outcomes"),
        ("Secondary outcomes", "secondary_outcomes"),
        ("Study design", "study_design"),
        ("Study type", "study_type"),
        ("Target sample size", "target_sample_size"),
        ("Countries", "countries"),
        ("Age minimum", "age_minimum"),
        ("Age maximum", "age_maximum"),
        ("Gender", "gender"),
    )
    lines = [f"{label}: {fields[key]}" for label, key in ordered if fields.get(key)]
    return "\n".join(lines)


def registration_ids_in_text(text: str) -> list[str]:
    patterns = (
        r"\bNCT\d{8}\b",
        r"\bISRCTN\d{8}\b",
        r"\bACTRN\d{14}\b",
        r"\bEUCTR\d{4}-\d{6}-\d{2}(?:-[A-Z]{2})?\b",
        r"\b(?:NTR|NL)\d{3,5}\b",
        r"\bUMIN\d{9}\b",
    )
    values = {match.group(0).upper() for pattern in patterns for match in re.finditer(pattern, text, re.I)}
    return sorted(values)
