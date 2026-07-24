from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator


DEFAULT_FINAL_DATASET = Path(
    ".cache/cochrane_llm_dataset/"
    "selected_pdf_available_category_year_included_studies_dataset.json"
)
DEFAULT_PMID_OCCURRENCES = Path(
    ".cache/cochrane_pmid_dataset/pmid_publication_occurrences.jsonl"
)
DEFAULT_SOURCE_DIR = Path(".cache/cochrane_study_json_data")
DEFAULT_OUTPUT_DIR = Path(".cache/trial_registration_candidates")

CONTEXT_RE = re.compile(
    r"\b("
    r"trial|study|protocol|registration|registered|registry|registries|"
    r"clinicaltrials|clinical\s+trials|isrctn|eudract|euctr|"
    r"netherlands\s+trial\s+register|controlled-trials|who|ictrp"
    r")\b",
    re.I,
)

FAST_HINT_RE = re.compile(
    r"\b(?:NCT|ISRCTN|ACTR|ChiCTR|CTRI|DRKS|IRCT|KCT|TCTR|RBR-|"
    r"CTIS|UMIN|JapicCTI|jRCT|EUCTR|EudraCT|ITMCTR|PACTR|"
    r"UKCRN|SLCTR|HKCTR)"
    r"|\bNTR\d{4,5}\b|\bNL-OMON\d{5}\b|\bNL\d{4,5}\b"
    r"|\bMCT-\d{5}\b|\bM\d{2}-\d{3}\b"
    r"|\b\d{4}-\d{6}-\d{2}(?:[-/][A-Z]{2})?\b"
    r"|controlled-trials|clinicaltrials|"
    r"trial\s+registration|registration\s+(?:id|number)|registr(?:y|ies)",
    re.I,
)
WHITESPACE_RE = re.compile(r"\s+")

DASH_TRANSLATION = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\xa0": " ",
    }
)


@dataclass(frozen=True)
class RegistryPattern:
    registry: str
    regex: re.Pattern[str]
    normalizer: Callable[[re.Match[str]], str]
    confidence: str = "high"
    context_required: bool = False


def compact(value: str) -> str:
    return re.sub(r"[\s:._/-]+", "", value).upper()


def normalize_prefixed(prefix: str, digits_key: str) -> Callable[[re.Match[str]], str]:
    def _normalize(match: re.Match[str]) -> str:
        return f"{prefix}{match.group(digits_key)}".upper()

    return _normalize


def normalize_literal(match: re.Match[str]) -> str:
    return match.group(0).strip(" .;,)]}").upper()


def normalize_compact_literal(match: re.Match[str]) -> str:
    return compact(match.group(0))


def normalize_chictr(match: re.Match[str]) -> str:
    value = normalize_text(match.group(0)).strip(" .;,)]}")
    value = re.sub(r"\s+", "", value)
    value = value.replace(".", "-").replace("_", "-").replace("/", "-")
    return value.upper()


def normalize_euctr(match: re.Match[str]) -> str:
    suffix = match.groupdict().get("country") or ""
    return f"EUCTR{match.group('id')}{suffix}".replace("/", "-").upper()


def normalize_eudract(match: re.Match[str]) -> str:
    suffix = match.groupdict().get("country") or ""
    return f"{match.group('id')}{suffix}".replace("/", "-").upper()


REGISTRY_PATTERNS = [
    RegistryPattern(
        "ClinicalTrials.gov",
        re.compile(r"\bNCT[\s:._/-]*(?P<digits>\d{8})", re.I),
        normalize_prefixed("NCT", "digits"),
    ),
    RegistryPattern(
        "ISRCTN",
        re.compile(r"\bISRCTN[\s:._/-]*(?P<digits>\d{8})\b", re.I),
        normalize_prefixed("ISRCTN", "digits"),
    ),
    RegistryPattern(
        "ANZCTR",
        re.compile(r"\bACTR(?:N|[\s:._/-]*)(?P<digits>\d{14})\b", re.I),
        normalize_prefixed("ACTRN", "digits"),
    ),
    RegistryPattern(
        "ChiCTR",
        re.compile(
            r"\bChiCTR(?:[\s:._-]*(?:TRC|IOR|INR|IPR|POC|IIR|IOQ|OPC))?"
            r"[\s:._/-]*(?P<digits>\d{8,10})\b",
            re.I,
        ),
        normalize_chictr,
    ),
    RegistryPattern(
        "Clinical Trials Registry India",
        re.compile(r"\bCTRI[/-]\d{4}[/-]\d{2,3}[/-]\d{5,6}\b", re.I),
        normalize_literal,
    ),
    RegistryPattern(
        "DRKS",
        re.compile(r"\bDRKS[\s:._/-]*(?P<digits>\d{8})\b", re.I),
        normalize_prefixed("DRKS", "digits"),
    ),
    RegistryPattern(
        "IRCT",
        re.compile(r"\bIRCT\d{8,14}N\d+\b", re.I),
        normalize_literal,
    ),
    RegistryPattern(
        "KCT",
        re.compile(r"\bKCT\d{7}\b", re.I),
        normalize_literal,
    ),
    RegistryPattern(
        "Thai Clinical Trials Registry",
        re.compile(r"\bTCTR\d{11}\b", re.I),
        normalize_literal,
    ),
    RegistryPattern(
        "Brazilian Clinical Trials Registry",
        re.compile(r"\bRBR-[A-Z0-9]{5,8}\b", re.I),
        normalize_literal,
    ),
    RegistryPattern(
        "CTIS",
        re.compile(r"\bCTIS\d{4}-\d{6}-\d{2}-\d{2}\b", re.I),
        normalize_literal,
    ),
    RegistryPattern(
        "UMIN",
        re.compile(r"\b(?:JPRN-)?UMIN\d{9}\b", re.I),
        normalize_literal,
    ),
    RegistryPattern(
        "JapicCTI",
        re.compile(r"\b(?:JPRN-)?JapicCTI-\d{6}\b", re.I),
        normalize_literal,
    ),
    RegistryPattern(
        "jRCT",
        re.compile(r"\b(?:JPRN-)?jRCTs?\d{9,10}\b", re.I),
        normalize_literal,
    ),
    RegistryPattern(
        "EUCTR",
        re.compile(
            r"\bEUCTR[\s:_/-]*(?P<id>\d{4}-\d{6}-\d{2})(?P<country>[-/][A-Z]{2})?\b",
            re.I,
        ),
        normalize_euctr,
    ),
    RegistryPattern(
        "EudraCT",
        re.compile(r"\b(?P<id>\d{4}-\d{6}-\d{2})(?P<country>[-/][A-Z]{2})?\b", re.I),
        normalize_eudract,
        confidence="contextual",
        context_required=True,
    ),
    RegistryPattern(
        "ITMCTR",
        re.compile(r"\bITMCTR\d{10}\b", re.I),
        normalize_literal,
    ),
    RegistryPattern(
        "PACTR",
        re.compile(r"\bPACTR\d{15}\b", re.I),
        normalize_literal,
    ),
    RegistryPattern(
        "Netherlands Trial Register",
        re.compile(r"\bNTR\d{4,5}\b", re.I),
        normalize_literal,
    ),
    RegistryPattern(
        "Netherlands Trial Register",
        re.compile(r"\bNL-OMON\d{5}\b", re.I),
        normalize_literal,
    ),
    RegistryPattern(
        "Netherlands Trial Register",
        re.compile(r"\bNL\d{4,5}\b", re.I),
        normalize_literal,
        confidence="contextual",
        context_required=True,
    ),
    RegistryPattern(
        "UKCRN",
        re.compile(r"\bUKCRNID\d{4,5}\b", re.I),
        normalize_literal,
    ),
    RegistryPattern(
        "Sri Lanka Clinical Trials Registry",
        re.compile(r"\bSLCTR-\d{4}-\d{3}\b", re.I),
        normalize_literal,
    ),
    RegistryPattern(
        "Hong Kong Clinical Trials Register",
        re.compile(r"\bHKCTR-\d{4}\b", re.I),
        normalize_literal,
    ),
    RegistryPattern(
        "Controlled-trials.com",
        re.compile(r"\bM\d{2}-\d{3}\b", re.I),
        normalize_literal,
        confidence="contextual",
        context_required=True,
    ),
    RegistryPattern(
        "MetaRegister",
        re.compile(r"\bMCT-\d{5}\b", re.I),
        normalize_literal,
        confidence="contextual",
        context_required=True,
    ),
]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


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


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def study_id_from_parts(
    source_file: str,
    source_section: Any,
    review_doi: Any,
    study_index: Any,
    canonical_key: Any,
) -> str:
    parts = [source_file, source_section, review_doi, study_index, canonical_key]
    return "::".join(str(part) for part in parts if part is not None and part != "")


def normalize_text(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text.translate(DASH_TRANSLATION)).strip()


def context_for_match(text: str, start: int, end: int, radius: int = 90) -> str:
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    return text[left:right].strip()


def trace_hint_context(text: str) -> str:
    normalized_text = normalize_text(text)
    match = FAST_HINT_RE.search(normalized_text)
    if not match:
        return normalized_text[:180]
    return context_for_match(normalized_text, match.start(), match.end())


def iter_text_sources(value: Any, path: str = "study") -> Iterator[tuple[str, str]]:
    if value is None:
        return
    if isinstance(value, str):
        text = value.strip()
        if text:
            yield path, text
        return
    if isinstance(value, dict):
        for key, child in value.items():
            yield from iter_text_sources(child, f"{path}.{key}")
        return
    if isinstance(value, list):
        for index, child in enumerate(value):
            yield from iter_text_sources(child, f"{path}[{index}]")


def extract_trial_ids(text: str, source_field: str) -> list[dict[str, Any]]:
    normalized_text = normalize_text(text)
    if not FAST_HINT_RE.search(normalized_text):
        return []

    evidence = []
    for pattern in REGISTRY_PATTERNS:
        for match in pattern.regex.finditer(normalized_text):
            context = context_for_match(normalized_text, match.start(), match.end())
            if pattern.context_required and not CONTEXT_RE.search(context):
                continue
            trial_id = pattern.normalizer(match)
            evidence.append(
                {
                    "trial_registration_id": trial_id,
                    "registry": pattern.registry,
                    "confidence": pattern.confidence,
                    "source_field": source_field,
                    "raw_match": match.group(0),
                    "context": context,
                }
            )
    return evidence


def load_final_study_publication_counts(
    final_dataset_path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    payload = read_json(final_dataset_path)
    records = payload.get("records") or []
    study_pmids: defaultdict[str, set[str]] = defaultdict(set)
    study_meta: dict[str, dict[str, Any]] = {}
    all_pmids = set()
    membership_rows = 0

    for record in records:
        publication = record.get("publication") or {}
        pmid = str(publication.get("pmid") or "").strip()
        if not pmid:
            continue
        all_pmids.add(pmid)
        for membership in (
            (record.get("ground_truth") or {}).get("cochrane_study_memberships") or []
        ):
            study_id = str(membership.get("study_id") or "").strip()
            if not study_id:
                continue
            membership_rows += 1
            study_pmids[study_id].add(pmid)
            study_meta.setdefault(
                study_id,
                {
                    "study_id": study_id,
                    "study_short_name": membership.get("study_short_name"),
                    "study_canonical_key": membership.get("study_canonical_key"),
                    "study_index": membership.get("study_index"),
                    "review_doi": membership.get("review_doi"),
                    "review_title": membership.get("review_title"),
                    "source_file": membership.get("source_file"),
                    "source_section": membership.get("source_section"),
                    "included_in_review": membership.get("included_in_review"),
                },
            )

    study_counts = {
        study_id: {
            **study_meta[study_id],
            "final_publication_pmids": sorted(pmids, key=int),
            "final_publication_count": len(pmids),
        }
        for study_id, pmids in study_pmids.items()
    }
    distribution = Counter(
        row["final_publication_count"] for row in study_counts.values()
    )
    summary = {
        "path": str(final_dataset_path),
        "dataset_name": (payload.get("metadata") or {}).get("dataset_name"),
        "record_count": len(records),
        "unique_pmid_count": len(all_pmids),
        "ground_truth_membership_rows": membership_rows,
        "study_count": len(study_counts),
        "studies_with_more_than_one_publication": sum(
            1 for row in study_counts.values() if row["final_publication_count"] > 1
        ),
        "study_publication_count_distribution": {
            str(count): n for count, n in sorted(distribution.items())
        },
    }
    return study_counts, summary


def summarize_study_pmid_counts(study_pmids: dict[str, set[str]]) -> dict[str, Any]:
    distribution = Counter(len(pmids) for pmids in study_pmids.values())
    return {
        "study_count": len(study_pmids),
        "studies_with_more_than_one_publication": sum(
            1 for pmids in study_pmids.values() if len(pmids) > 1
        ),
        "study_publication_count_distribution": {
            str(count): n for count, n in sorted(distribution.items())
        },
    }


def load_pmid_occurrence_study_publication_summary(path: Path) -> dict[str, Any]:
    scopes: dict[str, defaultdict[str, set[str]]] = {
        "all": defaultdict(set),
        "included": defaultdict(set),
        "excluded": defaultdict(set),
    }
    occurrence_rows = 0
    unique_pmids = set()

    for record in read_jsonl(path):
        occurrence_rows += 1
        pmid = str(record.get("pmid") or "").strip()
        if not pmid:
            continue
        unique_pmids.add(pmid)
        study = record.get("study") or {}
        review = record.get("review") or {}
        study_id = study_id_from_parts(
            str(review.get("source_file") or ""),
            study.get("source_section"),
            review.get("review_doi"),
            study.get("study_index"),
            study.get("canonical_key"),
        )
        scopes["all"][study_id].add(pmid)
        if study.get("included_in_review"):
            scopes["included"][study_id].add(pmid)
        else:
            scopes["excluded"][study_id].add(pmid)

    return {
        "path": str(path),
        "occurrence_rows": occurrence_rows,
        "unique_pmid_count": len(unique_pmids),
        "all": summarize_study_pmid_counts(scopes["all"]),
        "included": summarize_study_pmid_counts(scopes["included"]),
        "excluded": summarize_study_pmid_counts(scopes["excluded"]),
    }


def batch_summary_counts(source_dir: Path) -> dict[str, Any]:
    path = source_dir / "_batch_summary.json"
    if not path.exists():
        return {}
    summary = read_json(path)
    return {
        "batch_summary_total_studies": summary.get("total_studies"),
        "batch_summary_total_publications": summary.get("total_publications"),
        "batch_summary_processed_files": summary.get("processed"),
        "batch_summary_succeeded_files": summary.get("succeeded"),
        "batch_summary_skipped_existing_files": summary.get("skipped_existing"),
    }


def iter_source_studies(
    source_dir: Path,
    source_file_filter: set[str] | None = None,
    target_study_ids: set[str] | None = None,
) -> Iterator[dict[str, Any]]:
    for path in sorted(source_dir.glob("*.json")):
        if path.name == "_batch_summary.json":
            continue
        if source_file_filter is not None and path.name not in source_file_filter:
            continue

        data = read_json(path)
        yield {
            "source_file": path.name,
            "file_parsed": True,
            "study_id": None,
            "study": None,
        }
        review = data.get("review") or {}
        review_doi = review.get("doi")
        review_title = review.get("title")
        for study_index, study in enumerate(data.get("studies") or []):
            source_section = study.get("source_section")
            canonical_key = study.get("canonical_key")
            study_id = study_id_from_parts(
                path.name,
                source_section,
                review_doi,
                study_index,
                canonical_key,
            )
            if target_study_ids is not None and study_id not in target_study_ids:
                continue
            yield {
                "source_file": path.name,
                "review_doi": review_doi,
                "review_title": review_title,
                "study_index": study_index,
                "study_id": study_id,
                "study": study,
            }


def source_publication_counts(study: dict[str, Any]) -> dict[str, Any]:
    publications = study.get("publications") or []
    pmids = {
        str(publication.get("pmid")).strip()
        for publication in publications
        if publication.get("pmid")
    }
    return {
        "source_publication_count": len(publications),
        "source_publication_with_pmid_count": len(pmids),
        "source_publication_pmids": sorted(pmids, key=lambda value: int(value)),
    }


def scan_source_studies(
    source_dir: Path,
    final_study_counts: dict[str, dict[str, Any]],
    target_study_ids: set[str] | None,
    scan_scope: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rows = []
    trace_hint_rows = []
    source_files_parsed = 0
    target_file_filter = None
    if target_study_ids is not None:
        target_file_filter = {
            str(final_study_counts[study_id]["source_file"])
            for study_id in target_study_ids
            if study_id in final_study_counts
        }

    target_study_count = 0
    target_included_study_count = 0
    target_studies_with_any_trace_hint = 0
    target_studies_with_trace_hint_but_no_accepted_id = 0
    source_studies_with_ids = 0
    extraction_field_counts = Counter()
    trace_hint_field_counts = Counter()
    trace_hint_without_id_field_counts = Counter()
    registry_counts = Counter()
    confidence_counts = Counter()

    for source_row in iter_source_studies(
        source_dir,
        source_file_filter=target_file_filter,
        target_study_ids=target_study_ids,
    ):
        study = source_row["study"]
        if study is None:
            source_files_parsed += 1
            continue

        target_study_count += 1
        if study.get("included_in_review"):
            target_included_study_count += 1

        evidence_by_id: dict[str, dict[str, Any]] = {}
        unmatched_trace_hints = []
        study_had_trace_hint = False
        for source_field, text in iter_text_sources(study):
            normalized_text = normalize_text(text)
            if not FAST_HINT_RE.search(normalized_text):
                continue
            study_had_trace_hint = True
            trace_hint_field_counts[source_field] += 1
            field_evidence = extract_trial_ids(text, source_field)
            if not field_evidence:
                trace_hint_without_id_field_counts[source_field] += 1
                unmatched_trace_hints.append(
                    {
                        "source_field": source_field,
                        "context": trace_hint_context(text),
                        "text_length": len(text),
                    }
                )
                continue

            for evidence in field_evidence:
                trial_id = evidence["trial_registration_id"]
                entry = evidence_by_id.setdefault(
                    trial_id,
                    {
                        "trial_registration_id": trial_id,
                        "registry": evidence["registry"],
                        "confidence": evidence["confidence"],
                        "evidence": [],
                    },
                )
                entry["evidence"].append(evidence)

        if study_had_trace_hint:
            target_studies_with_any_trace_hint += 1

        final_counts = final_study_counts.get(source_row["study_id"], {})
        pub_counts = source_publication_counts(study)
        final_publication_count = int(final_counts.get("final_publication_count") or 0)
        if final_publication_count == 1:
            accepted_candidate_reason = "single_final_publication_with_trial_registration_id"
            trace_only_reason = "single_final_publication_with_trace_hint_no_accepted_id"
        elif final_publication_count > 1:
            accepted_candidate_reason = "already_multi_publication_in_final_dataset"
            trace_only_reason = "already_multi_publication_with_trace_hint_no_accepted_id"
        else:
            accepted_candidate_reason = "not_present_in_final_dataset"
            trace_only_reason = "not_present_in_final_dataset_with_trace_hint_no_accepted_id"

        if unmatched_trace_hints:
            if not evidence_by_id:
                target_studies_with_trace_hint_but_no_accepted_id += 1
            for hint in unmatched_trace_hints:
                trace_hint_rows.append(
                    {
                        "study_id": source_row["study_id"],
                        "source_file": source_row["source_file"],
                        "review_doi": source_row["review_doi"],
                        "review_title": source_row["review_title"],
                        "study_index": source_row["study_index"],
                        "study_short_name": study.get("short_name"),
                        "study_canonical_key": study.get("canonical_key"),
                        "source_section": study.get("source_section"),
                        "included_in_review": study.get("included_in_review"),
                        "candidate_reason": (
                            accepted_candidate_reason
                            if evidence_by_id
                            else trace_only_reason
                        ),
                        "study_has_accepted_trial_registration_id": bool(
                            evidence_by_id
                        ),
                        "final_publication_count": final_publication_count,
                        "final_publication_pmids": final_counts.get(
                            "final_publication_pmids"
                        )
                        or [],
                        **hint,
                    }
                )

        if not evidence_by_id:
            continue

        source_studies_with_ids += 1
        evidence_entries = sorted(
            evidence_by_id.values(), key=lambda item: item["trial_registration_id"]
        )
        for entry in evidence_entries:
            registry_counts[entry["registry"]] += 1
            confidence_counts[entry["confidence"]] += 1
            for evidence in entry["evidence"]:
                extraction_field_counts[evidence["source_field"]] += 1

        rows.append(
            {
                "study_id": source_row["study_id"],
                "source_file": source_row["source_file"],
                "review_doi": source_row["review_doi"],
                "review_title": source_row["review_title"],
                "study_index": source_row["study_index"],
                "study_short_name": study.get("short_name"),
                "study_canonical_key": study.get("canonical_key"),
                "source_section": study.get("source_section"),
                "included_in_review": study.get("included_in_review"),
                "relationship_type": study.get("relationship_type"),
                "trial_registration_ids": [
                    entry["trial_registration_id"] for entry in evidence_entries
                ],
                "registries": sorted({entry["registry"] for entry in evidence_entries}),
                "confidence_levels": sorted(
                    {entry["confidence"] for entry in evidence_entries}
                ),
                "trial_registration_evidence": evidence_entries,
                "candidate_reason": accepted_candidate_reason,
                "final_publication_count": final_publication_count,
                "final_publication_pmids": final_counts.get("final_publication_pmids")
                or [],
                **pub_counts,
            }
        )

    rows.sort(
        key=lambda row: (
            row["candidate_reason"] != "single_final_publication_with_trial_registration_id",
            row["candidate_reason"] != "already_multi_publication_in_final_dataset",
            row["source_file"],
            row["study_index"],
        )
    )
    summary = {
        **batch_summary_counts(source_dir),
        "scan_scope": scan_scope,
        "target_study_ids_requested": len(target_study_ids)
        if target_study_ids is not None
        else None,
        "target_source_files_requested": len(target_file_filter)
        if target_file_filter is not None
        else None,
        "source_json_files_parsed": source_files_parsed,
        "target_studies_found_in_source_json": target_study_count,
        "target_included_studies_found_in_source_json": target_included_study_count,
        "target_studies_with_any_trial_registration_trace_hint": (
            target_studies_with_any_trace_hint
        ),
        "target_studies_with_trace_hint_but_no_accepted_id": (
            target_studies_with_trace_hint_but_no_accepted_id
        ),
        "trace_hint_fields_without_accepted_id": len(trace_hint_rows),
        "target_studies_with_trial_registration_id": source_studies_with_ids,
        "target_included_studies_with_trial_registration_id": sum(
            1 for row in rows if row["included_in_review"]
        ),
        "registry_counts_by_study_id": dict(registry_counts.most_common()),
        "confidence_counts_by_study_id": dict(confidence_counts.most_common()),
        "top_extraction_fields": dict(extraction_field_counts.most_common(30)),
        "top_trace_hint_fields": dict(trace_hint_field_counts.most_common(30)),
        "top_trace_hint_fields_without_accepted_id": dict(
            trace_hint_without_id_field_counts.most_common(30)
        ),
    }
    return rows, trace_hint_rows, summary


def flatten_for_csv(row: dict[str, Any]) -> dict[str, Any]:
    evidence_fields = []
    context_examples = []
    for entry in row["trial_registration_evidence"]:
        for evidence in entry["evidence"]:
            evidence_fields.append(evidence["source_field"])
            if len(context_examples) < 3:
                context_examples.append(evidence["context"])
    return {
        "study_id": row["study_id"],
        "candidate_reason": row["candidate_reason"],
        "trial_registration_ids": "|".join(row["trial_registration_ids"]),
        "registries": "|".join(row["registries"]),
        "confidence_levels": "|".join(row["confidence_levels"]),
        "included_in_review": row["included_in_review"],
        "source_section": row["source_section"],
        "final_publication_count": row["final_publication_count"],
        "final_publication_pmids": "|".join(row["final_publication_pmids"]),
        "source_publication_count": row["source_publication_count"],
        "source_publication_with_pmid_count": row["source_publication_with_pmid_count"],
        "source_publication_pmids": "|".join(row["source_publication_pmids"]),
        "study_short_name": row["study_short_name"],
        "review_title": row["review_title"],
        "review_doi": row["review_doi"],
        "source_file": row["source_file"],
        "study_index": row["study_index"],
        "evidence_fields": "|".join(sorted(set(evidence_fields))),
        "context_examples": " || ".join(context_examples),
    }


def summarize_candidate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    candidate_reason_counts = Counter(row["candidate_reason"] for row in rows)
    final_distribution = Counter(row["final_publication_count"] for row in rows)
    single_final = [
        row
        for row in rows
        if row["candidate_reason"]
        == "single_final_publication_with_trial_registration_id"
    ]
    return {
        "candidate_reason_counts": dict(candidate_reason_counts.most_common()),
        "trial_id_study_final_publication_count_distribution": {
            str(count): n for count, n in sorted(final_distribution.items())
        },
        "good_fit_study_count": len(single_final),
        "good_fit_unique_trial_registration_id_count": len(
            {
                trial_id
                for row in single_final
                for trial_id in row["trial_registration_ids"]
            }
        ),
        "good_fit_registry_counts": dict(
            Counter(
                registry
                for row in single_final
                for registry in row["registries"]
            ).most_common()
        ),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze how many final-dataset studies have multiple publications and "
            "extract trial registration IDs from parsed Cochrane study entities."
        )
    )
    parser.add_argument("--final-dataset", type=Path, default=DEFAULT_FINAL_DATASET)
    parser.add_argument("--pmid-occurrences", type=Path, default=DEFAULT_PMID_OCCURRENCES)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--scan-scope",
        choices=["final-dataset", "final-single-publication", "all-source"],
        default="final-dataset",
        help=(
            "Study scope for trial-registration extraction. The final-dataset "
            "default scans only studies represented in the final dataset."
        ),
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    started_at = time.monotonic()

    final_study_counts, final_summary = load_final_study_publication_counts(
        args.final_dataset
    )
    pmid_occurrence_summary = load_pmid_occurrence_study_publication_summary(
        args.pmid_occurrences
    )
    if args.scan_scope == "final-dataset":
        target_study_ids = set(final_study_counts)
    elif args.scan_scope == "final-single-publication":
        target_study_ids = {
            study_id
            for study_id, row in final_study_counts.items()
            if row["final_publication_count"] == 1
        }
    else:
        target_study_ids = None

    candidate_rows, trace_hint_rows, source_summary = scan_source_studies(
        args.source_dir,
        final_study_counts,
        target_study_ids=target_study_ids,
        scan_scope=args.scan_scope,
    )
    candidate_summary = summarize_candidate_rows(candidate_rows)

    output_dir = args.output_dir
    study_counts_rows = sorted(
        final_study_counts.values(),
        key=lambda row: (
            row["final_publication_count"],
            row["source_file"],
            row["study_index"],
        ),
        reverse=True,
    )
    write_jsonl(
        output_dir / "final_dataset_study_publication_counts.jsonl",
        study_counts_rows,
    )
    write_csv(
        output_dir / "final_dataset_study_publication_counts.csv",
        study_counts_rows,
        [
            "study_id",
            "study_short_name",
            "study_canonical_key",
            "study_index",
            "review_doi",
            "review_title",
            "source_file",
            "source_section",
            "included_in_review",
            "final_publication_count",
            "final_publication_pmids",
        ],
    )

    good_fit_rows = [
        row
        for row in candidate_rows
        if row["candidate_reason"]
        == "single_final_publication_with_trial_registration_id"
    ]
    write_jsonl(output_dir / "study_trial_registration_candidates.jsonl", candidate_rows)
    write_jsonl(
        output_dir / "good_fit_single_publication_studies.jsonl", good_fit_rows
    )
    write_jsonl(
        output_dir / "trial_registration_trace_hints_without_ids.jsonl",
        trace_hint_rows,
    )

    csv_rows = [flatten_for_csv(row) for row in candidate_rows]
    csv_fields = [
        "study_id",
        "candidate_reason",
        "trial_registration_ids",
        "registries",
        "confidence_levels",
        "included_in_review",
        "source_section",
        "final_publication_count",
        "final_publication_pmids",
        "source_publication_count",
        "source_publication_with_pmid_count",
        "source_publication_pmids",
        "study_short_name",
        "review_title",
        "review_doi",
        "source_file",
        "study_index",
        "evidence_fields",
        "context_examples",
    ]
    write_csv(output_dir / "study_trial_registration_candidates.csv", csv_rows, csv_fields)
    write_csv(
        output_dir / "good_fit_single_publication_studies.csv",
        [flatten_for_csv(row) for row in good_fit_rows],
        csv_fields,
    )
    trace_hint_csv_fields = [
        "study_id",
        "candidate_reason",
        "study_has_accepted_trial_registration_id",
        "included_in_review",
        "source_section",
        "final_publication_count",
        "final_publication_pmids",
        "study_short_name",
        "review_title",
        "review_doi",
        "source_file",
        "study_index",
        "source_field",
        "text_length",
        "context",
    ]
    write_csv(
        output_dir / "trial_registration_trace_hints_without_ids.csv",
        [
            {
                **{field: row.get(field) for field in trace_hint_csv_fields},
                "final_publication_pmids": "|".join(row["final_publication_pmids"]),
            }
            for row in trace_hint_rows
        ],
        trace_hint_csv_fields,
    )

    summary = {
        "created_at_epoch": int(time.time()),
        "elapsed_seconds": round(time.monotonic() - started_at, 3),
        "paths": {
            "final_dataset": str(args.final_dataset),
            "pmid_occurrences": str(args.pmid_occurrences),
            "source_dir": str(args.source_dir),
            "output_dir": str(output_dir),
            "final_dataset_study_publication_counts_jsonl": str(
                output_dir / "final_dataset_study_publication_counts.jsonl"
            ),
            "trial_registration_candidates_jsonl": str(
                output_dir / "study_trial_registration_candidates.jsonl"
            ),
            "good_fit_single_publication_studies_jsonl": str(
                output_dir / "good_fit_single_publication_studies.jsonl"
            ),
            "trial_registration_trace_hints_without_ids_jsonl": str(
                output_dir / "trial_registration_trace_hints_without_ids.jsonl"
            ),
        },
        "method": {
            "study_identifier": (
                "source_file::source_section::review_doi::study_index::"
                "study_canonical_key, matching the existing LLM dataset "
                "ground_truth.study_id format."
            ),
            "publication_count_unit": (
                "Unique PubMed PMIDs present in the final dataset for each "
                "Cochrane study membership."
            ),
            "trial_registration_extraction": (
                "Every string value nested under each parsed study object is scanned. "
                "Exact registry-prefix patterns are accepted directly. Ambiguous "
                "registry formats such as EudraCT numeric IDs, NL IDs, and "
                "controlled-trials M IDs require nearby trial-registration context. "
                "Every extracted ID keeps field-level source evidence. Fields with "
                "registry-like hints but no accepted ID are written to a separate "
                "trace-hint audit file for pattern review."
            ),
        },
        "pmid_occurrence_dataset_summary": pmid_occurrence_summary,
        "final_dataset_summary": final_summary,
        "source_summary": source_summary,
        "candidate_summary": candidate_summary,
    }
    write_json(output_dir / "summary.json", summary)

    print(f"wrote={output_dir / 'summary.json'}")
    print(
        "studies_with_more_than_one_publication="
        f"{final_summary['studies_with_more_than_one_publication']}"
    )
    print(f"good_fit_study_count={candidate_summary['good_fit_study_count']}")


if __name__ == "__main__":
    main()
