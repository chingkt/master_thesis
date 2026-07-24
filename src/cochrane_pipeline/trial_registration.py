from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Iterator


DASH_TRANSLATION = str.maketrans(
    {"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-", "\xa0": " "}
)
CONTEXT_RE = re.compile(
    r"\b(trial|study|protocol|registration|registered|registry|registries|"
    r"clinicaltrials|clinical\s+trials|isrctn|eudract|euctr|"
    r"netherlands\s+trial\s+register|controlled-trials|who|ictrp)\b",
    re.I,
)
FAST_HINT_RE = re.compile(
    r"\b(?:NCT|ISRCTN|ACTR|ChiCTR|CTRI|DRKS|IRCT|KCT|TCTR|RBR-|CTIS|UMIN|"
    r"JapicCTI|jRCT|EUCTR|EudraCT|ITMCTR|PACTR|UKCRN|SLCTR|HKCTR)|"
    r"\bNTR\d{4,5}\b|\bNL-OMON\d{5}\b|\bNL\d{4,5}\b|\bMCT-\d{5}\b|"
    r"\bM\d{2}-\d{3}\b|\b\d{4}-\d{6}-\d{2}(?:[-/][A-Z]{2})?\b|"
    r"controlled-trials|clinicaltrials|trial\s+registration|"
    r"registration\s+(?:id|number)|registr(?:y|ies)",
    re.I,
)


@dataclass(frozen=True)
class RegistryPattern:
    registry: str
    regex: re.Pattern[str]
    normalizer: Callable[[re.Match[str]], str]
    confidence: str = "high"
    context_required: bool = False


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.translate(DASH_TRANSLATION)).strip()


def _literal(match: re.Match[str]) -> str:
    return normalize_text(match.group(0)).strip(" .;,)]}").upper()


def _chictr(match: re.Match[str]) -> str:
    value = normalize_text(match.group(0)).strip(" .;,)]}")
    value = re.sub(r"\s+", "", value)
    return value.replace(".", "-").replace("_", "-").replace("/", "-").upper()


def _prefixed(prefix: str, group: str = "digits") -> Callable[[re.Match[str]], str]:
    return lambda match: f"{prefix}{match.group(group)}".upper()


def _euctr(match: re.Match[str]) -> str:
    suffix = match.groupdict().get("country") or ""
    return f"EUCTR{match.group('id')}{suffix}".replace("/", "-").upper()


def _eudract(match: re.Match[str]) -> str:
    suffix = match.groupdict().get("country") or ""
    return f"{match.group('id')}{suffix}".replace("/", "-").upper()


PATTERNS = (
    RegistryPattern("ClinicalTrials.gov", re.compile(r"\bNCT[\s:._/-]*(?P<digits>\d{8})", re.I), _prefixed("NCT")),
    RegistryPattern("ISRCTN", re.compile(r"\bISRCTN[\s:._/-]*(?P<digits>\d{8})\b", re.I), _prefixed("ISRCTN")),
    RegistryPattern("ANZCTR", re.compile(r"\bACTR(?:N|[\s:._/-]*)(?P<digits>\d{14})\b", re.I), _prefixed("ACTRN")),
    RegistryPattern("ChiCTR", re.compile(r"\bChiCTR(?:[\s:._-]*(?:TRC|IOR|INR|IPR|POC|IIR|IOQ|OPC))?[\s:._/-]*\d{8,10}\b", re.I), _chictr),
    RegistryPattern("Clinical Trials Registry India", re.compile(r"\bCTRI[/-]\d{4}[/-]\d{2,3}[/-]\d{5,6}\b", re.I), _literal),
    RegistryPattern("DRKS", re.compile(r"\bDRKS[\s:._/-]*(?P<digits>\d{8})\b", re.I), _prefixed("DRKS")),
    RegistryPattern("IRCT", re.compile(r"\bIRCT\d{8,14}N\d+\b", re.I), _literal),
    RegistryPattern("KCT", re.compile(r"\bKCT\d{7}\b", re.I), _literal),
    RegistryPattern("Thai Clinical Trials Registry", re.compile(r"\bTCTR\d{11}\b", re.I), _literal),
    RegistryPattern("Brazilian Clinical Trials Registry", re.compile(r"\bRBR-[A-Z0-9]{5,8}\b", re.I), _literal),
    RegistryPattern("CTIS", re.compile(r"\bCTIS\d{4}-\d{6}-\d{2}-\d{2}\b", re.I), _literal),
    RegistryPattern("UMIN", re.compile(r"\b(?:JPRN-)?UMIN\d{9}\b", re.I), _literal),
    RegistryPattern("JapicCTI", re.compile(r"\b(?:JPRN-)?JapicCTI-\d{6}\b", re.I), _literal),
    RegistryPattern("jRCT", re.compile(r"\b(?:JPRN-)?jRCTs?\d{9,10}\b", re.I), _literal),
    RegistryPattern("EUCTR", re.compile(r"\bEUCTR[\s:_/-]*(?P<id>\d{4}-\d{6}-\d{2})(?P<country>[-/][A-Z]{2})?\b", re.I), _euctr),
    RegistryPattern("EudraCT", re.compile(r"\b(?P<id>\d{4}-\d{6}-\d{2})(?P<country>[-/][A-Z]{2})?\b", re.I), _eudract, "contextual", True),
    RegistryPattern("ITMCTR", re.compile(r"\bITMCTR\d{10}\b", re.I), _literal),
    RegistryPattern("PACTR", re.compile(r"\bPACTR\d{15}\b", re.I), _literal),
    RegistryPattern("Netherlands Trial Register", re.compile(r"\bNTR\d{4,5}\b", re.I), _literal),
    RegistryPattern("Netherlands Trial Register", re.compile(r"\bNL-OMON\d{5}\b", re.I), _literal),
    RegistryPattern("Netherlands Trial Register", re.compile(r"\bNL\d{4,5}\b", re.I), _literal, "contextual", True),
    RegistryPattern("UKCRN", re.compile(r"\bUKCRNID\d{4,5}\b", re.I), _literal),
    RegistryPattern("Sri Lanka Clinical Trials Registry", re.compile(r"\bSLCTR-\d{4}-\d{3}\b", re.I), _literal),
    RegistryPattern("Hong Kong Clinical Trials Register", re.compile(r"\bHKCTR-\d{4}\b", re.I), _literal),
    RegistryPattern("Controlled-trials.com", re.compile(r"\bM\d{2}-\d{3}\b", re.I), _literal, "contextual", True),
    RegistryPattern("MetaRegister", re.compile(r"\bMCT-\d{5}\b", re.I), _literal, "contextual", True),
)


def iter_text_sources(value: Any, path: str = "study") -> Iterator[tuple[str, str]]:
    if isinstance(value, str):
        if value.strip():
            yield path, value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from iter_text_sources(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from iter_text_sources(child, f"{path}[{index}]")


def extract_trial_ids(text: str, source_field: str) -> list[dict[str, Any]]:
    normalized = normalize_text(text)
    if not FAST_HINT_RE.search(normalized):
        return []
    evidence: list[dict[str, Any]] = []
    for pattern in PATTERNS:
        for match in pattern.regex.finditer(normalized):
            left = max(0, match.start() - 90)
            right = min(len(normalized), match.end() + 90)
            context = normalized[left:right]
            if pattern.context_required and not CONTEXT_RE.search(context):
                continue
            evidence.append(
                {
                    "trial_registration_id": pattern.normalizer(match),
                    "registry": pattern.registry,
                    "confidence": pattern.confidence,
                    "source_field": source_field,
                    "raw_match": match.group(0),
                    "context": context,
                }
            )
    return evidence


def scan_study(study: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_id: dict[str, dict[str, Any]] = {}
    hints: list[dict[str, Any]] = []
    for field, text in iter_text_sources(study):
        normalized = normalize_text(text)
        hint = FAST_HINT_RE.search(normalized)
        if not hint:
            continue
        matches = extract_trial_ids(text, field)
        if not matches:
            left = max(0, hint.start() - 90)
            right = min(len(normalized), hint.end() + 90)
            hints.append({"source_field": field, "context": normalized[left:right]})
            continue
        for match in matches:
            trial_id = match["trial_registration_id"]
            entry = by_id.setdefault(
                trial_id,
                {
                    "trial_registration_id": trial_id,
                    "registry": match["registry"],
                    "confidence": match["confidence"],
                    "evidence": [],
                },
            )
            entry["evidence"].append(match)
    return [by_id[key] for key in sorted(by_id)], hints
