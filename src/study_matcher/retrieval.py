from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Sequence
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

RETRIEVAL_SCHEMA_VERSION = "study-matcher-independent-retrieval-v2"
LEXICAL_TOKENIZER_VERSION = "unicode-nfkd-alphanumeric-v1"
IDENTIFIER_NORMALIZATION_VERSION = "doi-registry-url-v1"
TOKEN_RE = re.compile(r"[a-z0-9]+")
DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:a-z0-9]+", re.I)
TRACKING_QUERY_PREFIXES = ("utm_",)
TRACKING_QUERY_KEYS = {"fbclid", "gclid"}


def lexical_tokens(value: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", value).casefold()
    return TOKEN_RE.findall(normalized)


def normalize_doi(value: Any) -> str | None:
    text = unquote(str(value or "")).strip().casefold()
    text = re.sub(r"^(?:doi\s*:\s*|https?://(?:dx\.)?doi\.org/)", "", text)
    match = DOI_RE.search(text)
    if not match:
        return None
    return match.group(0).rstrip(".,;:)]}")


def normalize_registration_id(value: Any) -> str | None:
    text = unicodedata.normalize("NFKC", str(value or "")).upper().strip()
    text = text.translate(str.maketrans({"‐": "-", "‑": "-", "–": "-", "—": "-"}))
    text = re.sub(r"^JPRN-", "", text)
    normalized = re.sub(r"[^A-Z0-9]", "", text)
    if len(normalized) < 5 or not any(char.isdigit() for char in normalized):
        return None
    return normalized


def normalize_url(value: Any) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    if not re.match(r"^https?://", text, re.I):
        return None
    parsed = urlsplit(text)
    host = (parsed.hostname or "").casefold()
    if not host:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    netloc = host if port is None else f"{host}:{port}"
    path = re.sub(r"/{2,}", "/", unquote(parsed.path or "/")).rstrip("/") or "/"
    query_items = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if key.casefold() not in TRACKING_QUERY_KEYS
        and not key.casefold().startswith(TRACKING_QUERY_PREFIXES)
    ]
    return urlunsplit(("https", netloc, path, urlencode(sorted(query_items)), ""))


def _iter_strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        if value.strip():
            yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _iter_strings(child)
    elif isinstance(value, (list, tuple, set)):
        for child in value:
            yield from _iter_strings(child)


def publication_identifiers(profile: dict[str, Any]) -> set[tuple[str, str]]:
    identifiers: set[tuple[str, str]] = set()
    doi = normalize_doi(profile.get("doi"))
    if doi:
        identifiers.add(("doi", doi))
    registration_values = [
        *(profile.get("registration_ids") or []),
        profile.get("trial_registration_id"),
    ]
    for value in registration_values:
        normalized = normalize_registration_id(value)
        if normalized:
            identifiers.add(("registration_id", normalized))
    for key in ("url", "urls", "pubmed_url", "source_urls"):
        for value in _iter_strings(profile.get(key)):
            normalized_url = normalize_url(value)
            if normalized_url:
                identifiers.add(("url", normalized_url))
            url_doi = normalize_doi(value)
            if url_doi:
                identifiers.add(("doi", url_doi))
    return identifiers


def _lexical_fields(profile: dict[str, Any]) -> list[str]:
    fields: list[str] = []
    title = str(profile.get("title") or "")
    if title:
        fields.extend((title, title))
    abstract = str(profile.get("abstract") or "")
    if abstract:
        fields.append(abstract)
    fields.extend(str(value) for value in profile.get("authors") or [] if value)
    for term in profile.get("mesh_terms") or []:
        if isinstance(term, dict) and term.get("descriptor_name"):
            fields.append(str(term["descriptor_name"]))
        elif isinstance(term, str):
            fields.append(term)
    who_fields = profile.get("who_fields") or {}
    if isinstance(who_fields, dict):
        fields.extend(str(value) for value in who_fields.values() if value)
    fields.extend(value for _, value in publication_identifiers(profile))
    return fields


@dataclass(frozen=True)
class LexicalDocument:
    publication_id: str
    study_id: str
    publication_type: str
    length: int
    frequencies: Counter[str]


class PublicationEvidenceIndex:
    def __init__(
        self,
        publication_by_id: dict[str, dict[str, Any]],
        study_by_id: dict[str, dict[str, Any]],
    ) -> None:
        publication_to_study: dict[str, str] = {}
        for study_id, study in study_by_id.items():
            for publication_id in study.get("publication_ids") or []:
                value = str(publication_id)
                prior = publication_to_study.setdefault(value, str(study_id))
                if prior != str(study_id):
                    raise ValueError(f"Publication {value} belongs to multiple studies")

        self.documents: dict[str, LexicalDocument] = {}
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        self.identifier_publications: dict[tuple[str, str], set[str]] = defaultdict(set)
        total_length = 0
        for publication_id, profile in sorted(publication_by_id.items()):
            study_id = publication_to_study.get(str(publication_id))
            if study_id is None:
                continue
            frequencies = Counter(
                token
                for field in _lexical_fields(profile)
                for token in lexical_tokens(field)
            )
            length = sum(frequencies.values())
            document = LexicalDocument(
                publication_id=str(publication_id),
                study_id=study_id,
                publication_type=str(profile.get("publication_type") or "unknown"),
                length=length,
                frequencies=frequencies,
            )
            self.documents[str(publication_id)] = document
            total_length += length
            for token, frequency in frequencies.items():
                self.postings[token][str(publication_id)] = frequency
            for identifier in publication_identifiers(profile):
                self.identifier_publications[identifier].add(str(publication_id))
        self.average_length = total_length / len(self.documents) if self.documents else 1.0

    def lexical_search(
        self,
        query_profile: dict[str, Any],
        *,
        publication_limit: int,
    ) -> list[dict[str, Any]]:
        query_publication_id = str(query_profile["publication_id"])
        query_tokens = lexical_tokens(" ".join(_lexical_fields(query_profile)))
        query_frequencies = Counter(query_tokens)
        scores: dict[str, float] = defaultdict(float)
        document_count = max(1, len(self.documents))
        k1 = 1.5
        b = 0.75
        for token, query_frequency in query_frequencies.items():
            postings = self.postings.get(token) or {}
            if not postings:
                continue
            document_frequency = len(postings)
            inverse_document_frequency = math.log(
                1 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5)
            )
            for publication_id, term_frequency in postings.items():
                if publication_id == query_publication_id:
                    continue
                document = self.documents[publication_id]
                denominator = term_frequency + k1 * (
                    1 - b + b * document.length / max(self.average_length, 1.0)
                )
                scores[publication_id] += (
                    inverse_document_frequency
                    * term_frequency
                    * (k1 + 1)
                    / denominator
                    * (1 + math.log(query_frequency))
                )
        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [
            {
                "publication_id": publication_id,
                "publication_type": self.documents[publication_id].publication_type,
                "study_id": self.documents[publication_id].study_id,
                "score": score,
            }
            for publication_id, score in ordered[:publication_limit]
            if score > 0
        ]

    def identifier_search(self, query_profile: dict[str, Any]) -> list[dict[str, Any]]:
        query_publication_id = str(query_profile["publication_id"])
        by_study: dict[str, dict[str, Any]] = {}
        for identifier_type, normalized_value in sorted(publication_identifiers(query_profile)):
            matching_publications = sorted(
                value
                for value in self.identifier_publications.get(
                    (identifier_type, normalized_value), set()
                )
                if value != query_publication_id
            )
            matching_studies = sorted(
                {self.documents[value].study_id for value in matching_publications}
            )
            ambiguity = (
                "unique_within_index"
                if len(matching_studies) == 1
                else "ambiguous_within_index"
            )
            for study_id in matching_studies:
                entry = by_study.setdefault(
                    study_id,
                    {
                        "study_id": study_id,
                        "matches": [],
                        "publication_hits": {},
                    },
                )
                entry["matches"].append(
                    {
                        "identifier_type": identifier_type,
                        "normalized_value": normalized_value,
                        "ambiguity": ambiguity,
                        "matching_study_count": len(matching_studies),
                    }
                )
                for publication_id in matching_publications:
                    document = self.documents[publication_id]
                    if document.study_id == study_id:
                        entry["publication_hits"][publication_id] = {
                            "publication_id": publication_id,
                            "publication_type": document.publication_type,
                            "score": 1.0,
                        }
        rows = []
        for study_id, entry in by_study.items():
            unique_match = any(
                match["ambiguity"] == "unique_within_index"
                for match in entry["matches"]
            )
            rows.append(
                {
                    "study_id": study_id,
                    "score": 1.0 if unique_match else 0.5,
                    "exact_identifier_matches": entry["matches"],
                    "publication_hits": list(entry["publication_hits"].values()),
                }
            )
        return sorted(rows, key=lambda row: (-row["score"], row["study_id"]))


def group_lexical_hits(hits: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for hit in hits:
        grouped[str(hit["study_id"])].append(
            {
                "publication_id": str(hit["publication_id"]),
                "publication_type": hit.get("publication_type"),
                "score": float(hit["score"]),
            }
        )
    rows = [
        {
            "study_id": study_id,
            "score": max(hit["score"] for hit in publication_hits),
            "publication_hits": sorted(
                publication_hits,
                key=lambda hit: (-hit["score"], hit["publication_id"]),
            )[:3],
        }
        for study_id, publication_hits in grouped.items()
    ]
    return sorted(rows, key=lambda row: (-row["score"], row["study_id"]))


def rank_study_results(
    rows: Sequence[dict[str, Any]],
    *,
    top_k: int,
) -> list[dict[str, Any]]:
    """Return one deterministic, manager-facing result shape for every route."""
    return [
        {
            "rank": rank,
            **dict(row),
        }
        for rank, row in enumerate(rows[:top_k], start=1)
    ]

def merge_independent_rankings(
    rankings: dict[str, Sequence[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Build an audit view without changing route rankings shown to the manager."""
    merged: dict[str, dict[str, Any]] = {}
    for route, rows in sorted(rankings.items()):
        for row in rows:
            study_id = str(row["study_id"])
            entry = merged.setdefault(
                study_id,
                {
                    "study_id": study_id,
                    "route_ranks": {},
                    "route_scores": {},
                    "publication_hits": {},
                    "exact_identifier_matches": [],
                },
            )
            entry["route_ranks"][route] = int(row["rank"])
            entry["route_scores"][route] = float(row.get("score") or 0)
            for hit in row.get("publication_hits") or []:
                publication_id = str(hit["publication_id"])
                prior = entry["publication_hits"].get(publication_id)
                candidate = {
                    **hit,
                    "publication_id": publication_id,
                    "routes": sorted(set((prior or {}).get("routes") or []) | {route}),
                }
                if prior and float(prior.get("score") or 0) > float(
                    candidate.get("score") or 0
                ):
                    candidate["score"] = prior["score"]
                entry["publication_hits"][publication_id] = candidate
            entry["exact_identifier_matches"].extend(
                row.get("exact_identifier_matches") or []
            )
    ordered = sorted(
        merged.values(),
        key=lambda row: (min(row["route_ranks"].values()), row["study_id"]),
    )
    return [
        {
            "rank": min(row["route_ranks"].values()),
            "study_id": row["study_id"],
            "score": max(row["route_scores"].values()),
            "best_route_rank": min(row["route_ranks"].values()),
            "route_ranks": dict(sorted(row["route_ranks"].items())),
            "route_scores": dict(sorted(row["route_scores"].items())),
            "publication_hits": sorted(
                row["publication_hits"].values(),
                key=lambda hit: (-float(hit.get("score") or 0), hit["publication_id"]),
            )[:3],
            "exact_identifier_matches": row["exact_identifier_matches"],
        }
        for row in ordered
    ]
