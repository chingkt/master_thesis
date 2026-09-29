from __future__ import annotations

from typing import Any


ASPECTS = ("participants", "intervention", "condition", "outcome")
GENERAL_VECTOR_NAME = "general"
ASPECT_VECTOR_NAMES = (GENERAL_VECTOR_NAME, *ASPECTS)
ASPECT_EMBEDDING_SCHEMA_VERSION = "study-matcher-aspect-embeddings-v1"

_ASPECT_GUIDANCE = {
    "participants": (
        "Represent evidence about the study population: participant age, sex, "
        "diagnosis, eligibility, setting, sample size, and recruitment context."
    ),
    "intervention": (
        "Represent evidence about interventions, comparators, exposure, dose, "
        "delivery method, and treatment schedule."
    ),
    "condition": (
        "Represent evidence about the disease, disorder, symptoms, clinical "
        "condition, and diagnostic context."
    ),
    "outcome": (
        "Represent evidence about measured outcomes, endpoints, assessment "
        "instruments, follow-up, and reported effects."
    ),
}


def _clean(value: Any) -> str:
    if isinstance(value, list):
        return "; ".join(
            cleaned for item in value if (cleaned := " ".join(str(item).split()))
        )
    return " ".join(str(value or "").split())


def _publication_source_text(profile: dict[str, Any], aspect: str) -> str:
    title = _clean(profile.get("title"))
    abstract = _clean(profile.get("abstract"))
    if profile.get("publication_type") != "who_trial_registration":
        return "\n".join(
            value
            for value in (
                f"Title: {title}" if title else "",
                f"Abstract: {abstract}" if abstract else "",
            )
            if value
        )

    fields = profile.get("who_fields") or {}
    selected_fields: dict[str, tuple[str, ...]] = {
        "participants": (
            "public_title",
            "scientific_title",
            "conditions",
            "age_minimum",
            "age_maximum",
            "gender",
            "target_sample_size",
            "countries",
        ),
        "intervention": (
            "public_title",
            "scientific_title",
            "interventions",
            "study_type",
            "study_design",
        ),
        "condition": (
            "public_title",
            "scientific_title",
            "conditions",
        ),
        "outcome": (
            "public_title",
            "scientific_title",
            "primary_outcomes",
            "secondary_outcomes",
            "study_design",
        ),
    }
    rows = []
    for field in selected_fields[aspect]:
        value = _clean(fields.get(field))
        if value:
            rows.append(f"{field.replace('_', ' ').title()}: {value}")
    if not rows and title:
        rows.append(f"Title: {title}")
    return "\n".join(rows)


def aspect_embedding_text(profile: dict[str, Any], aspect: str) -> str:
    """Build a deterministic, publication-only aspect-conditioned embedding input."""
    if aspect not in ASPECTS:
        raise ValueError(f"Unsupported retrieval aspect: {aspect!r}")
    source_text = _publication_source_text(profile, aspect)
    return (
        f"Biomedical publication retrieval aspect: {aspect}.\n"
        f"{_ASPECT_GUIDANCE[aspect]}\n"
        f"{source_text}"
    ).strip()
