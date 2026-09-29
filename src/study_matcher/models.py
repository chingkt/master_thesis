from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class MatchExistingDecision(BaseModel):
    """Conclude that the publication belongs to one discovered study."""

    decision: Literal["match_existing"] = "match_existing"
    matched_study_id: str
    evidence_publication_ids: list[str] = Field(default_factory=list)
    reason_codes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_study_id(self) -> "MatchExistingDecision":
        if not self.matched_study_id.strip():
            raise ValueError("Existing-study decisions require matched_study_id")
        return self


class CreateNewDecision(BaseModel):
    """Conclude that the publication requires creation of a new study."""

    decision: Literal["create_new"] = "create_new"
    evidence_publication_ids: list[str] = Field(default_factory=list)
    reason_codes: list[str] = Field(default_factory=list)


MatchDecision = MatchExistingDecision | CreateNewDecision


class CandidateDimensionAssessment(BaseModel):
    study_id: str
    dimension: Literal[
        "population",
        "intervention",
        "comparator",
        "outcomes",
        "design",
        "sample_size",
        "authors",
        "dates",
        "trial_identifiers",
        "full_text",
        "other",
    ]
    judgment: Literal["support", "conflict", "unknown"]
    evidence: list[str] = Field(default_factory=list)
    evidence_publication_ids: list[str] = Field(default_factory=list)


class CandidateComparison(BaseModel):
    best_study_id: str | None = None
    compatible_study_ids: list[str] = Field(default_factory=list)
    contradictory_study_ids: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    dimension_assessments: list[CandidateDimensionAssessment] = Field(
        default_factory=list
    )
