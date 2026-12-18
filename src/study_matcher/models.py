from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, StrictBool, ConfigDict, model_validator


class MatchExistingDecision(BaseModel):
    """Conclude that the publication belongs to one discovered study."""

    decision: Literal["match_existing"] = "match_existing"
    matched_study_id: str = Field(description="The exact ID of the existing study supported by the visible evidence.")
    evidence_publication_ids: list[str] = Field(default_factory=list, description="Exact visible publication IDs supporting the decision.")
    reason_codes: list[str] = Field(default_factory=list, description="Concise reasons for the decision.")

    @model_validator(mode="after")
    def validate_study_id(self) -> "MatchExistingDecision":
        if not self.matched_study_id.strip():
            raise ValueError("Existing-study decisions require matched_study_id")
        return self


class CreateNewDecision(BaseModel):
    """Conclude that the publication requires creation of a new study."""

    decision: Literal["create_new"] = "create_new"
    evidence_publication_ids: list[str] = Field(default_factory=list, description="Exact visible publication IDs supporting the decision, if available.")
    reason_codes: list[str] = Field(default_factory=list, description="Concise reasons for creating a new study record.")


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


class StudyVerification(BaseModel):
    """One publication versus one study; false includes unsupported identity."""
    model_config = ConfigDict(extra="forbid")
    same_study: StrictBool = Field(description="True only when specific supporting identity evidence establishes the same underlying study.")
    insufficient_evidence: StrictBool = Field(description="True when identity remains unresolved. A false same_study with this flag true means uncertainty, not an established mismatch. An explicit mismatch needs substantive conflicting evidence.")
    rationale: str = Field(min_length=1, description="Explain the assessment using supplied or tool-returned evidence, distinguishing supported facts from unknowns. Do not invent facts or explanations for discrepancies.")
    supporting_evidence: list[str] = Field(description="Specific evidence supporting shared study identity; empty if none is established.")
    conflicting_evidence: list[str] = Field(description="Substantive evidence against shared study identity; missing information alone is not conflicting evidence.")
    evidence_publication_ids: list[str] = Field(description="Exact supplied IDs of the incoming or candidate publications supporting the evidence claims. Do not invent citations.")

    @model_validator(mode="after")
    def coherent_decision(self):
        if not self.rationale.strip():
            raise ValueError("Explain the decision")
        if self.same_study and (self.insufficient_evidence or not any(s.strip() for s in self.supporting_evidence)):
            raise ValueError("Yes requires positive evidence and sufficient evidence")
        if not self.same_study and not self.insufficient_evidence and not any(s.strip() for s in self.conflicting_evidence):
            raise ValueError("An explicit mismatch requires conflicting evidence; otherwise mark insufficient_evidence")
        if (self.supporting_evidence or self.conflicting_evidence) and not self.evidence_publication_ids:
            raise ValueError("Evidence claims require visible publication citations")
        return self
