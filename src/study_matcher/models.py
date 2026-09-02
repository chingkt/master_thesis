from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class NewStudySuggestion(BaseModel):
    suggested_label: str
    seed_publication_id: str


class MatchDecision(BaseModel):
    decision: Literal["match_existing", "create_new"]
    matched_study_id: str | None = None
    new_study_suggestion: NewStudySuggestion | None = None
    evidence_publication_ids: list[str] = Field(default_factory=list)
    reason_codes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_decision_shape(self) -> "MatchDecision":
        if self.decision == "match_existing":
            if not self.matched_study_id or self.new_study_suggestion is not None:
                raise ValueError("Existing-study decisions require only matched_study_id")
        elif self.matched_study_id is not None or self.new_study_suggestion is None:
            raise ValueError("New-study decisions require only new_study_suggestion")
        return self


class CandidateComparison(BaseModel):
    best_study_id: str | None = None
    compatible_study_ids: list[str] = Field(default_factory=list)
    contradictory_study_ids: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
