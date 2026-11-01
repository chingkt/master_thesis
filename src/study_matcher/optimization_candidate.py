"""Stable identity and artifacts for legacy manager prompts and prompt pairs."""
from __future__ import annotations

from pathlib import Path

from .agent import COMPARISON_PROMPT
from .io import canonical_json, sha256_text, write_json, write_text

Candidate = str | dict[str, str]


def prompt_bundle(candidate: Candidate) -> dict[str, str]:
    if isinstance(candidate, str):
        return {"manager": candidate, "comparison": COMPARISON_PROMPT}
    if not isinstance(candidate, dict) or set(candidate) != {"manager", "comparison"}:
        raise ValueError("Candidate must contain exactly manager and comparison prompts")
    if not all(isinstance(value, str) and value.strip() for value in candidate.values()):
        raise ValueError("Candidate component prompts must be nonempty strings")
    return dict(candidate)


def candidate_hash(candidate: Candidate) -> str:
    # Keep historical single-prompt record identities unchanged.
    return sha256_text(candidate if isinstance(candidate, str) else canonical_json(candidate))


def component_hashes(candidate: Candidate) -> dict[str, str]:
    return {name: sha256_text(text) for name, text in prompt_bundle(candidate).items()}


def unwrap_gepa_candidate(candidate: dict[str, str]) -> Candidate:
    return candidate["current_candidate"] if set(candidate) == {"current_candidate"} else candidate


def save_candidate(directory: Path, variant: str, candidate: Candidate) -> None:
    bundle = prompt_bundle(candidate)
    write_json(directory / f"{variant}_prompts.json", bundle)
    # Retain the manager text path used by previous runs and CLI consumers.
    write_text(directory / f"{variant}_prompt.txt", bundle["manager"])
    write_text(directory / f"{variant}_comparison_prompt.txt", bundle["comparison"])
