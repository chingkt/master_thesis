"""Allowlisted decision documentation and the two agent-facing reading maps."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

from langchain_core.tools import tool

from .full_text_contract import append_guidance


GUIDELINES_ROOT = Path(__file__).resolve().parents[2] / "prompts/study_matcher/guidelines"
DOCUMENTS = {
    "comparison_guidelines": "comparison_guidelines.md",
    "search_guidelines": "search_guidelines.md",
    "inspection_and_decision_guidelines": "inspection_and_decision_guidelines.md",
}
DocumentId = Literal[
    "comparison_guidelines", "search_guidelines", "inspection_and_decision_guidelines"
]

MAIN_AGENT_GUIDELINE_MAPPING = """MANDATORY START-OF-CONVERSATION GUIDELINE READING
At the beginning of this conversation, your first actions must be to call
read_decision_guidelines for BOTH of these document IDs:
- search_guidelines
- inspection_and_decision_guidelines
Receive and read both successful document responses before searching, inspecting,
requesting comparisons, checking evidence coverage, or returning a final decision.
You may request the two documents together, but do not include any other action in
that batch. A failed read does not complete the initial reading requirement.

After both documents have been read, apply them throughout this conversation.
Further reads are optional: consult a document again when you want a reminder.
You do not need to re-read before each tool call or before the final decision.
Use only supplied tools. Guideline examples illustrate reasoning; they are not evidence
about the current publication and do not authorize changing its IDs or inventing links.
"""

COMPARISON_AGENT_GUIDELINE_MAPPING = """MANDATORY START-OF-CONVERSATION GUIDELINE READING
At the beginning of this comparison conversation, your first action must be to call
read_decision_guidelines with document_id=comparison_guidelines.
Receive and read the successful document response before assessing study identity,
calling any evidence tool, or returning a final structured comparison assessment.
Do not combine the initial read with an evidence call or final decision in one batch.
A failed read does not complete the initial reading requirement.

After the document has been read, apply it throughout this conversation. Further reads
are optional when you want a reminder; you do not need to re-read before each evidence
call or final assessment. Each new comparison invocation has its own conversation and
must perform its own initial read; do not assume a previous agent's reads are present.
Use only supplied tools. Guideline examples are illustrations, not current-case evidence,
and do not authorize changing publication IDs or inventing study relationships.
"""


def append_decision_guidelines(prompt: str, *, role: str) -> str:
    if role not in {"main_agent", "comparison_subagent"}:
        raise ValueError(f"Unknown guideline reader role: {role}")
    mapping = (MAIN_AGENT_GUIDELINE_MAPPING if role == "main_agent"
               else COMPARISON_AGENT_GUIDELINE_MAPPING)
    return append_guidance(prompt, mapping)


def create_guideline_reader(*, role: str, trace, main_agent_reads_pdf: bool = False):
    """Create the same tool interface with an invocation-local document allowlist.

    Snapshot documents once so repeated reads in this invocation have identical content
    and hashes. Reader failures remain observable and never grant filesystem access.
    """
    if role not in {"main_agent", "comparison_subagent"}:
        raise ValueError(f"Unknown guideline reader role: {role}")
    allowed = ({"comparison_guidelines"} if role == "comparison_subagent" else
               {"search_guidelines", "inspection_and_decision_guidelines"})
    if role == "main_agent" and main_agent_reads_pdf:
        allowed.add("comparison_guidelines")
    snapshots = {}
    for document_id in sorted(allowed):
        try:
            raw = (GUIDELINES_ROOT / DOCUMENTS[document_id]).read_bytes()
            snapshots[document_id] = {
                "status": "available", "document_id": document_id,
                "format_version": 1, "sha256": hashlib.sha256(raw).hexdigest(),
                "content": raw.decode("utf-8"),
            }
        except (OSError, UnicodeError):
            snapshots[document_id] = {
                "status": "unavailable", "document_id": document_id,
                "error": "The assigned guideline document could not be read.",
            }

    trace.record(actor="manager" if role == "main_agent" else role,
                 event_type="decision_guidelines_available", details={
                     "documents": {key: {k: v for k, v in value.items() if k != "content"}
                                   for key, value in snapshots.items()},
                 })

    @tool
    def read_decision_guidelines(
        document_id: Annotated[DocumentId, "Exact assigned guideline document ID; no paths or URLs."],
    ) -> str:
        """Read a complete assigned decision-guideline document and its content hash.

        Read all documents assigned by your prompt at the start of the conversation,
        before other actions. After the successful initial reads, further reads are
        optional reminders. Examples illustrate reasoning; they are not current-case
        evidence.
        """
        result = snapshots.get(document_id, {
            "status": "unavailable", "document_id": document_id,
            "error": "This document is not assigned to this agent.",
        })
        trace.record(actor="manager" if role == "main_agent" else role,
                     event_type="tool_execution", details={
                         "tool": "read_decision_guidelines",
                         "arguments": {"document_id": document_id}, "result": result,
                     })
        return json.dumps(result, ensure_ascii=False)

    read_decision_guidelines.description += " Assigned documents: " + ", ".join(sorted(allowed)) + "."
    return read_decision_guidelines
