"""Candidate-scoped native PDF access for the comparison agent; no retrieval tools."""
import json
from typing import Annotated

from langchain_core.tools import tool

from .evidence import read_full_text_evidence as extract_evidence


def scoped_pdf_reader(config, payload, trace):
    """Use only the task-visible packet: no global corpus or reference labels."""
    publications = {str(p['publication_id']): p for p in
        [payload['query_publication'], *payload['candidate_study'].get('publications', [])]}
    state = {'calls': 0, 'results': []}

    @tool
    def read_full_text_evidence(
        publication_id: Annotated[str, 'Exact ID of the incoming publication or a publication of this candidate only.'],
        question: Annotated[str, 'Focused identity question with concrete searchable terms from the supplied evidence.'],
        rationale: Annotated[str, 'Why metadata is insufficient and this reading could resolve study identity.'],
        max_snippets: Annotated[int, 'Number of page-referenced snippets, bounded by the configured limit.'] = config.evidence.full_text_max_snippets,
    ) -> str:
        """Read focused, page-referenced excerpts from a mapped local PDF.

        Only the incoming publication and this candidate's linked publications are allowed.
        The reader searches native text, not OCR, arbitrary files/URLs or other studies.
        Missing/unreadable PDFs and no_matching_text are unknown evidence, not contradictions.
        Use concrete terms and avoid repeating unchanged questions. Consider the returned
        evidence before your final StudyVerification decision.
        """
        state['calls'] += 1
        args = {'publication_id': publication_id, 'question': question, 'rationale': rationale,
                'max_snippets': max_snippets}
        if state['calls'] > config.evidence.comparison_full_text_max_calls:
            result = {'error': 'comparison PDF reading budget exhausted', 'status': 'unavailable'}
        elif publication_id not in publications:
            result = {'error': 'publication_id is outside this comparison packet', 'status': 'unavailable'}
        elif not 1 <= max_snippets <= config.evidence.full_text_max_snippets:
            result = {'error': 'max_snippets exceeds the configured range', 'status': 'unavailable'}
        else:
            try:
                result = extract_evidence(config, publications[publication_id], question=question, max_snippets=max_snippets)
            except (OSError, ValueError) as exc:
                result = {'error': f'{type(exc).__name__}: {exc}', 'status': 'unavailable'}
            trace.full_text_evidence.setdefault(publication_id, []).append(result)
        trace.full_text_calls += 1
        state['results'].append({'publication_id': publication_id, 'status': result.get('status'),
            'pages': sorted({s.get('page_number') for s in result.get('snippets', []) if s.get('page_number') is not None})})
        trace.record(actor='comparison_subagent', event_type='tool_execution', details={
            'tool': 'read_full_text_evidence', 'arguments': args, 'result': result,
            'scope': 'incoming publication plus one candidate study',
            'call': state['calls'], 'maximum_calls': config.evidence.comparison_full_text_max_calls})
        return json.dumps(result, ensure_ascii=False, sort_keys=True)

    read_full_text_evidence.description += (
        f" At most {config.evidence.comparison_full_text_max_calls} reading attempts are allowed per verification; "
        f"each returns at most {config.evidence.full_text_max_snippets} snippets. "
        "Use page-referenced evidence and exact supplied publication IDs in the final assessment. "
        "A mapped file alone is not proof of identity."
    )
    return read_full_text_evidence, state
