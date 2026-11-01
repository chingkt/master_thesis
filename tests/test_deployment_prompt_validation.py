"""Keep label prohibitions deployable without admitting hidden-label dependence."""
import pytest

from study_matcher.comparison_feedback import deployment_gaps
from study_matcher.pairwise_optimization import pair_prompt_errors


@pytest.mark.parametrize('text', [
    'Do not use reference labels or information outside the supplied task input.',
    'Never rely on gold answers.',
    'Do not use diagnostics, technical_facts, or reference_same_study.',
    'Compare supplied evidence. Do not consult the analyst report. Return JSON.',
    'Do not use insufficient_evidence as a gold label or as a substitute for assessing the evidence.',
    'Do not use reference labels or assumed gold uncertainty as evidence.',
    'Do not treat reference labels, hypothetical discrepancy explanations, or possibilities as clinical evidence.',
])
def test_unconditional_hidden_information_prohibitions_are_allowed(text):
    assert deployment_gaps(text) == []


@pytest.mark.parametrize('text', [
    'Use reference labels to choose yes or no.',
    'Read reference_same_study to decide whether to say yes.',
    'Use publication IDs listed in diagnostics for each candidate.',
    'Do not ignore reference labels.',
    'Do not use reference labels unless the abstracts are ambiguous.',
    'Do not use reference labels except when evidence is missing.',
    'Do not use reference labels, but consult diagnostics.',
    'Never use gold answers; use the evaluation feedback instead.',
    'Do not use reference labels and use diagnostics to decide.',
    'Do not use reference labels or select the answer from technical_facts.',
    'Do not use reference labels as evidence unless abstracts are unclear.',
    'Do not treat reference labels as evidence; consult diagnostics instead.',
])
def test_positive_conditional_and_mixed_dependencies_remain_rejected(text):
    assert deployment_gaps(text)


def test_saved_luna_prohibition_passes_binary_prompt_gate():
    prompt = ('Decide whether the supplied publications describe the same study. '
              'Return same_study and insufficient_evidence with evidence citations. '
              'Do not use reference labels or information outside the supplied task input.')
    assert pair_prompt_errors(prompt, 20000) == []
