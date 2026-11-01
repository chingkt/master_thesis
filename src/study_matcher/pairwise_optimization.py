"""Binary evaluator; shares GEPA/replay and evidence-audited analyst infrastructure."""
from .agent import execute_comparison
from .comparison_optimization import ComparisonEvaluator
from .models import StudyVerification
from .pairwise_contract import PAIRWISE_OBJECTIVE, PAIRWISE_ERRORS
import re


def pair_prompt_errors(prompt, max_chars):
    from .comparison_optimization import prompt_errors
    errors = prompt_errors(prompt, max_chars)
    if re.search(r'\b(CandidateComparison|best_study_id|compatible_study_ids|contradictory_study_ids|dimension_assessments|candidate_studies)\b', prompt):
        errors.append('obsolete_multi_candidate_schema')
    return errors


def judge_pair(example, output):
    target = example['expected_same_study']
    try:
        response = StudyVerification.model_validate(output)
    except (ValueError, TypeError):
        return {'score': -1., 'outcome': 'invalid_output', 'errors': ['schema_invalid'],
                'selection_correct': False, 'valid_output': False, 'false_support': False}
    packet = example['input']
    allowed = {packet['query_publication']['publication_id']} | {
        p['publication_id'] for p in packet['candidate_study']['publications']}
    errors = ['citation_outside_candidate_evidence'] if set(response.evidence_publication_ids) - allowed else []
    false_yes = response.same_study and not target
    correct = response.same_study == target
    outcome, score = ('correct', 1.) if correct else ('false_support', -1.) if false_yes else ('missed_match', 0.)
    if errors:
        outcome, score = 'invalid_output', -1.
    return {'score': score, 'outcome': outcome, 'errors': errors, 'selection_correct': correct,
            'valid_output': not errors, 'false_support': false_yes}


class PairwiseEvaluator(ComparisonEvaluator):
    pairwise = True
    output_schema = StudyVerification
    objective = PAIRWISE_OBJECTIVE
    error_guide = PAIRWISE_ERRORS

    def prompt_errors(self, prompt):
        return pair_prompt_errors(prompt, self.config.prompt_optimization.max_prompt_chars)

    def judge(self, example, output):
        return judge_pair(example, output)
