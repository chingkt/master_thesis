import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('reflection_check', Path(__file__).parents[1]/'scripts/check_comparison_reflection.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_selection_preserves_controls_and_rejects_validation():
    decision = {'minibatch_ids': [f'train:{i}' for i in range(12)], 'parent_scores': [-1]*4+[1]*8}
    chosen = module.select_ids(decision, 8)
    assert len(set(chosen)) == 8
    assert set(f'train:{i}' for i in range(4)) <= set(chosen)
    decision['minibatch_ids'][0] = 'validation:0'
    with pytest.raises(ValueError, match='training'):
        module.select_ids(decision, 8)


def test_paired_uses_ids_not_completion_order_and_counts_regressions():
    before = [{'example_id':'a','score':1,'outcome':'correct'}, {'example_id':'b','score':-1,'outcome':'invalid_output'}]
    after = [{'example_id':'b','score':1,'outcome':'correct'}, {'example_id':'a','score':0,'outcome':'missed_match'}]
    result = module.paired(before, after)
    assert result['utility_delta'] == .5
    assert result['fixes'] == ['b'] and result['regressions'] == ['a']
    with pytest.raises(ValueError, match='IDs differ'):
        module.paired(before, after[:1])
