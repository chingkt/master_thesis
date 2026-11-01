import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('fulltext_ablation', Path(__file__).parents[1] / 'scripts/evaluate_alessandro_fulltext.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_selection_is_balanced_deterministic_and_nested_in_full_sweep():
    queries = [{'query_id':str(i),'source_study_id':str(i),
                'expected_decision':'match_existing' if i < 1000 else 'create_new'} for i in range(2000)]
    pilot = module.select_queries(queries,100)
    assert pilot == module.select_queries(list(reversed(queries)),100)
    assert sum(q['expected_decision']=='match_existing' for q in pilot)==50
    assert len({q['source_study_id'] for q in pilot})==100
    assert {q['query_id'] for q in pilot} <= {q['query_id'] for q in module.select_queries(queries,2000)}
    with pytest.raises(ValueError):
        module.select_queries(queries,200)


def test_selection_rejects_nonindependent_studies():
    queries = [{'query_id':str(i),'source_study_id':'same',
                'expected_decision':'match_existing' if i < 50 else 'create_new'} for i in range(100)]
    with pytest.raises(ValueError,match='distinct source study'):
        module.select_queries(queries,100)


def test_paid_embedding_calls_are_blocked():
    with pytest.raises(RuntimeError,match='Paid embedding calls blocked'):
        module.StoredVectorsOnly().embed_query('missing')
    with pytest.raises(RuntimeError,match='Paid embedding calls blocked'):
        module.StoredVectorsOnly().embed_documents(['missing'])
