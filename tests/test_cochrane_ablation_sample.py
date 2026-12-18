import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('cochrane_sample',Path(__file__).resolve().parents[1]/'scripts/freeze_cochrane_ablation_sample.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_metadata_strata_weights_and_determinism_do_not_depend_on_input_order():
    queries=[];pdf={}
    for kind in ['match_existing','create_new']:
        for available in [True,False]:
            for i in range(4):
                qid=f'{kind}-{available}-{i}'
                queries.append(dict(query_id=qid,source_study_id='s-'+qid,query_publication_id='p-'+qid,
                                    expected_decision=kind,category_ids=['cancer']))
                pdf['p-'+qid]=available
    chosen=m.select(queries,pdf,per_stratum=2)
    other=m.select(list(reversed(queries)),pdf,per_stratum=2)
    assert {q['query_id'] for q in chosen['queries']}=={q['query_id'] for q in other['queries']}
    assert len(chosen['queries'])==8
    assert sum(q['population_weight'] for q in chosen['queries'])==len(queries)
    assert all(s['population']==4 and s['sample']==2 for s in chosen['strata'])
    with pytest.raises(ValueError,match='too small'):m.select(queries,pdf,per_stratum=5)
