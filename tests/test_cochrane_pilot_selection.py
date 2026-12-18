import importlib.util
from pathlib import Path
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('cochrane_pilot',ROOT/'scripts/run_cochrane_matcher_pilot.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_fixed_pilot_covers_pdf_strata_and_stays_deterministic_when_all_categories_used():
    pubs={};studies={};queries=[]
    for i,(existing,incoming,companion) in enumerate([
        (True,True,True),(True,True,False),(True,False,False),
        (False,True,False),(False,False,False),(False,False,False)]):
        pid,sid=f'p{i}',f's{i}'
        pubs[pid]={'publication_id':pid,'local_pdf':{'relative_path':pid+'.pdf'} if incoming else None}
        ids=[pid]
        if existing:
            other=pid+'-companion';ids.append(other)
            pubs[other]={'publication_id':other,'local_pdf':{'relative_path':other+'.pdf'} if companion else None}
        studies[sid]={'study_id':sid,'publication_ids':ids}
        queries.append({'query_id':'q'+str(i),'query_publication_id':pid,'source_study_id':sid,
            'expected_decision':'match_existing' if existing else 'create_new','category_ids':['same-domain']})
    first=m.select_queries(queries,pubs,studies)
    assert first==m.select_queries(list(reversed(queries)),pubs,studies)
    assert len(first)==len({r['query']['query_id'] for r in first})==6
    assert [r['query']['expected_decision'] for r in first].count('match_existing')==3
    assert [(r['incoming_pdf'],r['companion_pdf']) for r in first[:3]]==[(True,True),(True,False),(False,False)]
    with pytest.raises(ValueError,match='stratum missing'):
        m.select_queries(queries[1:],pubs,studies)
