from copy import deepcopy
from study_matcher.fulltext_optimization import enrich_row,packet_sources
from study_matcher.io import canonical_json,sha256_text


def row():
    p={'identity_question':'Compare identity','query_publication':{'publication_id':'P1','title':'Incoming'},
       'candidate_study':{'study_id':'S1','publications':[{'publication_id':'P2','title':'Candidate'}]},'targeted_full_text_evidence':{}}
    return {'input':p,'packet_sha256':sha256_text(canonical_json(p)),'expected_same_study':True,
            'provenance':{'aliases':{'bibliographic_report:12':'P1','bibliographic_report:34':'P2','study:private':'S1'}}}


def test_enrichment_is_alias_safe_label_independent_and_nonmutating():
    original=row();before=deepcopy(original)
    results={source:{'publication_id':source,'relative_path':source.split(':')[1]+'.pdf','pdf_sha256':'private-hash',
                     'status':'evidence_found','snippets':[{'page_number':2,'excerpt':'Shared clinical evidence'}]}
             for source in packet_sources(original).values()}
    enriched=enrich_row(original,results)
    assert original==before
    assert enriched['expected_same_study']==original['expected_same_study']
    assert enriched['packet_sha256']==sha256_text(canonical_json(enriched['input']))
    assert enriched['input']['candidate_study']==original['input']['candidate_study']
    e=enriched['input']['targeted_full_text_evidence']
    assert set(e)=={'P1','P2'} and e['P1'][0]['publication_id']=='P1'
    text=canonical_json(enriched['input'])
    assert 'bibliographic_report:' not in text and 'relative_path' not in text and 'private-hash' not in text
    alternate=deepcopy(original);alternate['expected_same_study']=False
    assert enrich_row(alternate,results)['input']==enriched['input']


def test_multiple_candidates_missing_evidence_and_scopes():
    original=row();p=original['input'];p['candidate_studies']=[p.pop('candidate_study')]
    results={source:{'status':'unavailable','failure_reason':'no_local_pdf','snippets':[]} for source in packet_sources(original).values()}
    updated=enrich_row(original,results)
    assert updated['input']['targeted_full_text_evidence']['P2'][0]['status']=='unavailable'
    assert set(updated['input'])==set(p)


def test_new_dataset_preserves_split_and_rejects_modified_source(tmp_path):
    from study_matcher.fulltext_optimization import prepare_dataset
    from study_matcher.io import write_json,write_jsonl,sha256_file,read_jsonl
    from study_matcher.comparison_dataset import load_comparison_dataset
    import pytest
    source=tmp_path/'source';source.mkdir()
    for split in ['train','validation']:
        r=row();r.update(example_id=split+':q',query_id=split+':q',source_study_id=split+':study',split=split,expected_study_id='S1')
        r['provenance']['candidate_source_study_id']=r['source_study_id']
        write_jsonl(source/(split+'.jsonl'),[r])
    write_json(source/'manifest.json',{'schema_version':'binary-study-pairs-v1','excluded_study_ids':[],
        'files':{s+'.jsonl':sha256_file(source/(s+'.jsonl')) for s in ['train','validation']},'splits':{}})
    # A binary cohort must be balanced; use one positive and one negative per split.
    for split in ['train','validation']:
        positive=next(read_jsonl(source/(split+'.jsonl')))
        negative=deepcopy(positive);negative.update(example_id=split+':q2',query_id=split+':q2',source_study_id=split+':study2',expected_same_study=False,expected_study_id=None)
        negative['provenance']['candidate_source_study_id']='other'
        write_jsonl(source/(split+'.jsonl'),[positive,negative])
    from study_matcher.io import read_json
    m=read_json(source/'manifest.json');m['files']={s+'.jsonl':sha256_file(source/(s+'.jsonl')) for s in ['train','validation']};write_json(source/'manifest.json',m)
    results={pid:{'status':'evidence_found','snippets':[{'page_number':1,'excerpt':'Visible trial evidence'}]} for pid in packet_sources(row()).values()}
    out=tmp_path/'new'
    prepared=prepare_dataset(source,out,results,{'version':'v1'})
    assert prepared['fulltext_summary']['train']['cases_with_snippets']==2
    original=load_comparison_dataset(source)[1];new=load_comparison_dataset(out)[1]
    for split in original:
        assert [(r['query_id'],r['source_study_id'],r['expected_same_study']) for r in original[split]]==[(r['query_id'],r['source_study_id'],r['expected_same_study']) for r in new[split]]
    assert prepare_dataset(source,out,results,{'version':'v1'})==prepared
    with pytest.raises(ValueError,match='version differs'):
        prepare_dataset(source,out,results,{'version':'v2'})


def test_reflection_feedback_includes_pdf_evidence_for_both_interfaces():
    from study_matcher.comparison_feedback import bounded_feedback
    for binary in [True,False]:
        r=row()
        if not binary:r['input']['candidate_studies']=[r['input'].pop('candidate_study')]
        r['input']['targeted_full_text_evidence']={'P1':[{'status':'evidence_found','snippets':[{'page_number':2,'excerpt':'Unique trial evidence'}]}]}
        result=bounded_feedback(r)
        assert 'Unique trial evidence' in result['evidence']['targeted_full_text_evidence']['text']
