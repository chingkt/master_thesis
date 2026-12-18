import json
from pathlib import Path
import sqlite3
import pytest
from study_matcher.disk_backed_corpus import build_corpus, Connections, ProfileMapping, DiskEvidenceIndex
from study_matcher.retrieval import PublicationEvidenceIndex


def fixture(tmp_path):
    pubs = {
        'p3':dict(publication_id='p3',publication_type='pubmed_article',title='Rare lupus follow-up',abstract='Trial subset and response '*15,authors=['Kévin'],doi='10.1000/a',registration_ids=['NCT00000001']),
        'p1':dict(publication_id='p1',publication_type='pubmed_article',title='Rare lupus trial',abstract='Trial response',authors=['Kévin'],doi='https://doi.org/10.1000/a',registration_ids=['NCT00000001']),
        'p2':dict(publication_id='p2',publication_type='who_trial',title='Common unrelated trial',abstract='',authors=[],registration_ids=['NCT00000001'],who_fields={'primary_outcome':'pain'}),
        'p4':dict(publication_id='p4',publication_type='pubmed_article',title='',abstract='',authors=[]),
    }
    studies={'s1':dict(study_id='s1',publication_ids=['p1','p3'],characteristics={'notes':['complete evidence']}),
             's2':dict(study_id='s2',publication_ids=['p2','p4'])}
    sample=tmp_path/'sample';sample.mkdir()
    for name,rows in [('publication_profiles.jsonl',pubs.values()),('study_profiles.jsonl',studies.values())]:
        (sample/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    path=tmp_path/'index.sqlite3';build_corpus(sample,path)
    return pubs,studies,sample,path


def test_identical_lexical_scores_identifier_ambiguity_and_query_masking(tmp_path):
    pubs,studies,_,path=fixture(tmp_path)
    original=PublicationEvidenceIndex(pubs,studies)
    disk=DiskEvidenceIndex(Connections(path))
    assert disk.average_length==original.average_length
    for profile in pubs.values():
        for limit in [1,2,10]:
            a=original.lexical_search(profile,publication_limit=limit)
            b=disk.lexical_search(profile,publication_limit=limit)
            assert a==b
            assert all(r['publication_id']!=profile['publication_id'] for r in b)
        assert original.identifier_search(profile)==disk.identifier_search(profile)


def test_full_profiles_round_trip_lru_eviction_and_read_only(tmp_path):
    pubs,studies,_,path=fixture(tmp_path)
    connections=Connections(path)
    mapping=ProfileMapping(connections,'publications',cache_size=1)
    assert list(mapping)==list(pubs)
    assert len(mapping)==len(pubs)
    for pid,profile in pubs.items():assert mapping[pid]==profile
    assert len(mapping.local.cache)==1
    assert mapping['p3']==pubs['p3']
    assert mapping.get('missing') is None
    assert ProfileMapping(connections,'studies')['s1']==studies['s1']
    with pytest.raises(sqlite3.OperationalError):connections.get().execute('DELETE FROM publications')


def test_existing_database_rejects_changed_source(tmp_path):
    _,_,sample,path=fixture(tmp_path)
    before=build_corpus(sample,path)
    assert build_corpus(sample,path)==before
    with (sample/'publication_profiles.jsonl').open('a') as f:f.write('\n')
    with pytest.raises(ValueError,match='identity changed'):build_corpus(sample,path)
