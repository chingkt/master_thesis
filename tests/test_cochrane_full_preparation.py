"""Offline scope and exclusion checks for full-corpus preparation."""
from pathlib import Path
import importlib.util
import json
import hashlib
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('cochrane_full_preparation', ROOT/'scripts/prepare_cochrane_full_evaluation.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(tmp_path, monkeypatch, *, exclude_query=False):
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setenv('MATCHER_LLM_PROVIDER', 'openai_compatible')
    monkeypatch.setenv('MATCHER_LLM_MODEL', 'google/gemma-4-26B-A4B-it')
    monkeypatch.setenv('GEMMA_BASE_URL', 'http://localhost:8000/v1')
    base = tmp_path/'.cache/reproducible_pipeline/07_final'
    base.mkdir(parents=True)
    def write(name, rows):
        (base/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    def publication(pid, year=2020, abstract='trial evidence'):
        return dict(publication_id=pid, publication_type='pubmed_article', pmid=pid.split(':')[-1], title='A trial', year=year, abstract=abstract, authors=[], pdf={})
    write('publications.jsonl', [publication('pmid:1'),publication('pmid:2',2021),publication('pmid:3'),publication('pmid:4'),publication('pmid:27885969',2022,'a'*81020)])
    def study(sid,pids):
        return dict(study_id=sid,publication_ids=pids,category_ids=['test'],study_entity_ids=[])
    selected=[study('existing',['pmid:1','pmid:2']), study('new',['pmid:3'])]
    background=study('background',['pmid:4','pmid:27885969'])
    if exclude_query:selected.append(background)
    write('selected_evaluation_dataset.jsonl',selected)
    write('vector_dataset.jsonl',[study('existing',['pmid:1','pmid:2']),study('new',['pmid:3']),background])
    write('study_entities.jsonl',[]);write('publication_files.jsonl',[])
    dest=tmp_path/'.cache/study_matcher/comparison_reader_pipelines/comparison-reader-gemma-v4/frozen'
    dest.mkdir(parents=True)
    hashes={}
    for role,name in [('main','main.txt'),('comparison','comparison.txt')]:
        content='Synthetic '+role+' instructions'
        (dest/name).write_text(content)
        hashes[role]=hashlib.sha256(content.encode()).hexdigest()
    (dest/'pair.json').write_text(json.dumps({r:{'sha256':h} for r,h in hashes.items()}))
    config=tmp_path/'configs/matcher.cochrane-full.toml';config.parent.mkdir()
    text=(ROOT/'configs/matcher.cochrane-full.toml').read_text()
    for old,new in [('expected_queries = 32403','expected_queries = 2'),('expected_existing_queries = 7771','expected_existing_queries = 1'),('expected_new_queries = 24632','expected_new_queries = 1'),('expected_retrieval_studies = 72545','expected_retrieval_studies = 3'),('expected_retrieval_publications = 100892','expected_retrieval_publications = 4')]:text=text.replace(old,new)
    text=text.replace('a653af7d65a78e73cc6f38ef99d6362e48c6b4bbb69232e366993994fb68fd64',hashes['main']).replace('fbf18405475a36a9101ebdd176a9e57a3604fc14130b88315df1b21f0e19de7b',hashes['comparison'])
    config.write_text(text)
    return config


def test_preserves_all_queries_and_background_study_when_skipping_one_publication(tmp_path,monkeypatch):
    config=fixture(tmp_path,monkeypatch)
    result=module.prepare(config)
    assert result['query_count']==2
    assert result['retrieval_study_count']==3
    assert result['publication_count']==4
    assert result['existing_study_query_count']==result['new_study_query_count']==1
    output=tmp_path/'.cache/study_matcher/samples/cochrane-mesh-full-v1'
    queries=[json.loads(l) for l in (output/'benchmark_queries.jsonl').read_text().splitlines()]
    assert {q['query_publication_id'] for q in queries}=={'pmid:2','pmid:3'}
    pubs=[json.loads(l) for l in (output/'publication_profiles.jsonl').read_text().splitlines()]
    assert 'pmid:27885969' not in {r['publication_id'] for r in pubs}
    assert any(r['publication_id']=='pmid:4' for r in pubs)
    exclusions=json.loads((output/'exclusions.json').read_text())
    assert exclusions['evaluation_labels_changed']==0
    assert exclusions['study_impact'][0]['retained_publication_ids']==['pmid:4']
    # A second preparation must validate saved artifacts, rather than rewrite them.
    assert module.prepare(config)==result
    (output/'benchmark_queries.jsonl').write_text('tampered\n')
    with pytest.raises(AssertionError):module.prepare(config)


def test_rejects_silent_query_replacement_when_exclusion_hits_an_incoming_publication(tmp_path,monkeypatch):
    config=fixture(tmp_path,monkeypatch,exclude_query=True)
    with pytest.raises(AssertionError,match='Exclusion affects a query'):
        module.prepare(config)


def test_string_year_participates_in_latest_publication_selection(tmp_path, monkeypatch):
    config = fixture(tmp_path, monkeypatch)
    source = tmp_path / '.cache/reproducible_pipeline/07_final/publications.jsonl'
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    rows[0]['year'] = '2022'
    source.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    output = tmp_path / 'staged'
    module.prepare(config, output_dir=output)

    queries = [json.loads(line) for line in (output / 'benchmark_queries.jsonl').read_text().splitlines()]
    existing = next(query for query in queries if query['expected_decision'] == 'match_existing')
    assert existing['query_publication_id'] == 'pmid:1'
    assert existing['query_year'] == 2022
    profile = next(json.loads(line) for line in (output / 'publication_profiles.jsonl').read_text().splitlines()
                   if '"publication_id":"pmid:1"' in line)
    assert profile['year'] == 2022
    assert json.loads(source.read_text().splitlines()[0])['year'] == '2022'
