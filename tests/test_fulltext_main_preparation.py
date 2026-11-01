import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest
from study_matcher.io import read_jsonl,write_json,write_jsonl
spec=importlib.util.spec_from_file_location('fulltext_main',Path(__file__).parents[1]/'scripts/run_fulltext_main_gepa.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_prepare_only_preserves_all_queries_adds_pdf_links_and_pins_prompt(tmp_path,monkeypatch):
    source=tmp_path/'old';target=tmp_path/'new'
    for split,count in [('train',800),('validation',200)]:
        write_jsonl(source/split/'publication_profiles.jsonl',[{'publication_id':'bibliographic_report:1','title':'Preserve title','local_pdf':None}])
        write_jsonl(source/split/'study_profiles.jsonl',[{'study_id':'background','publication_ids':[]}])
        write_jsonl(source/split/'benchmark_queries.jsonl',[{'query_id':f'{split}:{i}','source_study_id':f'{split}:study:{i}'} for i in range(count)])
        for name in ['sample_summary.json','manifest.json']:write_json(source/split/name,{})
    write_json(source/'manifest.json',{'name':'old','config_hash':'old'})
    mapping=tmp_path/'.cache/study_matcher/pdf_mappings/alessandro-local-pdfs-v1'
    write_json(mapping/'manifest.json',{})
    (tmp_path/'matcher.alessandro-main-frozen-c1.toml').write_text('[paths]\nname = "old"\nfull_text_enabled = false\nreflection_model = "${GEPA_REFLECTION_MODEL}"\n')
    frozen=tmp_path/'comparison.txt';frozen.write_text('Selected new full-text prompt')
    agent=SimpleNamespace(provider='openai_compatible',model='gemma-test')
    original=SimpleNamespace(prompt_optimization=SimpleNamespace(name='old'),optimization_dataset_dir=source)
    current=SimpleNamespace(agent=agent,prompt_optimization=SimpleNamespace(name='old-fulltext-v1',reflection_model='openai/gemma-test'),optimization_dataset_dir=target,config_hash='new')
    monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setattr(module,'load_config',lambda p:original if p.name=='matcher.alessandro-main-frozen-c1.toml' else current)
    def attach(rows,mapping):return [{**r,'local_pdf':{'relative_path':'1.pdf','sha256':'hash','size_bytes':1}} for r in rows]
    monkeypatch.setattr(module,'mapped_profiles',attach)
    monkeypatch.setattr(module,'index_prompt_optimization',lambda *a,**k:pytest.fail('Prepare-only must not index or embed'))
    monkeypatch.setattr('sys.argv',['run','--setup','original','--comparison-prompt',str(frozen),'--prepare-only'])
    module.main()
    for split in ['train','validation']:
        assert list(read_jsonl(source/split/'benchmark_queries.jsonl'))==list(read_jsonl(target/split/'benchmark_queries.jsonl'))
        assert next(read_jsonl(source/split/'publication_profiles.jsonl'))['local_pdf'] is None
        assert next(read_jsonl(target/split/'publication_profiles.jsonl'))['local_pdf']['relative_path']=='1.pdf'
    module.main()  # Idempotent with exactly the same selected prompt and inputs.
    frozen.write_text('Different selection')
    with pytest.raises(ValueError,match='differs'):
        module.main()
