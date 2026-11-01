"""Prepare/run a versioned full-text main-agent GEPA stage after comparison selection."""
import argparse
from pathlib import Path
import shutil,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_matcher.config import load_config
from study_matcher.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from study_matcher.pdf_mapping import mapped_profiles
from study_matcher.prompt_optimization import index_prompt_optimization,run_prompt_optimization
from study_matcher.agent import MANAGER_PROMPT
from study_matcher.io import sha256_text

class CachedOnly:
    def embed_documents(self,texts):raise RuntimeError('Paid embedding calls blocked')
    def embed_query(self,text):raise RuntimeError('Paid embedding calls blocked')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--setup',choices=['original','binary'],required=True)
    p.add_argument('--comparison-prompt',type=Path,required=True,help='Selected new full-text comparison best_prompt.txt')
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--run-id')
    a=p.parse_args()
    if not a.comparison_prompt.is_file() or not a.comparison_prompt.read_text().strip():p.error('Select an existing nonempty comparison prompt')
    base=ROOT/('matcher.alessandro-main-frozen-c1.toml' if a.setup=='original' else 'matcher.alessandro-main-pairwise-c3.toml')
    original=load_config(base)
    name=original.prompt_optimization.name+'-fulltext-v1'
    text=base.read_text().replace('[paths]\n','[paths]\npdf_store_dir = ".cache/pdf_stores/alessandro_pdfs"\n',1)
    text=text.replace('full_text_enabled = false','full_text_enabled = true',1).replace('name = "'+original.prompt_optimization.name+'"','name = "'+name+'"',1)
    text=text.replace('reflection_model = "${GEPA_REFLECTION_MODEL}"','reflection_model = "openai/${MATCHER_LLM_MODEL}"')
    text=text.replace('failure_analysis_max_calls = 10','failure_analysis_max_calls = 20')
    text=text.replace('failure_analysis_max_read_chars = 150000','failure_analysis_max_read_chars = 300000')
    text=text.replace('failure_analysis_page_chars = 16000','failure_analysis_page_chars = 24000')
    config_path=ROOT/f'matcher.alessandro-{a.setup}-main-fulltext-gepa.toml'
    if config_path.exists() and config_path.read_text()!=text:raise ValueError('Existing full-text config differs')
    if not config_path.exists():config_path.write_text(text)
    c=load_config(config_path)
    if c.agent.provider!='openai_compatible' or 'gemma' not in c.agent.model.casefold() or c.prompt_optimization.reflection_model!='openai/'+c.agent.model:raise ValueError('Gemma-only roles required')
    mapping=ROOT/'.cache/study_matcher/pdf_mappings/alessandro-local-pdfs-v1'
    source=original.optimization_dataset_dir;target=c.optimization_dataset_dir
    inputs=['publication_profiles.jsonl','study_profiles.jsonl','benchmark_queries.jsonl','sample_summary.json','manifest.json']
    seed=ROOT/'prompts/study_matcher/pairwise/manager_seed.txt' if a.setup=='binary' else None
    context={'source_manifest_sha256':sha256_file(source/'manifest.json'),'mapping_manifest_sha256':sha256_file(mapping/'manifest.json'),
             'comparison_prompt_sha256':sha256_file(a.comparison_prompt),'config_hash':c.config_hash,
             'preparer_sha256':sha256_file(Path(__file__)),
             'manager_seed_sha256':sha256_file(seed) if seed else sha256_text(MANAGER_PROMPT),
             'source_input_sha256':{f'{s}/{name}':sha256_file(source/s/name) for s in ['train','validation'] for name in inputs}}
    if not target.exists():
        target.mkdir(parents=True)
        for split in ['train','validation']:
            dest=target/split;dest.mkdir()
            for name in inputs:
                if name=='publication_profiles.jsonl':write_jsonl(dest/name,mapped_profiles(list(read_jsonl(source/split/name)),mapping))
                else:shutil.copyfile(source/split/name,dest/name)
        metadata=read_json(source/'manifest.json')
        metadata.update(name=c.prompt_optimization.name,config_hash=c.config_hash,fulltext_context=context,
                        prepared_by_sha256=sha256_file(Path(__file__)),
                        frozen_comparison_sha256=context['comparison_prompt_sha256'],manager_seed_sha256=context['manager_seed_sha256'],
                        prepared_input_sha256={str((target/s/name).relative_to(target)):sha256_file(target/s/name) for s in ['train','validation'] for name in inputs})
        write_json(target/'manifest.json',metadata)
    metadata=read_json(target/'manifest.json')
    if metadata.get('fulltext_context')!=context:raise ValueError('Prepared full-text dataset differs; use a new version')
    for name,digest in metadata['prepared_input_sha256'].items():
        if sha256_file(target/name)!=digest:raise ValueError('Prepared input changed')
    study_sets=[]
    for split,count in [('train',800),('validation',200)]:
        queries=list(read_jsonl(target/split/'benchmark_queries.jsonl'))
        if len(queries)!=count:raise ValueError('Unexpected main-agent split size')
        study_sets.append({q['source_study_id'] for q in queries})
    if study_sets[0]&study_sets[1]:raise ValueError('Main-agent source studies overlap across splits')
    print('Prepared new full-text 800/200 main-agent dataset; task Gemma, analyst/reflection high, replay32, paid embeddings blocked.',flush=True)
    if a.prepare_only:return
    if not a.run_id or Path(a.run_id).name!=a.run_id or a.run_id in {'.','..'}:p.error('Provide a new plain --run-id')
    indexed=index_prompt_optimization(c,embedding_client=CachedOnly())
    for split,count in [('train',800),('validation',200)]:
        if indexed['splits'][split]['optimization_eligible_query_count']!=count:raise ValueError('Some intended queries are ineligible')
    print(run_prompt_optimization(c,run_id=a.run_id,components=('manager',),seed_prompt_path=seed,
        comparison_prompt_path=a.comparison_prompt,failure_analysis_enabled=True,
        regression_replay_size=32,reflection_minibatch_size=32,max_metric_calls=10000,embedding_client=CachedOnly()))
if __name__=='__main__':main()
