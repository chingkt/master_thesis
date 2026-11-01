"""Prepare/check Gemma-only full-text GEPA comparison cohorts. No model or embedding calls."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_matcher.config import load_config
from study_matcher.comparison_dataset import load_comparison_dataset
from study_matcher.fulltext_optimization import QUESTION,packet_sources,prepare_dataset
from study_matcher.pdf_mapping import load_pdf_mapping
from study_matcher.evidence import read_full_text_evidence
from study_matcher.io import read_json,read_jsonl,sha256_file,write_json

DATA=ROOT/'.cache/study_matcher/comparison_optimization/datasets'
ARMS={'original':('alessandro-comparison-1k-withheld76-v2','matcher.alessandro-hard-gepa.toml','prompts/study_matcher/comparison_seed.txt'),
      'binary':('alessandro-pairwise-all-comparison-failures-1k-v3','matcher.alessandro-main-pairwise-c3.toml','prompts/study_matcher/pairwise/verification_seed.txt')}
CACHE=ROOT/'.cache/study_matcher/fulltext_optimization/v1'


def config_for(arm,base):
    source=ROOT/base
    text=source.read_text().replace('[paths]\n','[paths]\npdf_store_dir = ".cache/pdf_stores/alessandro_pdfs"\n',1)
    text=text.replace('full_text_enabled = false','full_text_enabled = true',1)
    # Pin analyst and reflection to the task's Gemma model, independent of paid-pilot settings.
    text=text.replace('reflection_model = "${GEPA_REFLECTION_MODEL}"','reflection_model = "openai/${MATCHER_LLM_MODEL}"')
    text=text.replace('failure_analysis_max_calls = 10','failure_analysis_max_calls = 20')
    text=text.replace('failure_analysis_max_read_chars = 150000','failure_analysis_max_read_chars = 300000')
    text=text.replace('failure_analysis_page_chars = 16000','failure_analysis_page_chars = 24000')
    path=ROOT/f'matcher.alessandro-{arm}-fulltext-gepa.toml'
    if path.exists() and path.read_text()!=text:raise ValueError('Prepared configuration changed')
    if not path.exists():path.write_text(text)
    c=load_config(path);p=c.prompt_optimization
    if c.agent.provider!='openai_compatible' or 'gemma' not in c.agent.model.casefold() or p.reflection_model!='openai/'+c.agent.model or not c.evidence.full_text_enabled:
        raise ValueError('Gemma-only full-text configuration required')
    if p.analyst_reasoning_effort!='high' or p.reflection_reasoning_effort!='high':raise ValueError('Expected high reasoning for both optimizer roles')
    return c


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    mapping_dir=ROOT/'.cache/study_matcher/pdf_mappings/alessandro-local-pdfs-v1'
    mapping,linked=load_pdf_mapping(mapping_dir)
    configs={a:config_for(a,s[1]) for a,s in ARMS.items()}
    wanted=set();sources={}
    for arm,(name,_,_) in ARMS.items():
        manifest,splits=load_comparison_dataset(DATA/name);sources[arm]=sha256_file(DATA/name/'manifest.json')
        for rows in splits.values():
            for row in rows:wanted.update(packet_sources(row).values())
    context={'mapping_manifest_sha256':sha256_file(mapping_dir/'manifest.json'),'source_manifests':sources,'question':QUESTION,
             'evidence_code_sha256':sha256_file(ROOT/'src/study_matcher/evidence.py'),'builder_sha256':sha256_file(ROOT/'src/study_matcher/fulltext_optimization.py'),
             'excerpt_chars':configs['binary'].evidence.full_text_excerpt_chars,'max_snippets':configs['binary'].evidence.full_text_max_snippets,'max_pages':configs['binary'].evidence.full_text_max_pages}
    CACHE.mkdir(parents=True,exist_ok=True)
    if (CACHE/'context.json').exists() and read_json(CACHE/'context.json')!=context:raise ValueError('Enrichment inputs changed; use a new version')
    write_json(CACHE/'context.json',context)
    journal=CACHE/'excerpts.jsonl'
    results={r['source_publication_id']:r['result'] for r in read_jsonl(journal)} if journal.exists() else {}
    if args.check_only and wanted-set(results):raise ValueError('PDF enrichment not completed; run preparation first')
    if not args.check_only:
        def extract(pid):
            profile={'publication_id':pid,'local_pdf':linked[pid]['local_pdf']}
            return pid,read_full_text_evidence(configs['binary'],profile,question=QUESTION)
        pending=sorted(wanted-set(results))
        print(f'{len(wanted)} unique visible publications; {len(pending)} PDF extraction checks remaining; no model/embedding calls.',flush=True)
        import json
        with ThreadPoolExecutor(max_workers=4) as pool,journal.open('a') as stream:
            futures=[pool.submit(extract,pid) for pid in pending]
            for i,f in enumerate(as_completed(futures),1):
                pid,result=f.result();results[pid]=result;stream.write(json.dumps({'source_publication_id':pid,'result':result},ensure_ascii=False)+'\n');stream.flush()
                if i%100==0:print('Prepared',len(results),'/',len(wanted),'publication evidence packets',flush=True)
    report={}
    for arm,(name,_,seed) in ARMS.items():
        output=DATA/(name+'-fulltext-v1')
        if args.check_only:
            manifest,_=load_comparison_dataset(output)
            if manifest.get('fulltext_context')!=context:raise ValueError('Prepared context changed')
        else:manifest=prepare_dataset(DATA/name,output,results,context)
        report[arm]={'config':str(configs[arm].config_path),'dataset':str(output),'seed_prompt':seed,'coverage':manifest['fulltext_summary'],
                     'analyst':'Gemma high','reflection':'Gemma high','task_model':configs[arm].agent.model,
                     'analyst_limits':{'max_calls':configs[arm].prompt_optimization.failure_analysis_max_calls,'max_read_chars':configs[arm].prompt_optimization.failure_analysis_max_read_chars,'page_chars':configs[arm].prompt_optimization.failure_analysis_page_chars},
                     'seed_sha256':sha256_file(ROOT/seed),'dataset_manifest_sha256':sha256_file(output/'manifest.json')}
        print(arm,manifest['fulltext_summary'],flush=True)
        print(f'.venv/bin/python matcher.py comparison-optimize --config {configs[arm].config_path.name} --dataset {output.relative_to(ROOT)} --seed-prompt {seed} --run-id alessandro-{arm}-fulltext-gepa-v1 --minibatch-size 32 --replay-size 32 --iterations 50 --budget 10000 --analyze-failures',flush=True)
    write_json(CACHE/'readiness.json',{'stage':'isolated comparison optimization; main-agent stage requires selected new comparison prompts','arms':report,'live_calls':0,'new_embedding_calls':0,
               'limitations':['Each historical 800/200 cohort is retained; cohorts differ between setups, so this is not a controlled head-to-head architecture comparison.','Full-text results are frozen before GEPA; fixed-evidence tasks have no filesystem/PDF tools.','These are historical development cohorts, not new independent tests.']})
if __name__=='__main__':main()
