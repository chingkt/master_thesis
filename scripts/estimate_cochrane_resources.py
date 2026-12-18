"""Offline token/cache/storage estimate for the proposed full Cochrane run."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import hashlib,json,os,sqlite3,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from study_matcher.config import load_config
from study_matcher.dataset import build_publication_profile
from study_matcher.vector_store import _publication_vector_texts


def directory_size(path):
    totals=Counter()
    for folder,_,files in os.walk(path):
        for name in files:
            p=Path(folder)/name
            try:
                st=p.stat();totals['allocated_bytes']+=st.st_blocks*512;totals['logical_bytes']+=st.st_size;totals['files']+=1
            except OSError:pass
    return dict(totals)


def main():
    started=time.monotonic()
    import tiktoken
    encoding=tiktoken.encoding_for_model('text-embedding-3-small')
    config=load_config(ROOT/'configs/matcher.toml')
    source=ROOT/'.cache/reproducible_pipeline/07_final/publications.jsonl'
    cache=ROOT/'.cache/study_matcher/embedding_cache.sqlite3'
    cx=sqlite3.connect('file:'+str(cache)+'?mode=ro',uri=True)
    try:
        cached={(n,h) for n,h in cx.execute('SELECT vector_name,text_sha256 FROM embeddings WHERE provider=? AND model=? AND dimensions=?',('openai','text-embedding-3-small',1536))}
        total_cache_rows=cx.execute('SELECT count(*) FROM embeddings').fetchone()[0]
    finally:cx.close()
    seen=set();counts=Counter();byvector={};bytype={};oversized=[];profilebytes=0
    for i,line in enumerate(source.open(),1):
        row=json.loads(line);profile=build_publication_profile(config,row)
        counts['publications']+=1
        if not profile['embedding_eligible']:
            counts['textless_profiles']+=1;continue
        counts['eligible_publications']+=1
        profilebytes+=len(json.dumps(profile,ensure_ascii=False).encode())+1
        kind=row['publication_type'];bytype.setdefault(kind,Counter());bytype[kind]['publications']+=1
        for name,text in _publication_vector_texts(profile).items():
            counts['vector_slots']+=1;key=(name,hashlib.sha256(text.encode()).hexdigest())
            if key in seen:counts['duplicate_vector_inputs']+=1;continue
            seen.add(key);n=len(encoding.encode(text));counts['gross_unique_tokens']+=n;counts['unique_vectors']+=1
            v=byvector.setdefault(name,Counter());v['gross_tokens']+=n;v['unique_vectors']+=1
            bytype[kind]['gross_tokens']+=n
            if key in cached:counts['cached_vectors']+=1;counts['cached_tokens']+=n
            else:
                counts['uncached_vectors']+=1;counts['uncached_tokens']+=n;v['uncached_tokens']+=n
            if n>8192:oversized.append({'publication_id':row['publication_id'],'vector':name,'tokens':n})
        if i%20000==0:print('Counted',i,'publications',flush=True)
    runs=[]
    names=['alessandro-independent-three-arm-2k-v1-seeds','alessandro-independent-three-arm-2k-v1-c2-c7',
        'alessandro-fresh-heldout-2k-seeds-vs-c2-c7-v1-baseline','alessandro-fresh-heldout-2k-seeds-vs-c2-c7-v1-challenger']
    for name in names:
        run=ROOT/'.cache/study_matcher/runs'/name
        size=directory_size(run)
        count=sum(1 for _ in (run/'predictions.jsonl').open())
        components={p.name:directory_size(p) if p.is_dir() else {'allocated_bytes':p.stat().st_blocks*512,'logical_bytes':p.stat().st_size} for p in run.iterdir()}
        runs.append({'run':name,'queries':count,**size,'extrapolated_allocated_gib_32403':size['allocated_bytes']/count*32403/2**30,'components':components})
    indexes=[]
    for sample in ['alessandro-independent-3arm-2k-v1','alessandro-heldout-2k-pdfs-v1']:
        m=json.loads((ROOT/'.cache/study_matcher/samples'/sample/'index_manifest.json').read_text())
        collection=ROOT/'.cache/study_matcher/qdrant/collections'/m['collection_name']
        size=directory_size(collection)
        indexes.append({'sample':sample,'publications':m['indexed_publication_count'],'new_input_tokens':m['estimated_embedding_input_tokens'],
            'past_estimated_usd':m['estimated_embedding_input_tokens']*.02/1e6,**size,
            'extrapolated_allocated_gib_full_corpus':size['allocated_bytes']/m['indexed_publication_count']*counts['eligible_publications']/2**30})
    result={'date':'2026-11-15','method':'Exact current profile/vector builders, cl100k tokenizer, unique vector-name/text hash keys; SQLite read-only; no index or API calls. Storage uses allocated file blocks; extrapolations are estimates, not reserved disk.',
        'scope':{'retrieval_studies':72545,'retrieval_publications':100893,'queries_per_setup':32403,'vectors_per_point':5,'dimensions':1536},
        'embedding_counts':dict(counts),'by_vector':{k:dict(v) for k,v in byvector.items()},'by_publication_type':{k:dict(v) for k,v in bytype.items()},
        'embedding_price':{'usd_per_million_tokens':.02,'gross_usd':counts['gross_unique_tokens']*.02/1e6,'uncached_usd':counts['uncached_tokens']*.02/1e6,'source':'https://openrouter.ai/openai/text-embedding-3-small/providers'},
        'inputs_over_8192_tokens':{'count':len(oversized),'largest':sorted(oversized,key=lambda x:-x['tokens'])[:20]},
        'shared_storage':{'raw_float32_vectors_gib':counts['vector_slots']*1536*4/2**30,'new_cache_raw_vector_gib':counts['uncached_vectors']*1536*4/2**30,
            'existing_sqlite_bytes':cache.stat().st_size,'existing_cache_rows':total_cache_rows,'extrapolated_new_cache_gib':cache.stat().st_size/total_cache_rows*counts['uncached_vectors']/2**30,
            'estimated_publication_profiles_gib':profilebytes/2**30},
        'past_indexes':indexes,'past_complete_runs':runs,'free_disk_gib_at_estimate':__import__('shutil').disk_usage(ROOT).free/2**30,'seconds':time.monotonic()-started}
    output=ROOT/'thesis/evidence/cochrane_resource_estimate_2026-11-15.json';output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['past_complete_runs','past_indexes','by_vector','by_publication_type']},indent=2))
    print('INDEX EXTRAPOLATIONS',[(r['sample'],r['extrapolated_allocated_gib_full_corpus']) for r in indexes]);print('RUN EXTRAPOLATIONS',[(r['run'],r['extrapolated_allocated_gib_32403']) for r in runs])
if __name__=='__main__':main()
