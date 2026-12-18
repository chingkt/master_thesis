"""Streaming, checkpointed Cochrane index build with paid-call and resource logs.

Default is a read-only plan. --execute performs the authorized embedding/index
work; --pause requests a graceful pause. No matcher/model evaluation is run.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import struct
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import requests
from qdrant_client import QdrantClient, models
from study_matcher.aspects import ASPECTS, ASPECT_VECTOR_NAMES, ASPECT_EMBEDDING_SCHEMA_VERSION
from study_matcher.config import load_config
from study_matcher.dataset import PROFILE_SCHEMA_VERSION
from study_matcher.embedding_cache import EmbeddingCache
from study_matcher.io import canonical_json, read_json, read_jsonl, sha256_file, sha256_text, write_json
from study_matcher.paid_endpoint import OPENROUTER_BASE_URL, openrouter_key, openrouter_model
from study_matcher.vector_store import INDEX_SCHEMA_VERSION, RETRIEVAL_SCHEMA_VERSION, collection_name, point_id, _publication_vector_texts


class Paused(RuntimeError):
    pass


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_gzip(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('wb') as f:
        f.write(gzip.compress(content, compresslevel=1)); f.flush(); os.fsync(f.fileno())
    temp.replace(path)


def bounded_batches(texts, encoding, *, max_items=64, max_tokens=60000):
    batch=[]; tokens=0
    for text in texts:
        n=len(encoding.encode(text))
        if n>8192:
            raise ValueError('An input exceeds the audited embedding token limit')
        if batch and (len(batch)>=max_items or tokens+n>max_tokens):
            yield batch,tokens; batch=[]; tokens=0
        batch.append(text);tokens+=n
    if batch:yield batch,tokens


def cache_has(cache, name, text):
    return cache.connection.execute('SELECT 1 FROM embeddings WHERE provider=? AND model=? AND dimensions=? AND vector_name=? AND text_sha256=?',
        (cache.provider,cache.model,cache.dimensions,name,sha256_text(text))).fetchone() is not None


class PaidLedger:
    """Reserve before sending; recover saved responses before issuing new work."""
    def __init__(self, directory, cap, rate):
        self.directory=directory;self.cap=cap;self.rate=rate
        directory.mkdir(parents=True,exist_ok=True)
        self.cx=sqlite3.connect(directory/'embedding_ledger.sqlite3')
        self.cx.execute('PRAGMA synchronous=FULL')
        self.cx.execute('''CREATE TABLE IF NOT EXISTS requests
            (id TEXT PRIMARY KEY,status TEXT,vector_name TEXT,keys_json TEXT,
             estimated_tokens INTEGER,reserved_usd REAL,charged_usd REAL,
             usage_json TEXT,created_utc TEXT,finished_utc TEXT)''')
        self.cx.commit()

    def charged(self):
        return self.cx.execute('SELECT coalesce(sum(charged_usd),0) FROM requests').fetchone()[0]

    def reserve(self, vector_name, texts, tokens, cache):
        request_id=uuid.uuid4().hex
        reserved=(tokens+32*len(texts))*self.rate*1.05
        if self.charged()+reserved>self.cap+1e-12:
            raise Paused('Embedding spending guard would exceed the experiment cap')
        keys=[{'provider':cache.provider,'model':cache.model,'dimensions':cache.dimensions,
               'vector_name':vector_name,'text_sha256':sha256_text(t)} for t in texts]
        self.cx.execute('INSERT INTO requests VALUES (?,?,?,?,?,?,?,?,?,?)',
            (request_id,'reserved',vector_name,json.dumps(keys),tokens,reserved,reserved,None,utc(),None))
        self.cx.commit()
        return request_id

    def settle(self, request_id, cache):
        row=self.cx.execute('SELECT keys_json,estimated_tokens,reserved_usd FROM requests WHERE id=?',(request_id,)).fetchone()
        keys=json.loads(row[0]); response_path=self.directory/'responses'/(request_id+'.json.gz')
        with gzip.open(response_path,'rt') as f:response=json.load(f)
        data=sorted(response.get('data',[]),key=lambda r:r['index'])
        if len(data)!=len(keys) or [r['index'] for r in data]!=list(range(len(keys))):
            raise ValueError('Embedding response cardinality/index mismatch; saved response retained')
        vector_hashes=[]
        for key, item in zip(keys,data,strict=True):
            vector=item['embedding']
            if len(vector)!=cache.dimensions:
                raise ValueError('Embedding response dimension mismatch; saved response retained')
            # Use the existing cache validation and float32 convention.
            text_hash=key['text_sha256']
            import math
            if not all(math.isfinite(v) for v in vector):raise ValueError('Nonfinite embedding')
            blob=struct.pack('<'+str(cache.dimensions)+'f',*vector)
            cache.connection.execute('INSERT OR IGNORE INTO embeddings VALUES (?,?,?,?,?,?)',
                (key['provider'],key['model'],key['dimensions'],key['vector_name'],text_hash,blob))
            vector_hashes.append(hashlib.sha256(blob).hexdigest())
        cache.commit()
        usage=response.get('usage') or {}
        tokens=usage.get('prompt_tokens',usage.get('total_tokens',row[1]))
        estimated=float(tokens)*self.rate
        actual=usage.get('cost')
        if actual is not None and (not isinstance(actual,(int,float)) or actual<0):
            raise ValueError('Invalid provider cost field')
        charged=max(estimated,float(actual or 0))
        metadata={k:v for k,v in response.items() if k!='data'}
        metadata.update(request_id=request_id,vector_sha256_float32=vector_hashes,
            response_retention='Vector values persisted in canonical SQLite cache; this receipt retains other response fields. Temporary full response removed only after cache and ledger commits.',
            estimated_cost_usd=estimated,provider_reported_cost_usd=actual)
        write_json(self.directory/'receipts'/(request_id+'.json'),metadata)
        self.cx.execute('UPDATE requests SET status=?,charged_usd=?,usage_json=?,finished_utc=? WHERE id=?',
            ('committed',charged,json.dumps(usage),utc(),request_id));self.cx.commit()
        response_path.unlink(missing_ok=True)
        if self.charged()>self.cap:raise Paused('Provider-reported cost exceeded spending allowance; stop further requests')

    def recover(self,cache):
        for request_id,keys_json in self.cx.execute('SELECT id,keys_json FROM requests WHERE status=?',('reserved',)).fetchall():
            response=self.directory/'responses'/(request_id+'.json.gz')
            if response.exists():
                self.settle(request_id,cache)
            else:
                raise Paused('Uncertain paid request '+request_id+': no durable response. Not automatically reissued; reconcile before resume.')

    def embed(self, cache, vector_name, texts, tokens, session):
        request_id=self.reserve(vector_name,texts,tokens,cache)
        body={'model':openrouter_model(cache.model),'input':texts,'dimensions':cache.dimensions,'encoding_format':'float'}
        atomic_gzip(self.directory/'requests'/(request_id+'.json.gz'),canonical_json(body).encode())
        # No HTTP automatic retries. A timeout may have been billed and needs review.
        response=session.post(OPENROUTER_BASE_URL+'/embeddings',headers={'Authorization':'Bearer '+openrouter_key()},json=body,timeout=(10,120))
        if response.status_code!=200:
            write_json(self.directory/'receipts'/(request_id+'.json'),{'request_id':request_id,'http_status':response.status_code,'status':'HTTP error; no embedding output committed'})
            if response.status_code in {400,401,402,403,404,413,422,429}:
                self.cx.execute('UPDATE requests SET status=?,charged_usd=0,finished_utc=? WHERE id=?',('rejected',utc(),request_id));self.cx.commit()
            raise Paused('Embedding API returned HTTP '+str(response.status_code)+'; checkpoint preserved')
        atomic_gzip(self.directory/'responses'/(request_id+'.json.gz'),response.content)
        self.settle(request_id,cache)

    def summary(self):
        totals=Counter();by_vector=Counter();actual=0.;actual_calls=0;committed=0;tokens=0
        for status,name,keys,local,charge,usage_json in self.cx.execute('SELECT status,vector_name,keys_json,estimated_tokens,charged_usd,usage_json FROM requests'):
            totals[status]+=1
            if status=='committed':
                n=len(json.loads(keys));committed+=n;by_vector[name]+=n
                usage=json.loads(usage_json or '{}');tokens+=usage.get('prompt_tokens',usage.get('total_tokens',local))
                if usage.get('cost') is not None:actual+=usage['cost'];actual_calls+=1
        return {'requests_by_status':dict(totals),'newly_embedded_unique_vectors':committed,'vectors_by_name':dict(by_vector),
                'embedding_input_tokens':tokens,'cost_guard_accounted_usd':self.charged(),'estimated_cost_usd':tokens*self.rate,
                'provider_reported_cost_usd':actual if actual_calls else None,'calls_with_provider_reported_cost':actual_calls,
                'spending_allowance_usd':self.cap,'rate_usd_per_million_tokens':self.rate*1e6}


class MemoryGuard:
    def __init__(self,directory,stop,cgroup=None, *, rss_limit_mib=768):
        self.rss_limit_mib = rss_limit_mib
        self.directory=directory;self.stop=stop;self.cgroup=cgroup;self.reason=None;self.last={};self.peaks={};self.pressure_count=0
        self.halt=threading.Event();self.thread=threading.Thread(target=self.loop,daemon=True)

    def sample(self):
        mem={k:int(v.split()[0])*1024 for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())}
        status=Path('/proc/self/status').read_text();rss=int(re.search(r'VmRSS:\s+(\d+)',status).group(1))*1024
        psi=Path('/proc/pressure/memory').read_text();match=re.search(r'full avg10=([\d.]+)',psi)
        stat=os.statvfs(self.directory)
        data={'utc':utc(),'memory_available_bytes':mem['MemAvailable'],'python_rss_bytes':rss,
              'system_swap_used_bytes':mem['SwapTotal']-mem['SwapFree'],'memory_psi_full_avg10':float(match[1]) if match else 0,
              'disk_free_bytes':stat.f_bavail*stat.f_frsize}
        if self.cgroup:
            cg=Path(self.cgroup)
            for name in ['memory.current','memory.swap.current']:
                p=cg/name
                if p.exists():data['qdrant_'+name.replace('.','_')]=int(p.read_text())
        return data

    def loop(self):
        while not self.halt.is_set():
            try:
                data=self.sample();self.last=data
                for k in ['python_rss_bytes','qdrant_memory_current','system_swap_used_bytes']:
                    self.peaks[k]=max(self.peaks.get(k,0),data.get(k,0))
                with (self.directory/'resources.jsonl').open('a') as f:f.write(json.dumps(data)+'\n')
                self.pressure_count=self.pressure_count+1 if data['memory_psi_full_avg10']>10 else 0
                if data['memory_available_bytes']<384*1024**2:self.reason='VM available memory below 384 MiB'
                if data['python_rss_bytes'] > self.rss_limit_mib * 1024**2:
                    self.reason = f'Process RSS exceeds {self.rss_limit_mib} MiB'
                if data['disk_free_bytes']<20*1024**3:self.reason='Free disk below 20 GiB'
                if self.pressure_count>=3:self.reason='Sustained memory pressure exceeds configured guard'
            except Exception as e:self.reason='Resource monitor error: '+type(e).__name__
            self.halt.wait(5)

    def check(self):
        if self.stop.is_set() or (self.directory/'PAUSE').exists():raise Paused('Graceful pause requested')
        if self.reason:raise Paused(self.reason)

    def start(self):
        self.thread.start()
        for _ in range(100):
            if self.last or self.reason:break
            time.sleep(.02)
        self.check()

    def close(self):
        self.halt.set();self.thread.join(timeout=2)
        write_json(self.directory/'resource_summary_latest_session.json',{'peaks':self.peaks,'last_sample':self.last,'pause_reason':self.reason})


def point_for(row, owner, cache):
    texts=_publication_vector_texts(row)
    vectors={name:cache.get(name,text) for name,text in texts.items()}
    if any(v is None for v in vectors.values()):raise ValueError('Missing cached vector before upload')
    return models.PointStruct(id=point_id(row['publication_id']),vector=vectors,payload={
        'publication_id':row['publication_id'],'publication_type':row['publication_type'],'study_id':owner,
        'year':row.get('year'),'embedding_text_sha256':row['embedding_text_sha256'],
        'aspect_embedding_text_sha256':{name:sha256_text(texts[name]) for name in ASPECTS}})


def ensure_collection(client,name,config,fingerprint):
    if client.collection_exists(name):
        info=client.get_collection(name)
        if (info.config.metadata or {}).get('streaming_job_fingerprint')!=fingerprint:
            raise ValueError('Existing collection belongs to a different build; refusing replacement')
        vectors=info.config.params.vectors
        if set(vectors)!=set(ASPECT_VECTOR_NAMES) or any(
            v.size!=config.embedding.dimensions or v.distance!=models.Distance.COSINE or not v.on_disk
            for v in vectors.values()):
            raise ValueError('Existing collection storage/model settings mismatch')
    else:
        create_collection(client,name,config,fingerprint)
    # Idempotently repair payload indexes if a previous launch stopped after creation.
    for field in ['study_id','publication_id']:
        client.create_payload_index(name,field,models.PayloadSchemaType.KEYWORD,wait=True)


def create_collection(client,name,config,fingerprint):
    client.create_collection(collection_name=name,
        vectors_config={v:models.VectorParams(size=config.embedding.dimensions,distance=models.Distance.COSINE,on_disk=True) for v in ASPECT_VECTOR_NAMES},
        on_disk_payload=True,hnsw_config=models.HnswConfigDiff(on_disk=True,max_indexing_threads=1),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0,max_optimization_threads=1,default_segment_number=2),
        metadata={'index_schema_version':INDEX_SCHEMA_VERSION,'profile_schema_version':PROFILE_SCHEMA_VERSION,
            'aspect_embedding_schema_version':ASPECT_EMBEDDING_SCHEMA_VERSION,'embedding_provider':config.embedding.provider,
            'embedding_model':config.embedding.model,'streaming_job_fingerprint':fingerprint})


def verify_uploaded(client,name,config,owners,guard):
    batch=[];verified=0
    def verify(part):
        nonlocal verified
        guard.check()
        saved=client.retrieve(name,ids=[point_id(r['publication_id']) for r in part],with_vectors=False,with_payload=True)
        by={str(p.id):p for p in saved}
        for r in part:
            point=by.get(point_id(r['publication_id']))
            if point is None:raise ValueError('Uploaded publication is missing')
            expected={'publication_id':r['publication_id'],'publication_type':r['publication_type'],'study_id':owners[r['publication_id']],
                'year':r.get('year'),'embedding_text_sha256':r['embedding_text_sha256'],
                'aspect_embedding_text_sha256':{k:sha256_text(v) for k,v in _publication_vector_texts(r).items() if k in ASPECTS}}
            if point.payload!=expected:raise ValueError('Uploaded payload disagrees with canonical source')
        verified+=len(part)
    for row in read_jsonl(config.sample_dir/'publication_profiles.jsonl'):
        batch.append(row)
        if len(batch)==256:verify(batch);batch=[]
    if batch:verify(batch)
    info=client.get_collection(name)
    if info.points_count!=verified:raise ValueError('Qdrant point count mismatch')
    if set(info.config.params.vectors)!=set(ASPECT_VECTOR_NAMES):raise ValueError('Named vector set mismatch')
    for v,p in info.config.params.vectors.items():
        if v not in ASPECT_VECTOR_NAMES or p.size!=config.embedding.dimensions or p.distance!=models.Distance.COSINE or not p.on_disk:
            raise ValueError('Collection vector configuration mismatch')
    return verified


def execute(args):
    config=load_config(args.config);directory=config.paths.work_dir/'index_jobs'/config.sample.name
    directory.mkdir(parents=True,exist_ok=True)
    if args.pause:
        (directory/'PAUSE').touch();print('Graceful pause requested:',directory);return
    manifest=read_json(config.sample_dir/'manifest.json')
    if manifest['config_hash']!=config.config_hash:raise ValueError('Prepared config mismatch')
    for n,digest in manifest['outputs'].items():
        if sha256_file(config.sample_dir/n)!=digest:raise ValueError('Prepared artifact hash changed: '+n)
    if config.embedding.model!='text-embedding-3-small' or config.embedding.dimensions!=1536:raise ValueError('Unexpected embedding model')
    identity={'sample_manifest_sha256':sha256_file(config.sample_dir/'manifest.json'),'config_hash':config.config_hash,
        'implementation_sha256':sha256_file(Path(__file__)),'model':config.embedding.model,'dimensions':config.embedding.dimensions,
        'index_schema_version':INDEX_SCHEMA_VERSION,'aspect_schema_version':ASPECT_EMBEDDING_SCHEMA_VERSION,'max_spend_usd':args.max_spend_usd}
    fingerprint=sha256_text(canonical_json(identity))
    job_path=directory/'job.json'
    if job_path.exists():
        if read_json(job_path)['identity']!=identity:raise ValueError('Resume provenance mismatch')
    if not args.execute:
        print(json.dumps({'mode':'plan_only','job_directory':str(directory),'publications':manifest['statistics']['publication_count'],
            'model':config.embedding.model,'max_spend_usd':args.max_spend_usd,'streaming':True,'vectors_on_disk':True},indent=2));return
    with (directory/'execution.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('This index job is already running')
        if not job_path.exists():write_json(job_path,{'identity':identity,'fingerprint':fingerprint,'started_utc':utc()})
        state_path=directory/'state.json';state=read_json(state_path) if state_path.exists() else {'indexed_publications':0,'status':'prepared'}
        stop=threading.Event()
        for sig in [signal.SIGINT,signal.SIGTERM]:signal.signal(sig,lambda *_:stop.set())
        (directory/'PAUSE').unlink(missing_ok=True)
        guard=MemoryGuard(directory,stop,args.qdrant_cgroup)
        client=QdrantClient(config.qdrant.url,timeout=120)
        ledger=None
        try:
            guard.start()
            price=requests.get(OPENROUTER_BASE_URL+'/embeddings/models',timeout=20).json()
            model=next(m for m in price['data'] if m['id']==openrouter_model(config.embedding.model))
            rate=float(model['pricing']['prompt'])
            if rate>0.00000002+1e-15:raise Paused('Embedding price exceeds the verified $0.02/M allowance')
            write_json(directory/'pricing_snapshot.json',{'utc':utc(),'model':model['id'],'pricing':model['pricing']})
            ledger=PaidLedger(directory,args.max_spend_usd,rate)
            owners={}
            for study in read_jsonl(config.sample_dir/'study_profiles.jsonl'):
                for pid in study['publication_ids']:
                    if pid in owners:raise ValueError('Publication assigned to more than one study')
                    owners[pid]=study['study_id']
            name=collection_name(config);ensure_collection(client,name,config,fingerprint)
            import tiktoken
            encoding=tiktoken.get_encoding('cl100k_base')
            state.update(status='running',collection_name=name,started_session_utc=utc());write_json(state_path,state)
            with requests.Session() as session, EmbeddingCache(config.paths.work_dir/'embedding_cache.sqlite3',
                provider=config.embedding.provider,model=config.embedding.model,dimensions=config.embedding.dimensions) as cache:
                ledger.recover(cache)
                checkpoint=state['indexed_publications'];batch=[];position=0
                def upload(part):
                    for vector_name in ASPECT_VECTOR_NAMES:
                        guard.check()
                        missing=list(dict.fromkeys(_publication_vector_texts(r)[vector_name] for r in part
                            if not cache_has(cache,vector_name,_publication_vector_texts(r)[vector_name])))
                        for texts,tokens in bounded_batches(missing,encoding):
                            guard.check();ledger.embed(cache,vector_name,texts,tokens,session)
                    guard.check()
                    points=[point_for(r,owners[r['publication_id']],cache) for r in part]
                    client.upsert(name,points=points,wait=True)
                    state.update(indexed_publications=state['indexed_publications']+len(part),paid=ledger.summary(),last_checkpoint_utc=utc())
                    write_json(state_path,state)
                    if state['indexed_publications']%640==0:print(json.dumps(state),flush=True)
                for row in read_jsonl(config.sample_dir/'publication_profiles.jsonl'):
                    position+=1
                    if position<=checkpoint:continue
                    batch.append(row)
                    if len(batch)==64:
                        upload(batch);batch=[]
                        if args.stop_after_publications and state['indexed_publications']>=args.stop_after_publications:
                            raise Paused('Requested initial publication limit reached')
                if batch:upload(batch)
                if state['indexed_publications']!=manifest['statistics']['publication_count']:raise ValueError('Indexed total differs from prepared scope')
                state['status']='verifying_uploaded_payloads';write_json(state_path,state)
                verified=verify_uploaded(client,name,config,owners,guard)
                # Check masked search using stored query vectors: no new embedding calls.
                probes=[]
                for row in read_jsonl(config.sample_dir/'publication_profiles.jsonl'):
                    for vector_name,text in _publication_vector_texts(row).items():
                        guard.check()
                        hits=client.query_points(name,query=cache.get(vector_name,text),using=vector_name,limit=3,
                            query_filter=models.Filter(must_not=[models.FieldCondition(key='publication_id',match=models.MatchValue(value=row['publication_id']))]),with_payload=True).points
                        if any(h.payload['publication_id']==row['publication_id'] for h in hits):raise ValueError('Query publication masking failed')
                        probes.append({'query_publication_id':row['publication_id'],'vector_name':vector_name,'hits':len(hits),'masked_query_absent':True})
                    if len(probes)>=15:break
                write_json(directory/'masking_probes.json',probes)
                state['status']='optimizing_hnsw';write_json(state_path,state)
                client.update_collection(name,optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10000,max_optimization_threads=1))
                stable=0;last_count=None
                while stable<3:
                    guard.check();info=client.get_collection(name)
                    ready=str(info.status)=='green' and info.optimizer_status=='ok' and (info.indexed_vectors_count or 0)>0
                    stable=stable+1 if ready and info.indexed_vectors_count==last_count else 0
                    last_count=info.indexed_vectors_count
                    state.update(qdrant_status=str(info.status),hnsw_indexed_vectors=info.indexed_vectors_count,optimizer_status=str(info.optimizer_status))
                    write_json(state_path,state);stop.wait(10)
                paid=ledger.summary();summary={'collection_name':name,'embedding_provider':config.embedding.provider,
                    'embedding_model':config.embedding.model,'embedding_dimensions':config.embedding.dimensions,
                    'index_schema_version':INDEX_SCHEMA_VERSION,'aspect_embedding_schema_version':ASPECT_EMBEDDING_SCHEMA_VERSION,
                    'vector_names':list(ASPECT_VECTOR_NAMES),'indexed_publication_count':verified,'indexed_vector_count':verified*len(ASPECT_VECTOR_NAMES),
                    'embedding_cache_path':str(cache.path),'embedding_cache_imported_vector_count':0,
                    'embedding_cache_reused_vector_count':verified*len(ASPECT_VECTOR_NAMES)-paid['newly_embedded_unique_vectors'],
                    'newly_embedded_vector_count':paid['newly_embedded_unique_vectors'],'qdrant_points_count':verified,
                    'estimated_embedding_input_tokens':paid['embedding_input_tokens'],'embedding_token_estimation_method':'provider_usage_when_available_else_tiktoken',
                    'sample_dir':str(config.sample_dir),'collection_namespace':None,'retrieval_schema_version':RETRIEVAL_SCHEMA_VERSION,
                    'vectors_on_disk':True,'hnsw_on_disk':True,'payloads_verified':verified,'paid_accounting':paid,
                    'job_fingerprint':fingerprint,'completed_utc':utc(),'execution_mode':'streaming_disk_backed'}
                write_json(config.sample_dir/'index_manifest.json',summary)
                state.update(status='completed',paid=paid,completed_utc=utc());write_json(state_path,state)
                print(json.dumps(summary,indent=2),flush=True)
        except Paused as e:
            state.update(status='paused',pause_reason=str(e),updated_utc=utc())
            if ledger:state['paid']=ledger.summary()
            write_json(state_path,state);print(json.dumps(state,indent=2),flush=True)
        except BaseException as e:
            state.update(status='failed',error_type=type(e).__name__,updated_utc=utc())
            if ledger:state['paid']=ledger.summary()
            write_json(state_path,state)
            raise
        finally:
            if ledger:ledger.cx.close()
            client.close();guard.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=str(ROOT/'configs/matcher.cochrane-full.toml'))
    p.add_argument('--execute',action='store_true')
    p.add_argument('--pause',action='store_true')
    p.add_argument('--max-spend-usd',type=float,default=6.0)
    p.add_argument('--stop-after-publications',type=int)
    p.add_argument('--qdrant-cgroup')
    args=p.parse_args()
    if args.max_spend_usd<=0 or args.max_spend_usd>6:raise ValueError('This launcher is limited to the $6 indexing allowance')
    execute(args)

if __name__=='__main__':main()
