"""Offline pre-reranking study recall and standalone threshold decisions. Run with .venv/bin/python scripts/replay_rq1_bm25.py."""
import gzip, hashlib, json, math
from array import array
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from prepare_cochrane_full_evaluation import ROOT, normalize_pubmed_year, build_publication_profile, load_config, canonical_json, read_jsonl, sha256_file
from study_matcher.retrieval import lexical_tokens, _lexical_fields

def main():
    cfg = load_config(ROOT / 'configs/matcher.cochrane-full.toml')
    base = cfg.paths.final_dir
    ev = ROOT / 'thesis/evidence'
    run = ev / 'cochrane-rq1-bm25-pubmedbert/cochrane-full-v1'
    manifest = json.loads((ev/'cochrane-rq2-ablation-v1/manifest.json').read_text())
    for name in ('publications.jsonl','vector_dataset.jsonl'):
        assert sha256_file(base/name) == manifest['input_files'][name]
    assert sha256_file(ROOT/'src/study_matcher/retrieval.py') == json.loads((run/'plan.json').read_text())['configuration']['lexical_sha256']
    with gzip.open(ROOT/'thesis/cochrane-mesh-full-c2-c7-v1-combined/case_metrics.jsonl.gz') as f:
        queries = {d['query_publication_id']:(d['query_id'],d['expected_study_id']) for d in map(json.loads,f) }
    with gzip.open(run/'outcomes.jsonl.gz') as f:
        saved = {d['query_id']: d['scores'] for d in map(json.loads,f)}
    owners = {pid:r['study_id'] for r in read_jsonl(base/'vector_dataset.jsonl') for pid in r['publication_ids'] if pid!='pmid:27885969'}
    ids = sorted(owners)
    n = len(ids)
    assert n==100892 and len(queries)==32403
    pos = {p:i for i,p in enumerate(ids)}
    postings = defaultdict(lambda:array('I'))
    lengths = np.zeros(n)
    terms = {}
    digest = hashlib.sha256()
    for r in read_jsonl(base/'publications.jsonl'):
        pid = r['publication_id']
        if pid not in pos: continue
        if r.get('html_path'):
            assert sha256_file(cfg.config_path.parent/r['html_path'])==r['html_sha256']
        profile = build_publication_profile(cfg,normalize_pubmed_year(r))
        digest.update((canonical_json(profile)+'\n').encode())
        fields = _lexical_fields(profile)
        freq = Counter(t for field in fields for t in lexical_tokens(field))
        j = pos[pid]
        lengths[j] = sum(freq.values())
        for t,v in freq.items(): postings[t].extend((j,v))
        if pid in queries: terms[pid] = Counter(lexical_tokens(' '.join(fields)))
    print('Profile checksum',digest.hexdigest(),flush=True)
    assert digest.hexdigest()==manifest['outputs']['publication_profiles.jsonl']
    results = score(ids, owners, postings, lengths, terms, queries, saved)
    cal = ROOT/'.cache/study_matcher/samples/alessandro-seed-sweep-2k-pdfs-v1'
    assert sha256_file(cal/'benchmark_queries.jsonl') == json.loads((run.parent/'calibration-v1/plan.json').read_text())['query_sha256']
    owners = {pid:r['study_id'] for r in read_jsonl(cal/'study_profiles.jsonl') for pid in r['publication_ids']}
    queries = {d['query_publication_id']:(d['query_id'],d['expected_study_id']) for d in read_jsonl(cal/'benchmark_queries.jsonl')}
    ids = sorted(owners)
    pos = {p:i for i,p in enumerate(ids)}
    postings = defaultdict(lambda:array('I'))
    lengths = np.zeros(len(ids))
    terms = {}
    for profile in read_jsonl(cal/'publication_profiles.jsonl'):
        pid = profile['publication_id']
        fields = _lexical_fields(profile)
        freq = Counter(t for field in fields for t in lexical_tokens(field))
        j = pos[pid]
        lengths[j] = sum(freq.values())
        for t,v in freq.items(): postings[t].extend((j,v))
        if pid in queries: terms[pid] = Counter(lexical_tokens(' '.join(fields)))
    calibrated = score(ids, owners, postings, lengths, terms, queries)
    assert len(calibrated)==2000 and len(ids)==4564
    def assess(rows,t):
        tp = sum(v>=t and rank==1 for v,rank,exists in rows.values())
        fp = sum(v>=t for v,rank,exists in rows.values())-tp
        tn = sum(v<t and not exists for v,rank,exists in rows.values())
        return tp+tn,-fp,t
    best,_,threshold = max(assess(calibrated,t) for t in [math.inf,0]+[v for v,_,_ in calibrated.values()])
    assert math.isfinite(threshold)
    with gzip.open(ROOT/'thesis/cochrane-mesh-full-c2-c7-v1-combined/case_metrics.jsonl.gz') as f:
        agent = {d['query_id']:d['outcome']=='correct' for d in map(json.loads,f)}
    acc,negfp,_ = assess(results,threshold)
    tp = sum(v>=threshold and rank==1 for v,rank,exists in results.values())
    diff = Counter(int(agent[q])-int((v>=threshold and rank==1) or (v<threshold and not exists)) for q,(v,rank,exists) in results.items())
    n=len(results)
    draws = np.random.default_rng(20261206).multinomial(n,[diff[d]/n for d in (-1,0,1)],10000)
    hits = {k:sum((rank or n)<=k for _,rank,_ in results.values()) for k in (1,5,10)}
    assert hits=={1:4866,5:6291,10:6725}, hits
    report = dict(hits=hits,n=n,calibration_correct=best,threshold=threshold,tp=tp,fp=-negfp,tn=acc-tp,accuracy=100*acc/n,
                  f1=200*tp/(7771+tp-negfp),agent_correct=sum(agent.values()),paired_counts=dict(diff),
                  difference_ci=np.percentile(100*(draws[:,2]-draws[:,0])/n,[2.5,97.5]).tolist(),
                  calibration_files={p.name:sha256_file(p) for p in cal.glob('*.jsonl')},profile_sha256=digest.hexdigest())
    print(report)
    (ev/'rq1-sensitivity/bm25-standalone.json').write_text(json.dumps(report,indent=2)+'\n')
    with gzip.open(ev/'rq1-sensitivity/bm25-scores.jsonl.gz','wt') as f:
        for q,(v,r,e) in sorted(results.items()):
            print(json.dumps(dict(query_id=q,score=v,target_rank=r,existing=e)),file=f)


def score(ids,owners,postings,lengths,terms,queries,saved=None):
    n=len(ids)
    pos={p:i for i,p in enumerate(ids)}
    # Vectorize the original BM25 formula over postings. Preserve query term order.
    norm = 1.5*(0.25+0.75*lengths/lengths.mean())
    weights = {}
    ranks = {}
    for i,(pid,(qid,target)) in enumerate(queries.items()):
        scores = np.zeros(n)
        for t,qf in terms[pid].items():
            if t not in weights:
                p = np.frombuffer(postings[t],dtype=np.uint32)
                idx,tf = p[::2].astype(np.int32),p[1::2]
                df = len(idx)
                weights[t] = idx, math.log(1+(n-df+.5)/(df+.5))*tf*2.5/(tf+norm[idx])
            idx,w = weights[t]
            scores[idx] += w*(1+math.log(qf))
        scores[pos[pid]]=0
        top = float(scores.max())
        assert top>0
        rank = None
        if target:
            cutoff = np.partition(scores,-500)[-500]
            sel = np.flatnonzero((scores>=cutoff)&(scores>0))
            order = sel[np.argsort(-scores[sel],kind='stable')[:500]]
            studies = {}
            for j in order:
                studies.setdefault(owners[ids[j]],float(scores[j]))
            if saved:
                old = saved[qid]['pubmedbert:500']
                assert len(studies)==old['ranked_study_count'] and (target in studies)==(old['target_rank'] is not None)
            if target in studies:
                rank = 1+sum((-v,s)<(-studies[target],target) for s,v in studies.items())
        ranks[qid] = (top,rank,bool(target))
        if i%2000==0: print(i,flush=True)
    return ranks


if __name__=='__main__': main()
