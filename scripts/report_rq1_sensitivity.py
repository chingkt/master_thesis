"""Recompute descriptive threshold sweeps and the paired full vs shortlist contrast."""
import gzip
import json
from pathlib import Path
import numpy as np
from report_cochrane_ablation import POPULATIONS, BOOTSTRAP_SEED, read_cases, ROOT, REFERENCE, _outcome

EV = ROOT/'thesis/evidence'
RUN = EV/'cochrane-rq2-ablation-v1'
OUT = EV/'rq1-sensitivity'
BERT = EV/'cochrane-rq1-bm25-pubmedbert'

def sweep(rows,threshold):
    # Accept ties together. All new-study cases start correct when no links are accepted.
    ordered = sorted(rows, reverse=True)
    total = sum(v[2] for v in rows)
    n = len(rows)
    tp = links = lost = 0
    curve = [dict(accepted=0,threshold=None, recall=0, precision=None, f1=0, accuracy=100*(n-total)/n)]
    fixed = curve[0]
    for i,(score,correct,existing) in enumerate(ordered):
        if not np.isfinite(score): break
        tp += correct
        links += 1
        lost += not existing
        if i+1<n and ordered[i+1][0]==score: continue
        point = dict(accepted=100*links/n,threshold=score, recall=100*tp/total, precision=100*tp/links,
                     f1=200*tp/(total+links), accuracy=100*(n-total-lost+tp)/n)
        curve.append(point)
        if score>=threshold: fixed=point
    return dict(cutoff=threshold, fixed=fixed, max_f1=max(curve,key=lambda p:p['f1']),
                max_accuracy=max(curve,key=lambda p:p['accuracy']), accept_all=curve[-1]),curve

def observation(ref,case,hit):
    outcome = _outcome(ref,case)
    exists = ref['expected_study_id'] is not None
    acc = case.get('token_accounting') or case['measurement']['token_accounting']
    return [outcome=='correct',exists and outcome=='correct',
            outcome=='wrong_study_assignment' or (not exists and outcome!='correct'),hit,
            case['latency_seconds'],sum(r['calls_observed'] for r in acc['roles'].values()),
            case['token_usage']['total_tokens'],acc['usage_complete']]

def paired(full,base):
    short=read_cases(RUN/'exploratory-followups/thesis-ablation-v1-H/case_results.jsonl.gz')
    ids={q['query_id'] for q in json.loads((RUN/'ablation_sample_v1.json').read_text())['queries']}
    diag=read_cases(REFERENCE/'diagnostic_cases.jsonl.gz',ids)
    assert ids==short.keys()==diag.keys()
    groups={k:[] for k in POPULATIONS}
    for key in sorted(ids):
        a,b=full[key],short[key]
        target=a['expected_study_id']
        shortlist={v[0] for v in base[key]['ranks'].values()}
        assert not b['tool_usage']['search_calls']
        assert ((b.get('decision') or {}).get('matched_study_id') or None) in shortlist|{None}
        groups[a['expected_decision'],a['incoming_pdf_available']].append([
            observation(a,a,bool(target and diag[key]['evidence']['target_disclosed'])),
            observation(a,b,bool(target and target in shortlist))])
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    sums=np.zeros((10001,2,8))
    missing=np.zeros(2)
    for k,pairs in groups.items():
        assert len(pairs)==500
        arr=np.array(pairs,dtype=float)
        missing+=(1-arr[:,:,7]).sum(0)
        sums[0]+=POPULATIONS[k]*arr.mean(0)
        for start in range(1,10001,250):
            ix=rng.integers(0,500,(250,500))
            sums[start:start+250]+=POPULATIONS[k]*arr[ix].mean(1)
    n=sum(POPULATIONS.values())
    existing=sum(v for k,v in POPULATIONS.items() if k[0]=='match_existing')
    correct,tp,fp,hit,latency,calls,tokens,complete=sums.transpose(2,0,1)
    out={'missing_usage':missing.tolist()}
    for name,val in dict(accuracy=100*correct/n,f1=200*tp/(tp+fp+existing),availability=100*hit/existing,
                         latency=latency/n,calls=calls/n,tokens=tokens/n).items():
        diff=val[:,0]-val[:,1]
        out[name]=dict(full=val[0,0],short=val[0,1],delta=diff[0],ci=np.percentile(diff[1:],[2.5,97.5]).tolist())
    return out

def main():
    OUT.mkdir(exist_ok=True)
    full=read_cases(REFERENCE/'case_metrics.jsonl.gz')
    base=read_cases(RUN/'rq1/predictions.jsonl.gz')
    bert=read_cases(BERT/'cochrane-full-v1/outcomes.jsonl.gz')
    assert full.keys()==base.keys()==bert.keys() and len(full)==32403
    thresholds=json.loads((BERT/'calibration-v1/thresholds.json').read_text())['thresholds']
    thresholds['semantic']=json.loads((EV/'rq1_frozen_semantic_threshold.json').read_text())['threshold']
    bm = read_cases(OUT/'bm25-scores.jsonl.gz')
    assert bm.keys()==full.keys()
    lexical = json.loads((OUT/'bm25-standalone.json').read_text())
    thresholds['bm25']=lexical['threshold']
    result={}
    plot=[]
    for name,threshold in thresholds.items():
        rows=[]
        for key,a in full.items():
            target=a['expected_study_id']
            if name=='bm25':
                assert bm[key]['existing']==(target is not None)
                rows.append((bm[key]['score'],bm[key]['target_rank']==1,target is not None))
                continue
            if name=='semantic':
                assert base[key]['status']=='completed'
                top,score=base[key]['ranks'].get('1',(None,None))
            else:
                hit=bert[key]['scores'][name]
                top,score=hit['top_study_id'],hit['top_score']
            rows.append((score if score is not None else -np.inf,target is not None and top==target,target is not None))
        result[name],curve=sweep(rows,threshold)
        # Preserve calibrated points and extrema when thinning the curves for print.
        x=np.array([p['accepted'] for p in curve])
        points=set(np.searchsorted(x,np.linspace(0,x[-1],301)).tolist())
        for field in ('fixed','max_f1','max_accuracy'):
            points.add(curve.index(result[name][field]))
        color={'semantic':'black','bm25':'black,dash dot','pubmedbert:100':'black,dashed','pubmedbert:500':'gray,densely dotted'}[name]
        for offset,metric,scale in [(0,'accuracy',.45),(84,'f1',1.2)]:
            def xy(p):
                return f"({offset+.66*p['accepted']:.3f},{scale*p[metric]:.3f})"
            plot.append(r'\draw[thick,'+color+'] plot coordinates {'+' '.join(xy(curve[i]) for i in sorted(points))+'};')
            plot.append(r'\fill['+color.split(',')[0]+'] '+xy(result[name]['fixed'])+' circle (1.7pt);')
        with gzip.open(OUT/(name.replace(':','-')+'.jsonl.gz'),'wt') as f:
            for pt in curve: f.write(json.dumps(pt)+'\n')
        if name=='bm25':
            for field in ('f1','accuracy'):
                assert abs(result[name]['fixed'][field]-lexical[field])<1e-8
            continue
        check= json.loads((RUN/'rq1/metrics.json').read_text()) if name=='semantic' else json.loads((BERT/'cochrane-full-v1/metrics.json').read_text())['assignment'][name]
        for field in ('f1','recall','precision','accuracy'):
            assert abs(result[name]['fixed'][field]-100*check['exact_outcome_accuracy' if field=='accuracy' else field])<1e-8
    (ROOT/'latex/chapters/rq1_threshold_curves.tex').write_text('\n'.join(plot)+'\n')
    result['paired']=paired(full,base)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__': main()
