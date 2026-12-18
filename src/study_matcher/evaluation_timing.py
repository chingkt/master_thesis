"""Durable evaluation wall timing, distinct from overlapping per-query latency."""
from contextlib import contextmanager
from datetime import datetime, timezone
import statistics
import time
import uuid

from .io import read_json, read_jsonl, write_json, write_text


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class EvaluationTiming:
    def __init__(self, directory):
        self.directory=directory
        self.path=directory/'timing.json'
        self.data=read_json(self.path) if self.path.exists() else {'format':'matcher-evaluation-timing-v1','sessions':[],'phases':[]}
        self.started=time.perf_counter()
        self.session={'id':uuid.uuid4().hex,'started_utc':utc_now(),'status':'running'}
        self.data['sessions'].append(self.session)
        self.save()

    def save(self):
        write_json(self.path,self.data)

    @contextmanager
    def phase(self,name,*,arm=None,completed_before=None):
        row={'session_id':self.session['id'],'phase':name,'arm':arm,'started_utc':utc_now(),'status':'running'}
        if completed_before is not None:row['completed_queries_before']=completed_before
        self.data['phases'].append(row);self.save()
        start=time.perf_counter()
        try:
            yield row
            row['status']='completed'
        except BaseException as exc:
            row['status']='paused' if isinstance(exc,KeyboardInterrupt) else 'failed'
            row['error_type']=type(exc).__name__
            raise
        finally:
            row.update(ended_utc=utc_now(),elapsed_seconds=time.perf_counter()-start)
            self.save()

    def finish(self,status,*,runs_dir,run_ids,workers):
        self.session.update(ended_utc=utc_now(),elapsed_seconds=time.perf_counter()-self.started,status=status)
        sessions=self.data['sessions']
        self.data['total_recorded_session_seconds']=sum(s.get('elapsed_seconds',0) for s in sessions)
        self.data['incomplete_session_ids']=[s['id'] for s in sessions if 'elapsed_seconds' not in s]
        self.data['elapsed_span_seconds_including_pause_gaps']=(datetime.fromisoformat(self.session['ended_utc'])-
            datetime.fromisoformat(sessions[0]['started_utc'])).total_seconds()
        arms={}
        for arm,run in run_ids.items():
            phases=[p for p in self.data['phases'] if p['phase']=='evaluation_pipeline' and p['arm']==arm]
            seconds=sum(p.get('elapsed_seconds',0) for p in phases)
            path=runs_dir/run/'predictions.jsonl'
            latencies=[float(r['latency_seconds']) for r in read_jsonl(path)] if path.exists() else []
            arms[arm]={'run_id':run,'pipeline_wall_seconds':seconds,'pipeline_wall_hours':seconds/3600,
                'sessions':len(phases),'saved_query_count':len(latencies),'workers':workers,
                'queries_per_hour':len(latencies)*3600/seconds if seconds else None,
                'mean_query_latency_seconds':statistics.mean(latencies) if latencies else None,
                'median_query_latency_seconds':statistics.median(latencies) if latencies else None,
                'p95_query_latency_seconds':statistics.quantiles(latencies,n=100,method='inclusive')[94] if len(latencies)>1 else latencies[0] if latencies else None,
                'summed_query_latency_seconds':sum(latencies),
                'incomplete_phase_count':sum('elapsed_seconds' not in p for p in phases)}
        self.data['arms']=arms
        self.data['interpretation']='Monotonic elapsed session/phase times include waiting, not CPU-only time. Resume gaps excluded from summed sessions; UTC span includes them. Evaluation pipeline includes run_sample retrieval audits, diagnosis and rationale/report preparation. Query latencies overlap across workers; their sum is not wall time. Unclean exits leave incomplete intervals, never invented durations.'
        self.save()
        lines=['# Evaluation timing','',self.data['interpretation'],'',
            '| Configuration | Saved queries | Pipeline hours | Queries/hour | Mean query seconds | Median | P95 |',
            '|---|---:|---:|---:|---:|---:|---:|']
        def fmt(v):return f'{v:.2f}' if v is not None else '—'
        for arm,r in arms.items():
            lines.append(f'| {arm} | {r["saved_query_count"]} | {r["pipeline_wall_hours"]:.3f} | {fmt(r["queries_per_hour"])} | {fmt(r["mean_query_latency_seconds"])} | {fmt(r["median_query_latency_seconds"])} | {fmt(r["p95_query_latency_seconds"])} |')
        lines+=['',f'Total recorded session time: {self.data["total_recorded_session_seconds"]/3600:.3f} hours. '
            f'Elapsed span including pause gaps: {self.data["elapsed_span_seconds_including_pause_gaps"]/3600:.3f} hours. '
            f'Incomplete sessions: {len(self.data["incomplete_session_ids"])}.',
            '', 'Preflight and final paired-report generation have separate phase records in timing.json. '
            'These are client-observed timings; provider queueing, network conditions and prompt behavior can affect them. '
            'They do not isolate the causal benefit of a server hardware upgrade.']
        write_text(self.directory/'timing_report.md','\n'.join(lines)+'\n')
