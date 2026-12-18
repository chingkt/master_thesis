"""Opt-in, durable request journals for thesis matcher evaluations.

Context-local state is never passed to models. Full JSON payloads are compressed
and content-addressed without clipping. Credentials/authorization are excluded.
No capture is fabricated for provider-internal activity or hidden reasoning.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from dataclasses import asdict, is_dataclass
from pathlib import Path
import gzip
import base64
import hashlib
import json
import os
import re
import shutil
import threading
import time
import uuid

from openai import DefaultHttpxClient
from .io import canonical_json, read_json, read_jsonl, sha256_file, sync_directory, write_json

FORMAT='matcher-raw-capture-v1'
_case=ContextVar('matcher_case_capture',default=None)
_operation=ContextVar('matcher_capture_operation',default=None)


class CaptureError(BaseException):
    """Stop execution rather than silently continue after losing audit data."""


def current():
    return _case.get()


def now():
    return datetime.now(timezone.utc).isoformat()


def clean(value):
    """Preserve clinical content; remove credential values and credential fields."""
    if isinstance(value,dict):
        return {str(k):('[REDACTED]' if str(k).lower().replace('-','_') in
            {'authorization','api_key','access_token','cookie','set_cookie','password','secret'} else clean(v)) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,str):
        for k,v in os.environ.items():
            if len(v)>=8 and (k.endswith('_API_KEY') or k in {'OPENAI_API_KEY','GEMMA_API_KEY','OPENROUTER_API_KEY'}):
                value=value.replace(v,'[REDACTED]')
        return re.sub(r'sk-(?:or-v1-)?[A-Za-z0-9_-]{20,}','[REDACTED]',value)
    if value is None or isinstance(value,(int,float,bool)):return value
    if isinstance(value,type) and hasattr(value,'model_json_schema'):return value.model_json_schema()
    if hasattr(value,'model_dump'):return clean(value.model_dump(mode='json'))
    if is_dataclass(value):return clean(asdict(value))
    return {'python_type':type(value).__name__,'serialization':'not_json; exact wire payload retained separately when available'}


def normalized_usage(raw):
    if not isinstance(raw,dict):return None
    def number(*values):
        return next((v for v in values if type(v) is int and v>=0),None)
    inp=number(raw.get('input_tokens'),raw.get('prompt_tokens'))
    out=number(raw.get('output_tokens'),raw.get('completion_tokens'))
    if inp is None and out is None:return None
    ind=raw.get('input_tokens_details') or raw.get('prompt_tokens_details') or raw.get('input_token_details') or {}
    outd=raw.get('output_tokens_details') or raw.get('completion_tokens_details') or raw.get('output_token_details') or {}
    return {'input_tokens':inp,'output_tokens':out,'total_tokens':number(raw.get('total_tokens'),inp+out if inp is not None and out is not None else None),
        'cached_input_tokens':number(ind.get('cached_tokens'),ind.get('cache_read')),
        'reasoning_output_tokens':number(outd.get('reasoning_tokens'),outd.get('reasoning'))}


class CaseCapture:
    def __init__(self,run_dir,identity):
        self.root=Path(run_dir)/'raw_capture'
        self.root.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(self.root).free<512*1024*1024:
            raise CaptureError('Less than 512 MiB free; paused before starting another case to preserve raw logs')
        self.identity=clean(identity)
        self.attempt_id=uuid.uuid4().hex
        key=hashlib.sha256(str(identity['query_id']).encode()).hexdigest()
        self.directory=self.root/'cases'/key/self.attempt_id
        self.directory.mkdir(parents=True,exist_ok=False)
        self.path=self.directory/'events.jsonl'
        self.lock=threading.RLock()
        self.sequence=0
        self.journal_seconds=0.
        self.usage_rows=[]
        self.operations={}
        self.blob_dirs = set()
        self.emit('case_started',identity=self.identity,attempt_id=self.attempt_id,
            free_disk_bytes=shutil.disk_usage(self.root).free)

    def blob(self,value):
        started=time.perf_counter()
        try:
            data=canonical_json(clean(value)).encode()
            digest=hashlib.sha256(data).hexdigest()
            path=self.root/'blobs'/digest[:2]/(digest+'.json.gz')
            if not path.exists():
                compressed=gzip.compress(data,mtime=0)
                if shutil.disk_usage(self.root).free<len(compressed)+1024*1024:
                    raise CaptureError('Insufficient free disk for full audit payload; no silent clipping')
                path.parent.mkdir(parents=True,exist_ok=True)
                temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
                try:
                    with temporary.open('xb') as f:
                        f.write(compressed);f.flush();os.fsync(f.fileno())
                    os.replace(temporary,path)
                finally:temporary.unlink(missing_ok=True)
            self.blob_dirs.add(path.parent)
            return {'path':str(path.relative_to(self.root)),'sha256':digest,'json_bytes':len(data),'compressed_bytes':path.stat().st_size}
        except Exception as exc:raise CaptureError('Cannot persist full audit payload') from exc
        finally:self.journal_seconds+=time.perf_counter()-started

    def emit(self,event,**fields):
        started=time.perf_counter()
        try:
            with self.lock:
                self.sequence+=1
                row={'format':FORMAT,'sequence':self.sequence,'event':event,'utc':now(),**clean(fields)}
                with self.path.open('a') as f:
                    f.write(canonical_json(row)+'\n');f.flush();os.fsync(f.fileno())
                return row
        except Exception as exc:raise CaptureError('Cannot persist audit journal; stopped before further work') from exc
        finally:self.journal_seconds+=time.perf_counter()-started

    @contextmanager
    def operation(self,kind,actor,payload):
        identifier=uuid.uuid4().hex
        parent=_operation.get()
        self.operations[identifier]={'kind':kind,'actor':actor}
        self.emit('operation_started',operation_id=identifier,parent_operation_id=parent,
            kind=kind,actor=actor,request=self.blob(payload))
        token=_operation.set(identifier)
        start=time.perf_counter()
        try:
            yield identifier
        except BaseException as exc:
            self.emit('operation_error',operation_id=identifier,kind=kind,actor=actor,
                elapsed_seconds=time.perf_counter()-start,error_type=type(exc).__name__,error=str(exc))
            raise
        finally:_operation.reset(token)

    def response(self,identifier,kind,actor,payload,**metadata):
        self.emit('operation_response',operation_id=identifier,kind=kind,actor=actor,
            response=self.blob(payload),**metadata)

    def token_summary(self):
        # Wire usage is canonical per logical call; fallback model usage is used
        # only when no HTTP exchange was observable for that call (e.g. tests).
        wires={r['logical_call_id'] for r in self.usage_rows if r['source']=='wire'}
        selected=[r for r in self.usage_rows if r['source']=='wire' or r['logical_call_id'] not in wires]
        roles={}
        for actor in sorted({'manager','comparison_subagent'} | {r['actor'] for r in selected}):
            rows=[r for r in selected if r['actor']==actor]
            totals={k:sum((r.get('usage') or {}).get(k) or 0 for r in rows) for k in
                ['input_tokens','output_tokens','total_tokens','cached_input_tokens','reasoning_output_tokens']}
            roles[actor]={'calls_observed':len(rows),'calls_with_usage':sum(r['usage'] is not None for r in rows),
                'field_coverage':{k:sum((r.get('usage') or {}).get(k) is not None for r in rows) for k in totals},
                'known_token_totals':totals,'usage_complete':all(r['usage'] is not None and all(r['usage'].get(k) is not None for k in ['input_tokens','output_tokens','total_tokens']) for r in rows)}
        totals={k:sum(r['known_token_totals'][k] for r in roles.values()) for k in roles['manager']['known_token_totals']}
        return {'roles':roles,'known_token_totals':totals,'usage_complete':all(r['usage_complete'] for r in roles.values()),
            'scope':'Known token totals are lower bounds if usage is missing. Missing metadata is not a zero-token response.',
            'logical_vs_http':'One logical model call may contain multiple physical SDK HTTP attempts.'}


@contextmanager
def recording_case(run_dir,identity):
    capture=CaseCapture(run_dir,identity)
    token=_case.set(capture)
    try:yield capture
    except BaseException as exc:
        capture.emit('case_interrupted',error_type=type(exc).__name__,error=str(exc))
        raise
    finally:_case.reset(token)


def read_blob(root,ref):
    relative=Path(ref['path'])
    if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe payload reference')
    data=gzip.decompress((Path(root)/relative).read_bytes())
    if hashlib.sha256(data).hexdigest()!=ref['sha256']:raise ValueError('Corrupt audit payload')
    return json.loads(data)


def replay_completed_case(run_dir,identity):
    root=Path(run_dir)/'raw_capture'
    key=hashlib.sha256(str(identity['query_id']).encode()).hexdigest()
    receipts=sorted((root/'cases'/key).glob('*/completed.json'))
    if len(receipts)>1:raise CaptureError('Multiple completed capture attempts for one query; inspect before resuming')
    if not receipts:return None
    receipt=read_json(receipts[0])
    if receipt['identity']!=clean(identity):raise CaptureError('Captured execution identity changed')
    return read_blob(root,receipt['result'])


def finish_case(capture,result):
    result=clean(result)
    accounting=capture.token_summary()
    result['token_usage']=accounting['known_token_totals']
    result['measurement']={'format':FORMAT,'capture_attempt_id':capture.attempt_id,
        'event_journal':str(capture.path.relative_to(capture.root.parent)),
        'token_accounting':accounting,'journal_overhead_seconds':capture.journal_seconds}
    result_ref=capture.blob(result)
    capture.emit('case_completed',result=result_ref,token_accounting=accounting)
    # Persist raw payload names and the journal path before publishing the receipt.
    directories = {capture.directory, *capture.blob_dirs}
    for path in tuple(directories):
        directories.update(parent for parent in path.parents if parent.is_relative_to(capture.root))
    for path in sorted(directories, key=lambda path: -len(path.parts)):
        sync_directory(path)
    sync_directory(capture.root.parent)
    write_json(capture.directory/'completed.json',{'format':FORMAT,'identity':capture.identity,
        'attempt_id':capture.attempt_id,'result':result_ref})
    sync_directory(capture.directory)
    return result


def model_call(actor,request,handler):
    capture=current()
    if capture is None:return handler(request)
    from langchain_core.utils.function_calling import convert_to_openai_tool
    tools=[convert_to_openai_tool(t) for t in request.tools]
    payload={'system_message':request.system_message,'messages':request.messages,'tools':tools,
        'tool_choice':request.tool_choice,'model_settings':request.model_settings,
        'response_format':request.response_format}
    with capture.operation('model',actor,payload) as identifier:
        started=time.perf_counter()
        try:response=handler(request)
        except BaseException:
            capture.usage_rows.append({'source':'logical','logical_call_id':identifier,'actor':actor,'usage':None})
            raise
        messages=getattr(response,'result',None) or [response]
        usage=None
        for message in reversed(messages):
            usage=normalized_usage(getattr(message,'usage_metadata',None))
            if usage is not None:break
        capture.usage_rows.append({'source':'logical','logical_call_id':identifier,'actor':actor,'usage':usage})
        capture.response(identifier,'model',actor,{'messages':messages,'structured_response':getattr(response,'structured_response',None)},
            elapsed_seconds=time.perf_counter()-started,usage=usage)
        return response


def tool_call(request,handler,*,actor='manager'):
    capture=current()
    if capture is None:return handler(request)
    with capture.operation('tool',actor,request.tool_call) as identifier:
        started=time.perf_counter()
        response=handler(request)
        capture.response(identifier,'tool',actor,response,elapsed_seconds=time.perf_counter()-started)
        return response


class CapturingHttpClient(DefaultHttpxClient):
    """Preserve the OpenAI SDK's normal client defaults and retry behavior."""
    def send(self,request,*args,**kwargs):
        capture=current()
        if capture is None:return super().send(request,*args,**kwargs)
        if shutil.disk_usage(capture.root).free<512*1024*1024:
            raise CaptureError('Low disk space; stopped before sending another model request')
        logical=_operation.get()
        # Actor comes from the enclosing model operation, not a guessed model ID.
        actor=capture.operations.get(logical,{}).get('actor','unattributed')
        def body(data):
            try:return json.loads(data)
            except (ValueError,UnicodeDecodeError):
                # Keep arbitrary error-body bytes, excluding known credentials.
                for k,v in os.environ.items():
                    if len(v)>=8 and k.endswith('_API_KEY'):data=data.replace(v.encode(),b'[REDACTED]')
                return {'non_json_body_base64':base64.b64encode(data).decode()}
        payload={'method':request.method,'url':str(request.url).split('?')[0],
            'body':body(request.read())}
        with capture.operation('http',actor,payload) as identifier:
            started=time.perf_counter()
            try:response=super().send(request,*args,**kwargs)
            except BaseException:
                capture.usage_rows.append({'source':'wire','logical_call_id':logical,'actor':actor,'usage':None})
                raise
            elapsed=time.perf_counter()-started
            if kwargs.get('stream'):
                capture.response(identifier,'http',actor,{'body_not_captured':'streaming; not supported by this nonstreaming evaluator'},
                    elapsed_seconds=elapsed,status_code=response.status_code,usage=None)
                capture.usage_rows.append({'source':'wire','logical_call_id':logical,'actor':actor,'usage':None})
                return response
            raw=body(response.content)
            usage=normalized_usage(raw.get('usage')) if isinstance(raw,dict) else None
            capture.usage_rows.append({'source':'wire','logical_call_id':logical,'actor':actor,'usage':usage})
            headers={k:v for k,v in response.headers.items() if k.lower() in
                {'content-type','x-request-id','request-id','server','date','openai-processing-ms','retry-after','x-envoy-upstream-service-time'}}
            capture.response(identifier,'http',actor,{'body':raw,'headers':headers},
                elapsed_seconds=elapsed,status_code=response.status_code,usage=usage,
                request_body_bytes=len(request.content),response_body_bytes=len(response.content))
            return response
