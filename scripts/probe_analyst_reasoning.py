"""Probe reasoning_effort directly on the configured analyst's compatible server.

Uses synthetic data only. Direct HTTP prevents client libraries from silently
removing unsupported parameters. Acceptance alone does not prove enforcement.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from study_matcher.config import load_config
from study_matcher.io import write_json

PROMPT = '''Analyze this synthetic study-identity case using only the supplied facts.
Query: registry SYNTH-104, 52-week extension with 185 completers after a 270-person
six-week randomized study. Intervention: drug Z.
Candidate A: 270 participants, drug Z, six weeks, registry SYNTH-999.
Candidate B: 270 participants, drug Z, six weeks, registry SYNTH-104; its protocol
explicitly schedules a 52-week completer extension.
Choose A, B or null. Distinguish known linkage from a merely possible explanation
of the sample-size difference. Also calculate ((37*48)-(19*23))*7+136.
Return only JSON with candidate, explanation (at most two sentences), arithmetic.
'''


def payload(model, effort, max_tokens):
    body = {'model': model, 'messages': [{'role': 'user', 'content': PROMPT}], 'max_tokens': max_tokens}
    if effort != 'default':
        body['reasoning_effort'] = effort
    return body


def describe_response(data):
    choices = data.get('choices') or []
    message = choices[0].get('message', {}) if choices else {}
    answer = message.get('content')
    parsed = None
    if isinstance(answer, str):
        clean = answer.strip()
        if clean.startswith('```'):
            clean = clean.split('\n', 1)[-1].rsplit('```', 1)[0].strip()
        try:
            parsed = json.loads(clean)
        except (ValueError, TypeError):
            pass
    usage = data.get('usage') or {}
    details = usage.get('completion_tokens_details') or {}
    return {'answer': answer, 'parsed_answer': parsed,
            'synthetic_answer_correct': isinstance(parsed, dict) and parsed.get('candidate') == 'B' and parsed.get('arithmetic') == 9509,
            'reasoning_field_present': any(message.get(k) for k in ('reasoning_content', 'reasoning')),
            'reported_reasoning_tokens': details.get('reasoning_tokens'),
            'finish_reason': choices[0].get('finish_reason') if choices else None, 'usage': usage}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'matcher.alessandro-hard-gepa.toml')
    parser.add_argument('--efforts', nargs='+', choices=['default','none','minimal','low','medium','high'],
                        default=['default','none','low','medium','high'])
    parser.add_argument('--repeats', type=int, choices=range(1,4), default=1)
    parser.add_argument('--max-tokens', type=int, default=4096)
    parser.add_argument('--timeout', type=float, default=90)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if not 128 <= args.max_tokens <= 16384 or args.timeout <= 0:
        parser.error('Use max-tokens 128–16384 and positive timeout')
    config = load_config(args.config)
    model = config.prompt_optimization.reflection_model
    if config.agent.provider != 'openai_compatible' or model != f'openai/{config.agent.model}':
        parser.error('This probe targets the same configured compatible Gemma server; reflection model must match its model')
    model = model.removeprefix('openai/')
    base_url = config.agent.base_url.rstrip('/')
    endpoint = base_url + '/chat/completions'
    api_key = os.environ.get(config.agent.api_key_env, '').strip()
    if not api_key:
        parser.error(f'{config.agent.api_key_env} is required')
    directory = config.paths.work_dir / 'development_checks' / ('analyst-reasoning-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {'model': model, 'endpoint': endpoint, 'efforts': args.efforts, 'repeats': args.repeats,
                'max_tokens': args.max_tokens, 'synthetic_data_only': True, 'dry_run': args.dry_run,
                'interpretation': 'HTTP acceptance does not prove reasoning_effort was honored. Missing reasoning fields/tokens do not prove thinking is off. One synthetic task is not an analyst-quality benchmark.'}
    write_json(directory / 'provenance.json', manifest)
    if args.dry_run:
        write_json(directory / 'requests.json', [payload(model,e,args.max_tokens) for e in args.efforts])
        print(f'Dry run: {len(args.efforts)*args.repeats} planned requests; no network calls.\nArtifacts: {directory}')
        return 0
    rows=[]
    print(f'Model: {model}\nCalls: {len(args.efforts)*args.repeats}\nArtifacts: {directory}', flush=True)
    with requests.Session() as session:
        for repeat in range(args.repeats):
            for effort in args.efforts:
                body=payload(model,effort,args.max_tokens); started=time.monotonic()
                row={'effort':effort,'repeat':repeat+1,'request':body}
                try:
                    response=session.post(endpoint,headers={'Authorization':f'Bearer {api_key}'},json=body,timeout=args.timeout)
                    row['http_status']=response.status_code
                    try:
                        data=response.json()
                    except ValueError:
                        data={'non_json_response':response.text}
                    row['response']=data; row['accepted']=response.ok
                    if response.ok and isinstance(data,dict):
                        row.update(describe_response(data))
                    else:
                        row['error']=data
                except requests.RequestException as exc:
                    row.update(accepted=False,error=f'{type(exc).__name__}: {exc}')
                row['latency_seconds']=round(time.monotonic()-started,3)
                rows.append(row)
                write_json(directory/'results.json',rows)
                print(f"{effort}: accepted={row['accepted']}, status={row.get('http_status')}, "
                      f"seconds={row['latency_seconds']}, reasoning_tokens={row.get('reported_reasoning_tokens')}, "
                      f"answer_correct={row.get('synthetic_answer_correct')}",flush=True)
    lines=['# Analyst reasoning parameter probe','',manifest['interpretation'],'',
           '| Effort | HTTP | Accepted | Seconds | Input tokens | Output tokens | Reasoning tokens | Correct answer |',
           '|---|---:|---|---:|---:|---:|---:|---|']
    for row in rows:
        usage=row.get('usage',{})
        lines.append(f"| {row['effort']} | {row.get('http_status')} | {row['accepted']} | {row['latency_seconds']} | {usage.get('prompt_tokens')} | {usage.get('completion_tokens')} | {row.get('reported_reasoning_tokens')} | {row.get('synthetic_answer_correct')} |")
    (directory/'report.md').write_text('\n'.join(lines)+'\n')
    print(f"Report: {directory/'report.md'}")
    return 0 if any(row['accepted'] for row in rows) else 1


if __name__=='__main__':
    raise SystemExit(main())
