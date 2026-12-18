"""Resumable 2,000-query final matcher benchmark for a newly frozen reader pair.

This is one optimized-pair run, not a new paired baseline experiment. It reuses
development queries; it cannot establish independent generalization.
"""
from collections import Counter
from pathlib import Path

from .comparison_reader_setup import ROOT, SAMPLE, WORK, CONFIGS
from .frozen_pair_evaluation import partition_queries, checked_rows, write_immutable, StoredOnly
from .io import canonical_json, read_json, read_jsonl, sha256_file, write_json, write_text


def checked_predictions(directory, expected, *, complete=False):
    rows = list(read_jsonl(directory / 'predictions.jsonl')) if (directory / 'predictions.jsonl').exists() else []
    traces = list(read_jsonl(directory / 'traces.jsonl')) if (directory / 'traces.jsonl').exists() else []
    ids = [r['query_id'] for r in rows]
    if len(set(ids)) != len(ids) or ids != [r['query_id'] for r in traces] or not set(ids) <= expected:
        raise ValueError('Benchmark predictions/traces disagree or contain duplicate/unexpected queries')
    if complete and set(ids) != expected:
        raise ValueError('Final benchmark is incomplete')
    return rows


def prepare(config, pipeline):
    if (config.sample_dir != SAMPLE or config.agent.provider != 'openai_compatible'
            or 'gemma' not in config.agent.model.lower() or not config.agent.comparison_enabled
            or config.agent.comparison_mode != 'pairwise' or not config.evidence.full_text_enabled
            or config.evidence.full_text_owner != 'comparison'):
        raise ValueError('Final benchmark requires the same Gemma sweep corpus and comparison-owned PDF tools')
    frozen = pipeline / 'frozen'
    receipt = read_json(frozen / 'pair.json')
    for role in ['main', 'comparison']:
        if sha256_file(frozen / (role + '.txt')) != receipt[role]['sha256']:
            raise ValueError('Frozen benchmark prompt changed: ' + role)
    queries = checked_rows(SAMPLE / 'benchmark_queries.jsonl', 'query_id')
    train = checked_rows(config.optimization_dataset_dir / 'train/benchmark_queries.jsonl', 'query_id')
    validation = checked_rows(config.optimization_dataset_dir / 'validation/benchmark_queries.jsonl', 'query_id')
    diagnoses = checked_rows(WORK / 'runs/alessandro-pairwise-sweep2000-v1/diagnostic_cases.jsonl', 'query_id')
    lineage = partition_queries(queries, train, validation, diagnoses)
    if {k: len(lineage['groups'][k]) for k in ['all', 'train', 'validation', 'remaining', 'historical_failures']} != {
            'all': 2000, 'train': 800, 'validation': 200, 'remaining': 1000, 'historical_failures': 316}:
        raise ValueError('Final benchmark must retain all 2,000 queries and all 316 historical failures')
    for split in ['train', 'validation']:
        for name in ['publication_profiles.jsonl', 'study_profiles.jsonl']:
            if sha256_file(config.optimization_dataset_dir / split / name) != sha256_file(SAMPLE / name):
                raise ValueError('Benchmark corpus differs from main-agent training corpus')
    experiment = pipeline / 'benchmark'
    run_id = pipeline.name + '-matcher2000'
    paths = set(Path(__file__).parent.glob('*.py')) | {
        CONFIGS['main'], pipeline / 'plan.json', frozen / 'pair.json',
        *[frozen / (role + extension) for role in ['main', 'comparison'] for extension in ['.txt', '.json']],
        *[SAMPLE / name for name in ['manifest.json', 'benchmark_queries.jsonl', 'publication_profiles.jsonl',
            'study_profiles.jsonl', 'index_manifest.json']],
        *[config.optimization_dataset_dir / split / 'benchmark_queries.jsonl' for split in ['train', 'validation']],
        ROOT / 'scripts/run_comparison_reader_benchmark.py', ROOT / 'scripts/run_comparison_reader_pipeline.py',
        config.optimization_dataset_dir / 'manifest.json',
        WORK / 'runs/alessandro-pairwise-sweep2000-v1/diagnostic_cases.jsonl',
    }
    for key in ['main_summary', 'comparison_summary']:
        paths.add(Path(receipt[key]))
    plan = {'format': 'comparison-reader-final-benchmark-v1', 'config_hash': config.config_hash,
        'run_ids': {'optimized': run_id}, 'query_count': 2000, 'lineage': lineage,
        'prompts': {role: receipt[role]['sha256'] for role in ['main', 'comparison']},
        'pdf_store': str(config.paths.pdf_store_dir),
        'snapshot_comparison_receipt': str(frozen / 'comparison.json'),
        'scope': 'Reused Alessandro sweep: 800 training, 200 selection-validation, 1000 other historically successful queries. Not an independent test.',
        'capture_policy': 'Complete raw HTTP/model/tool captures, token accounting, latency, diagnostics and case exports; no reflector or analyst calls.',
        'input_sha256': {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(paths)}}
    write_immutable(experiment / 'plan.json', canonical_json(plan) + '\n')
    write_immutable(experiment / 'version_summary.json', canonical_json({
        'run_id': run_id, 'main': receipt['main'], 'comparison': receipt['comparison'],
        'summary': 'Fresh full matcher evaluation of the new sequentially optimized frozen pair. Only the comparison subagent reads PDFs. No historical predictions are imported; no fresh baseline arm is run.'}) + '\n')
    return experiment, plan


def write_report(config, plan, experiment):
    directory = config.runs_dir / plan['run_ids']['optimized']
    diagnoses = {r['query_id']: r for r in read_jsonl(directory / 'diagnostic_cases.jsonl')}
    groups = {}
    for name, ids in plan['lineage']['groups'].items():
        cases = [diagnoses[qid] for qid in ids]
        outcomes = Counter(c['outcome'] for c in cases)
        groups[name] = {'queries': len(cases), 'correct': outcomes['correct'],
            'accuracy': outcomes['correct'] / len(cases) if cases else None,
            'mean_utility': sum(1 if c['outcome'] == 'correct' else 0 if c['outcome'] == 'missed_existing_study' else -1 for c in cases) / len(cases) if cases else None,
            'outcomes': dict(outcomes),
            'failure_categories': dict(Counter(c.get('primary_cause') or 'unclassified' for c in cases if c['outcome'] != 'correct'))}
    write_json(experiment / 'stratum_results.json', {'scope': plan['scope'], 'groups': groups})
    lines = ['# Final comparison-reader matcher benchmark', '', plan['scope'], '',
        'One newly frozen optimized pair; no new baseline arm and no paired improvement claim.', '',
        '| Query group | Cases | Accuracy | Mean utility |', '|---|---:|---:|---:|']
    for name in ['all', 'train', 'validation', 'remaining', 'historical_failures']:
        row = groups[name]
        lines.append(f"| {name} | {row['queries']} | {row['accuracy']:.2%} | {row['mean_utility']:.4f} |")
    lines += ['', 'Utility: correct +1; missed existing study 0; other errors −1.', '',
        'See stratum_results.json for outcome and automatic failure-category counts; these diagnoses are not manual causal adjudication. '
        'metrics.json lives in the matcher run. timing.json/timing_report.md record wall time and resume sessions. '
        'thesis_measurements.json/.md and per-run analysis_cases, model_calls and tool_calls JSONL/CSV contain usage, latency, tool/PDF evidence and missingness. '
        'Complete raw captures and source snapshots are retained. No paid embeddings, analyst, reflector or optimizer are called in this benchmark.']
    write_text(experiment / 'report.md', '\n'.join(lines) + '\n')


def execute(config, pipeline):
    from .cli import evaluate_run
    from .evaluation_timing import EvaluationTiming
    from .frozen_pair_evaluation import preflight
    from .runner import run_sample
    from .thesis_measurements import snapshot_sources, audit_run, write_thesis_tables, integrity_manifest
    from .vector_store import StudyVectorStore
    experiment, plan = prepare(config, pipeline)
    expected = set(plan['lineage']['groups']['all'])
    run_id = plan['run_ids']['optimized']; directory = config.runs_dir / run_id
    state_path = experiment / 'state.json'
    state = read_json(state_path) if state_path.exists() else {'status': 'prepared'}
    if state['status'] == 'completed':
        checked_predictions(directory, expected, complete=True)
        audit_run(directory, expected_ids=expected, require_complete=True)
        for name, digest in read_json(experiment / 'artifact_integrity.json')['sha256'].items():
            if sha256_file(config.paths.work_dir / name) != digest:
                raise ValueError('Completed benchmark artifact changed: ' + name)
        print('Final benchmark already complete:', experiment / 'report.md', flush=True)
        return 0
    timing = EvaluationTiming(experiment); store = None
    try:
        with timing.phase('source_snapshot'):
            snapshot_sources(experiment, plan)
        with timing.phase('preflight'):
            preflight(config, plan, output=experiment)
        state.update(status='running'); write_json(state_path, state)
        before = len(checked_predictions(directory, expected))
        store = StudyVectorStore(config, embedding_client=StoredOnly())
        print(f'Final Gemma matcher benchmark: {before}/2000 saved; comparison-only PDF access; paid calls blocked.', flush=True)
        with timing.phase('evaluation_pipeline', arm='optimized', completed_before=before) as phase:
            run_sample(config, run_id=run_id, resume=True, vector_store=store, query_ids=expected,
                manager_prompt=(pipeline / 'frozen/main.txt').read_text(),
                comparison_prompt=(pipeline / 'frozen/comparison.txt').read_text(), capture_raw=True)
            phase['completed_queries_after'] = len(checked_predictions(directory, expected, complete=True))
            write_json(directory / 'metrics.json', evaluate_run(config, run_id))
        with timing.phase('raw_capture_audit'):
            audit_run(directory, expected_ids=expected, require_complete=True)
        with timing.phase('thesis_measurement_tables'):
            write_thesis_tables(config, plan, experiment)
        with timing.phase('report'):
            write_report(config, plan, experiment)
        with timing.phase('artifact_integrity_manifest'):
            integrity_manifest(config, experiment, plan)
        state.update(status='completed'); write_json(state_path, state)
        print('Final benchmark complete:', experiment / 'report.md', flush=True)
        return 0
    except KeyboardInterrupt:
        state.update(status='paused'); write_json(state_path, state)
        print('Paused safely. Saved benchmark results retained. Repeat the pipeline command to resume.', flush=True)
        return 130
    except BaseException:
        state.update(status='failed'); write_json(state_path, state)
        raise
    finally:
        if store is not None:
            store.client.close()
        timing.finish(state['status'], runs_dir=config.runs_dir, run_ids=plan['run_ids'], workers=config.agent.evaluation_workers)
