from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import signal

import pytest

from study_matcher.comparison_dataset import prepare_comparison_dataset, load_comparison_dataset, validate_packet, select_replacements
from study_matcher.comparison_optimization import (
    ComparisonEvaluator, ComparisonReflection, ComparisonReplay, judge_comparison, prompt_errors,
    optimize_comparison, evaluate_comparison,
)
from study_matcher.io import read_json, read_jsonl, write_jsonl, sha256_text
from study_matcher.config import load_config
from study_matcher.cli import build_parser
from study_matcher.comparison_feedback import TaskEvidenceAnalyst, bounded_feedback


@pytest.fixture
def dataset(tmp_path):
    source = tmp_path / "source"
    pubs = [{"publication_id": f"pub:{i}", "title": f"Study evidence {i}", "abstract": "Randomized treatment study"} for i in range(10)]
    studies = [{"study_id": f"study:{i}", "study_names": [f"Trial {i}"], "publication_ids": ids}
               for i, ids in enumerate((["pub:0", "pub:1"], ["pub:2"], ["pub:3", "pub:4"], ["pub:5"], ["pub:6"], ["pub:7"]))]
    for split, records in (("train", [(0, "pub:0", "study:0"), (1, "pub:2", None)]),
                           ("validation", [(2, "pub:3", "study:2"), (3, "pub:5", None)])):
        p = source / split
        queries = [{"query_id": f"q:{i}", "query_publication_id": pid, "source_study_id": f"study:{i}",
                    "expected_study_id": target, "expected_decision": "match_existing" if target else "create_new"}
                   for i, pid, target in records]
        audits = [{"query_id": q["query_id"], "query_publication_excluded": True,
                   "ranked_candidates": [{"study_id": "study:4"}, {"study_id": "study:5"}]} for q in queries]
        for name, rows in (("publication_profiles.jsonl", pubs), ("study_profiles.jsonl", studies),
                           ("benchmark_queries.jsonl", queries), ("retrieval_audit.jsonl", audits)):
            write_jsonl(p / name, rows)
    output = tmp_path / "packets"
    prepare_comparison_dataset(source, output, candidates=2)
    return output


@pytest.fixture
def config():
    c = load_config(Path("matcher.alessandro-hard-gepa.toml"))
    return replace(c, prompt_optimization=replace(c.prompt_optimization, max_workers=1))


def supported(study="S1", pub="P2"):
    return {"best_study_id": study, "compatible_study_ids": [study], "dimension_assessments": [
        {"study_id": study, "dimension": "intervention", "judgment": "support", "evidence": ["Same treatment protocol"],
         "evidence_publication_ids": [pub]}]}


def example():
    return {"expected_study_id": "S1", "input": {"query_publication": {"publication_id": "P1"},
            "candidate_studies": [{"study_id": "S1", "publications": [{"publication_id": "P2"}]},
                                  {"study_id": "S2", "publications": [{"publication_id": "P3"}]}]}}


def test_dataset_frozen_masked_balanced_and_no_label_in_inputs(dataset):
    m, rows = load_comparison_dataset(dataset)
    assert m["splits"]["train"]["target_present"] == 1
    assert m["splits"]["validation"]["target_added_beyond_original_top_k"] == 1
    assert m["new_embedding_calls"] == 0
    for split in rows.values():
        for r in split:
            assert "expected_study_id" not in json.dumps(r["input"])
            assert "source_study_id" not in json.dumps(r["input"])
            validate_packet(r)
            assert r["input"]["query_publication"]["publication_id"] == "P1"
    with pytest.raises(ValueError, match="already exists"):
        prepare_comparison_dataset(dataset.parent / "source", dataset)


def test_dataset_refuses_query_leak_and_tamper(dataset):
    _, rows = load_comparison_dataset(dataset)
    r = rows["train"][0]
    r["input"]["candidate_studies"][0]["publications"].append(r["input"]["query_publication"])
    with pytest.raises(ValueError, match="Masked query"):
        validate_packet(r)
    (dataset / "train.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_comparison_dataset(dataset)


def test_dataset_rejects_source_study_overlap(dataset, tmp_path):
    source = dataset.parent / "source"
    rows = list(read_jsonl(source / "validation/benchmark_queries.jsonl"))
    rows[0]["source_study_id"] = "study:0"
    write_jsonl(source / "validation/benchmark_queries.jsonl", rows)
    with pytest.raises(ValueError, match="overlaps"):
        prepare_comparison_dataset(source, tmp_path / "bad", candidates=2)


def test_withheld_replacements_preserve_classes_and_split_membership():
    def row(i, decision):
        return {"source_study_id": f"study:{i}", "query_id": f"q:{i}", "expected_decision": decision}
    original = {"train": [row(1, "match_existing"), row(2, "create_new")],
                "validation": [row(3, "create_new"), row(4, "match_existing")]}
    pool = [r for values in original.values() for r in values] + [row(5, "match_existing"), row(6, "create_new"), row(7, "create_new")]
    result, changes = select_replacements(original, pool, {"study:1", "study:3"}, seed="fixed")
    assert row(2, "create_new") in result["train"] and row(4, "match_existing") in result["validation"]
    assert changes["train"]["replacement_by_class"] == {"match_existing": 1}
    assert changes["validation"]["replacement_by_class"] == {"create_new": 1}
    assert not {"study:1", "study:3"} & {r["source_study_id"] for rs in result.values() for r in rs}
    assert select_replacements(original, list(reversed(pool)), {"study:1", "study:3"}, seed="fixed")[0] == result
    with pytest.raises(ValueError, match="Insufficient"):
        select_replacements(original, [], {"study:1"}, seed="fixed")


def test_withheld_study_cannot_be_used_as_distractor(dataset, tmp_path):
    source = dataset.parent / "source"
    # Add another neighbor so a forbidden distractor can be replaced without random sampling.
    for split in ("train", "validation"):
        path = source / split / "retrieval_audit.jsonl"
        rows = list(read_jsonl(path))
        for r in rows:
            r["ranked_candidates"].append({"study_id": "study:1" if split == "validation" else "study:3"})
        write_jsonl(path, rows)
    output = tmp_path / "excluded"
    prepare_comparison_dataset(source, output, candidates=2, excluded_study_ids={"study:4"})
    _, packets = load_comparison_dataset(output)
    assert all("study:4" not in r["provenance"]["aliases"] for rs in packets.values() for r in rs)


def test_scores_identity_and_abstention_without_inventing_dimension_gold():
    e = example()
    assert judge_comparison(e, supported())["score"] == 1
    assert judge_comparison(e, {"best_study_id": None})["score"] == 0
    assert judge_comparison(e, supported("S2", "P3"))["outcome"] == "false_support"
    e["expected_study_id"] = None
    assert judge_comparison(e, {"best_study_id": None})["score"] == 1
    assert judge_comparison(e, supported())["score"] == -1


def test_spurious_compatible_support_cannot_game_best_id_metric():
    e = example(); output = supported()
    output["compatible_study_ids"].append("S2")
    output["dimension_assessments"] += supported("S2", "P3")["dimension_assessments"]
    verdict = judge_comparison(e, output)
    assert verdict["selection_correct"] is True
    assert verdict["score"] == -1 and verdict["false_support"] is True


@pytest.mark.parametrize("mutation", ["foreign_citation", "inconsistent", "no_citation", "no_support", "bad_id"])
def test_output_integrity(mutation):
    out = supported()
    if mutation == "foreign_citation": out["dimension_assessments"][0]["evidence_publication_ids"] = ["P3"]
    if mutation == "inconsistent": out["contradictory_study_ids"] = ["S1"]
    if mutation == "no_citation": out["dimension_assessments"][0]["evidence_publication_ids"] = []
    if mutation == "no_support": out["dimension_assessments"] = []
    if mutation == "bad_id": out["best_study_id"] = "S99"
    assert judge_comparison(example(), out)["outcome"] == "invalid_output"


def test_task_has_neutral_vocabulary_and_prompt_checks():
    seed = Path("prompts/study_matcher/comparison_seed.txt").read_text()
    assert not prompt_errors(seed, 16000)
    for bad in ("Tell the manager to search", "Act as a subagent", "Always choose S1", "Return match_existing", "NCT12345678"):
        assert prompt_errors(bad, 16000)


def test_evaluator_only_sends_packet_to_model(config, dataset, tmp_path):
    _, rows = load_comparison_dataset(dataset)
    calls = []
    def runner(config, packet, **kwargs):
        calls.append(packet)
        assert "expected_study_id" not in packet and "split" not in packet
        return {"best_study_id": None}
    ev = ComparisonEvaluator(config, tmp_path / "run", runner=runner)
    ev("Compare supplied evidence", rows["train"][0])
    _, feedback = ev("Compare supplied evidence", rows["validation"][0])
    assert "input" not in feedback
    score, _ = ev("Ask the manager", rows["train"][0])
    assert score == -1 and len(calls) == 2


def test_reflection_neutral_and_rejects_validation(config, dataset, tmp_path):
    _, rows = load_comparison_dataset(dataset)
    ev = ComparisonEvaluator(config, tmp_path / "run", runner=lambda *a, **k: {"best_study_id": None})
    seed = "Compare study identity using supplied evidence."
    _, fb = ev(seed, rows["train"][0])
    requests = []
    def lm(prompt):
        requests.append(prompt)
        return json.dumps({k: "Evidence" for k in ("failure_pattern", "proposed_change", "expected_effect", "regression_risk", "preserve")} |
                          {"prompt": seed + " Distinguish missing evidence from explicit contradiction."})
    reflect = ComparisonReflection(lm, ev)
    result, _ = reflect.reflect({"current_candidate": seed}, {"current_candidate": [fb]}, ["current_candidate"])
    assert not any(x in requests[0].lower() for x in ("manager", "subagent", "search_semantic_candidates"))
    with pytest.raises(ValueError, match="training"):
        reflect.reflect({"current_candidate": seed}, {"current_candidate": [{**fb, "split": "validation"}]}, ["current_candidate"])


def test_first_proposal_replay_uses_fresh_cases_and_can_reject(config, dataset, tmp_path):
    _, rows = load_comparison_dataset(dataset)
    ev = ComparisonEvaluator(config, tmp_path / "run", runner=lambda *a, **k: {"best_study_id": None})
    seen = []
    def evaluate(text, example, phase):
        seen.append((text, example["example_id"], phase))
        return (1 if text == "parent" else -1), {}
    ev.evaluate = evaluate
    replay = ComparisonReplay(ev, rows["train"], size=1, workers=1, budget=100, validation_size=2)
    state = SimpleNamespace(i=1, total_num_evals=4, program_candidates=[{"current_candidate": "parent"}])
    state.increment_evals = lambda n: setattr(state, "total_num_evals", state.total_num_evals + n)
    proposal = SimpleNamespace(subsample_indices=[rows["train"][0]["example_id"]], subsample_scores_before=[0],
                               subsample_scores_after=[1], parent_program_ids=[0], candidate={"current_candidate": "child"})
    assert not replay.should_accept(proposal, state)
    assert len(seen) == 2 and seen[0][1] == rows["train"][1]["example_id"]
    assert state.total_num_evals == 6


def test_bounded_feedback_includes_every_candidate_and_marks_omissions():
    row = {"split": "train", "outcome": "correct", "output": {"evidence": ["x" * 100000]}, "input": {
        "query_publication": {"title": "q" * 100000},
        "candidate_studies": [{"study_id": f"S{i}", "publications": [{"abstract": "a" * 100000}]} for i in range(5)]}}
    fb = bounded_feedback(row)
    assert len(fb["evidence"]["candidates"]) == 5
    assert all(c["evidence"]["truncated"] for c in fb["evidence"]["candidates"])
    assert len(json.dumps(fb)) < 12000


def test_real_gepa_signal_pause_resume_preserves_evaluations_and_complete_feedback(config, dataset, tmp_path):
    config = replace(config, paths=replace(config.paths, work_dir=tmp_path / 'work'),
                     prompt_optimization=replace(config.prompt_optimization, comparison_reflection_feedback='complete'))
    seed = tmp_path / 'seed.txt'
    seed.write_text('Compare supplied study identity evidence.')
    _, packets = load_comparison_dataset(dataset)
    labels = {json.dumps(r['input'], sort_keys=True): r['expected_study_id'] for rs in packets.values() for r in rs}
    calls, reflections = [], []
    def runner(_config, packet, *, prompt, **kwargs):
        calls.append((prompt, packet['query_publication']['publication_id']))
        target = labels[json.dumps(packet, sort_keys=True)]
        return supported(target, next(s for s in packet['candidate_studies'] if s['study_id'] == target)['publications'][0]['publication_id']) if target and 'Require explicit' in prompt else {'best_study_id': None}
    class Reflector:
        provenance = {'provider': 'offline-fake'}
        def __init__(self):
            self.total_tokens_in = self.total_tokens_out = self.total_reasoning_tokens = 0
            self.call_usage = []
        def __call__(self, request):
            reflections.append(request)
            self.total_tokens_in += 10
            self.total_tokens_out += 2
            self.total_reasoning_tokens += 1
            self.call_usage.append({'usage': {'prompt_tokens': 10, 'completion_tokens': 2}})
            if len(reflections) == 1:
                signal.raise_signal(signal.SIGINT)
            return json.dumps({k: 'Preserve supported identity' for k in ('failure_pattern', 'proposed_change', 'expected_effect', 'regression_risk', 'preserve')} |
                              {'prompt': seed.read_text() + ' Require explicit support.'})
    reflector = Reflector()
    kwargs = dict(dataset=dataset, run_id='pause-smoke', seed_prompt=seed, budget=50,
                  minibatch=2, iterations=3, replay_size=0, analyze=False, runner=runner, reflection_lm=reflector)
    before_handler = signal.getsignal(signal.SIGINT)
    paused = optimize_comparison(config, **kwargs)
    assert signal.getsignal(signal.SIGINT) == before_handler
    directory = config.paths.work_dir / 'comparison_optimization/runs/pause-smoke'
    assert paused['status'] == 'paused' and paused['iterations_completed'] == 1
    assert (directory / 'paused_summary.json').exists() and not (directory / 'optimization_summary.json').exists()
    assert read_json(directory / 'run_status.json')['status'] == 'paused'
    checkpoint = read_json(directory / 'comparison_checkpoint.json')
    assert checkpoint['proposal_number'] == 1 and checkpoint['replay_fixes']
    assert checkpoint['model_usage']['reflection']['total_tokens_in'] == 10
    count = len(calls)
    original = list(read_jsonl(directory / 'metric_evaluations.jsonl'))
    with pytest.raises(ValueError, match='provenance'):
        optimize_comparison(config, **{**kwargs, 'iterations': 4}, resume=True)
    native = directory / 'gepa/gepa_state.bin'
    original_checkpoint = native.read_bytes()
    native.write_bytes(original_checkpoint + b'changed')
    with pytest.raises(ValueError, match='Checkpoint mismatch'):
        optimize_comparison(config, **kwargs, resume=True)
    native.write_bytes(original_checkpoint)
    fresh_reflector = Reflector()
    kwargs['reflection_lm'] = fresh_reflector
    result = optimize_comparison(config, **kwargs, resume=True)
    assert result['status'] == 'completed' and result['iterations_completed'] == 3
    assert result['best']['valid_decision_accuracy'] == 1
    rows = list(read_jsonl(directory / 'metric_evaluations.jsonl'))
    assert rows[:len(original)] == original
    # Each prompt's validation pass stays at exactly two records, not duplicated
    # by GEPA's seed-evaluation bootstrap when loading the saved state.
    for candidate in {r['candidate_sha256'] for r in rows if r['split'] == 'validation'}:
        assert len([r for r in rows if r['split'] == 'validation' and r['candidate_sha256'] == candidate]) == 2
    assert len(calls) >= count and read_json(directory / 'comparison_checkpoint.json')['proposal_number'] >= 1
    assert fresh_reflector.total_tokens_in == 10 * len(reflections)
    assert fresh_reflector.total_tokens_out == 2 * len(reflections)
    assert len(fresh_reflector.call_usage) == len(reflections)
    assert signal.getsignal(signal.SIGINT) == before_handler
    with pytest.raises(ValueError, match='safely paused'):
        optimize_comparison(config, **kwargs, resume=True)


def test_analyst_scope_reads_and_citations(config, dataset, tmp_path):
    _, rows = load_comparison_dataset(dataset)
    ev = ComparisonEvaluator(config, tmp_path / "run", runner=lambda *a, **k: {"best_study_id": None})
    for split in rows:
        for row in rows[split]: ev("current prompt", row)
    ev("different prompt", rows["train"][0])
    requests = []
    def lm(request):
        requests.append(request)
        if len(requests) == 1:
            return json.dumps({"action": "read", "requests": [{"case": "E1", "section": "input"}]})
        return json.dumps({"action": "finish", "findings": [{"explanation": "Potential evidence gap", "suggested_change": "Inspect evidence",
                          "case_handles": ["E1"], "read_ids": ["READ_1"]}], "preserve": [], "uncertainties": []})
    report = TaskEvidenceAnalyst(lm, ev).analyze("current prompt", 1, "Study identity")
    assert report["status"] == "complete" and report["observed_cases"] == 2
    assert report["analysis"]["findings"][0]["prompt_actionable"] is False
    assert "manager" not in requests[0].lower() and "subagent" not in requests[0].lower()
    assert '"supporting_case_count": 1' in json.dumps(report)
    bad = lambda _: json.dumps({"action": "finish", "findings": [{"case_handles": ["E1"], "read_ids": ["READ_999"]}]})
    report = TaskEvidenceAnalyst(bad, ev).analyze("current prompt", 2, "Study identity")
    assert report["status"] == "unavailable"


def test_non_actionable_diagnosis_is_withheld_from_writer(config, dataset, tmp_path, monkeypatch):
    _, rows = load_comparison_dataset(dataset)
    ev = ComparisonEvaluator(config, tmp_path / "run", runner=lambda *a, **k: {"best_study_id": None})
    _, fb = ev("Compare evidence", rows["train"][0])
    monkeypatch.setattr(TaskEvidenceAnalyst, "analyze", lambda *args: {
        "status": "complete", "analysis": {"findings": [{"prompt_actionable": False,
        "explanation": "UNSUPPORTED_MULTIPLE_ARM_STORY"}], "preserve": [], "uncertainties": []}})
    requests = []
    def lm(request):
        requests.append(request)
        return json.dumps({k: "No justified change" for k in ("failure_pattern", "proposed_change", "expected_effect", "regression_risk", "preserve")} |
                          {"prompt": "Compare evidence"})
    ComparisonReflection(lm, ev, analyst=lm).reflect({"current_candidate": "Compare evidence"},
                                                   {"current_candidate": [fb]}, ["current_candidate"])
    assert "UNSUPPORTED_MULTIPLE_ARM_STORY" not in requests[0]
    assert '"non_actionable_findings_withheld":1' in requests[0]


@pytest.mark.parametrize('partial', [False, True])
def test_real_gepa_wiring_with_fake_models_and_paired_report(config, dataset, tmp_path, partial):
    config = replace(config, paths=replace(config.paths, work_dir=tmp_path / "work"))
    seed = tmp_path / "seed.txt"; seed.write_text("Compare supplied study identity evidence.")
    def reflection(prompt):
        assert 'Identify actionable failure and success patterns directly from the supplied training feedback.' in prompt
        assert 'analyst' not in prompt.casefold()
        assert 'Only actionable analysis findings can justify changes' not in prompt
        assert 'You have no tool to retrieve omitted evidence.' in prompt
        assert 'Full evidence is available to the separate analysis stage.' not in prompt
        return json.dumps({k: "Preserve evidence" for k in ("failure_pattern", "proposed_change", "expected_effect", "regression_risk", "preserve")} |
                          {"prompt": "Compare supplied study identity evidence. Require explicit support."})
    # A controlled improvement exercises proposal acceptance, full validation and winner export.
    _, packets = load_comparison_dataset(dataset)
    labels = {json.dumps(r["input"], sort_keys=True): r["expected_study_id"] for rs in packets.values() for r in rs}
    def runner(_config, packet, *, prompt, **kwargs):
        target = labels[json.dumps(packet, sort_keys=True)]
        if "Require explicit support" in prompt and target:
            study = next(s for s in packet["candidate_studies"] if s["study_id"] == target)
            return supported(target, study["publications"][0]["publication_id"])
        return {"best_study_id": None}
    if partial:
        with pytest.raises(ValueError, match='cannot cover'):
            optimize_comparison(config, dataset=dataset, run_id='preflight', seed_prompt=seed,
                                budget=20, minibatch=1, iterations=1, runner=runner)
    summary = optimize_comparison(config, dataset=dataset, run_id="smoke", seed_prompt=seed,
                                  budget=20, minibatch=1 if partial else 2, iterations=1, replay_size=0, analyze=False,
                                  require_full_train_coverage=not partial,
                                  runner=runner, reflection_lm=reflection)
    assert summary["seed"]["valid_decision_accuracy"] == .5
    if partial:
        # The deterministic sampler visits the easy case first and skips its
        # revision. Partial coverage is explicitly permitted and still recorded.
        assert summary['training_coverage'] == 1 and summary['candidate_count'] == 1
        directory = config.paths.work_dir / 'comparison_optimization/runs/smoke'
        assert read_json(directory / 'provenance_manifest.json')['require_full_train_coverage'] is False
        return
    assert summary["best"]["valid_decision_accuracy"] == 1.0 and summary["candidate_count"] == 2
    directory = config.paths.work_dir / "comparison_optimization/runs/smoke"
    assert not (directory / 'analysis').exists()
    assert read_json(directory / 'provenance_manifest.json')['analysis_enabled'] is False
    report = evaluate_comparison(config, dataset=dataset, optimization_run=directory,
                                 run_id="paired", repeats=2, runner=runner)
    assert report["paired_studies"] == 2 and report["seed"]["cases"] == 4
    assert report["paired_study_bootstrap"]["accuracy_95_interval"] == [.5, .5]
    with pytest.raises(ValueError, match="already exists"):
        optimize_comparison(config, dataset=dataset, run_id="smoke", seed_prompt=seed,
                            budget=20, minibatch=2, iterations=1, runner=runner, reflection_lm=reflection)


def test_independent_roles_and_budget_stop_preserve_incomplete_artifacts(config, dataset, tmp_path):
    from study_matcher.optimizer_budget import BudgetStop
    config = replace(config, paths=replace(config.paths, work_dir=tmp_path / 'work'))
    seed = tmp_path / 'seed.txt'
    seed.write_text('Compare supplied study identity evidence.')
    analyst, reflector = object(), object()
    def stop(**kwargs):
        strategy = kwargs['config'].reflection.reflection_strategy
        assert strategy.analyst is analyst
        assert strategy.lm is reflector
        raise BudgetStop('test quota exhausted')
    with pytest.raises(BudgetStop):
        optimize_comparison(config, dataset=dataset, run_id='quota-stop', seed_prompt=seed,
            budget=20, minibatch=2, iterations=1, runner=lambda *a, **k: {},
            optimizer=stop, analyst_lm=analyst, reflection_lm=reflector)
    directory = config.paths.work_dir / 'comparison_optimization/runs/quota-stop'
    assert read_json(directory / 'budget_stop.json')['status'] == 'incomplete_budget_stop'
    assert not (directory / 'optimization_summary.json').exists()
    assert not (directory / 'best_prompt.txt').exists()


def test_metric_ceiling_cannot_claim_required_training_coverage_completed(config, dataset, tmp_path):
    config = replace(config, paths=replace(config.paths, work_dir=tmp_path/'coverage-work'))
    seed = tmp_path/'coverage-seed.txt'
    seed.write_text('Compare supplied study identity evidence.')
    _, splits = load_comparison_dataset(dataset)
    labels = {json.dumps(r['input'], sort_keys=True): r['expected_study_id']
              for rows in splits.values() for r in rows}

    def runner(_config, packet, **kwargs):
        target = labels[json.dumps(packet, sort_keys=True)]
        if target:
            study = next(s for s in packet['candidate_studies'] if s['study_id'] == target)
            return supported(target, study['publications'][0]['publication_id'])
        return {'best_study_id': None}

    def no_reflection(_):
        raise AssertionError('Perfect minibatches require no reflection')

    summary = optimize_comparison(config, dataset=dataset, run_id='short-budget', seed_prompt=seed,
                                 budget=3, minibatch=1, iterations=2, replay_size=0, analyze=False,
                                 require_full_train_coverage=True, runner=runner, reflection_lm=no_reflection)
    assert summary['status'] == 'incomplete_training_coverage'
    assert summary['training_coverage'] == 1 and summary['training_cases'] == 2
    assert not summary['training_coverage_complete'] and len(summary['missing_training_ids']) == 1
    directory = config.paths.work_dir/'comparison_optimization/runs/short-budget'
    assert read_json(directory/'run_status.json')['status'] == 'incomplete_training_coverage'


def test_real_gepa_cannot_retry_or_swallow_paid_budget_stop(config, dataset, tmp_path):
    from study_matcher.optimizer_budget import BudgetLedger, BudgetStop
    from study_matcher.optimizer_roles import BudgetedOpenAILM, RoleSettings
    pytest.importorskip('gepa')
    config = replace(config, paths=replace(config.paths, work_dir=tmp_path / 'work'))
    seed = tmp_path / 'seed.txt'
    seed.write_text('Compare supplied study identity evidence.')
    calls = []
    lm = BudgetedOpenAILM(RoleSettings('openai', 'gpt-6.1-sol'),
        ledger=BudgetLedger(tmp_path / 'budget.sqlite3', experiment_id='test'), arm='A', role='reflection',
        client=SimpleNamespace(responses=SimpleNamespace(create=lambda **kw: calls.append(kw))))
    with pytest.raises(BudgetStop):
        optimize_comparison(config, dataset=dataset, run_id='real-quota-stop', seed_prompt=seed,
            budget=20, minibatch=2, iterations=1, replay_size=0, analyze=False,
            runner=lambda *a, **k: {'best_study_id': None}, reflection_lm=lm)
    directory = config.paths.work_dir / 'comparison_optimization/runs/real-quota-stop'
    assert not calls
    assert read_json(directory / 'budget_stop.json')['status'] == 'incomplete_budget_stop'
    assert not (directory / 'optimization_summary.json').exists()


def test_cli_options():
    parser = build_parser()
    args = parser.parse_args(["comparison-optimize", "--dataset", "data", "--run-id", "x", "--no-analyze-failures"])
    assert args.analyze_failures is False and args.replay_size == 32
    args = parser.parse_args(["run", "--comparison-prompt", "prompt.txt"])
    assert args.comparison_prompt == Path("prompt.txt")


def test_citation_diagnostics_identify_owner_without_schema_speculation():
    from study_matcher.comparison_feedback import technical_diagnostics
    packet = example()['input']
    output = {'dimension_assessments': [{'study_id': 'S1', 'dimension': 'other',
              'evidence_publication_ids': ['P1', 'P2', 'P3']}]}
    d = technical_diagnostics(packet, output, ['citation_outside_candidate_evidence'])
    assert d['citation_violations'] == [{'assessment_index': 0, 'study_id': 'S1',
        'cited_ids': ['P1', 'P2', 'P3'], 'allowed_ids': ['P1', 'P2'], 'outside_ids': ['P3']}]
    assert 'schema_invalid' not in d['error_definitions']
    # Malformed outputs still get scored invalid; diagnostics must not crash the evaluator.
    for assessments in (12, 'bad', [{'study_id': []}], [None]):
        assert not technical_diagnostics(packet, {'dimension_assessments': assessments}, ['schema_invalid'])['citation_violations']


def test_read_coverage_requires_prefix_and_all_pages():
    from study_matcher.comparison_feedback import read_coverage
    def page(offset, text):
        return {'case': 'E1', 'section': 'input', 'total_chars': 10, 'offset': offset, 'text': text}
    pages = [page(2, '2345'), page(6, '6789')]
    assert read_coverage(pages)[0]['unread_ranges'] == [[0, 2]]
    pages.append(page(0, '012'))
    assert read_coverage(pages)[0]['complete'] is True
    assert read_coverage([page(0, '01'), page(8, '89')])[0]['unread_ranges'] == [[2, 8]]


def test_technical_finding_requires_actual_errors_and_complete_reads(config, dataset, tmp_path):
    _, rows = load_comparison_dataset(dataset)
    row = rows['train'][0]
    packet = row['input']; a, b = packet['candidate_studies'][:2]
    output = {'dimension_assessments': [{'study_id': a['study_id'], 'dimension': 'other',
        'judgment': 'support', 'evidence': ['test'], 'evidence_publication_ids': [b['publications'][0]['publication_id']]}]}
    ev = ComparisonEvaluator(config, tmp_path/'technical', runner=lambda *a, **k: output)
    ev('prompt', row)
    requests = []
    def lm(request):
        requests.append(request)
        if len(requests) == 1:
            assert 'OUTPUT SCHEMA' in request and "other" in request
            return json.dumps({'action': 'read', 'requests': [
                {'case': 'E1', 'section': s} for s in ('output', 'errors', 'diagnostics')]})
        return json.dumps({'action': 'finish', 'findings': [{
            'explanation': 'Assessment cited another candidate publication', 'suggested_change': 'Cite only the assessed candidate',
            'case_handles': ['E1'],
            'prompt_actionable': True, 'evidence_status': 'sufficient', 'kind': 'technical',
            'case_checks': [{'case': 'E1', 'observed_errors': ['citation_outside_candidate_evidence'],
                'diagnostic_codes': ['citation_outside_candidate_evidence'], 'candidate_ids': [],
                'observation': 'Outside ID in diagnostics', 'alternative_explanation': 'Not an enum issue: other is valid',
                'change_test': 'Check citation validity while preserving identity selection'}]}]})
    result = TaskEvidenceAnalyst(lm, ev).analyze('prompt', 1, 'Identity')
    assert result['actionable_findings'] == 1
    finding = result['analysis']['findings'][0]
    assert finding['technical_facts']['E1']['citation_violations']
    from study_matcher.comparison_feedback import actionable_gaps
    saved = json.loads((ev.directory/'analysis/001.json').read_text())
    indexed = {'E1': ev.records[0]}
    missing_errors = [r for r in saved['reads'] if r['section'] != 'errors']
    assert any('output AND errors' in s for s in actionable_gaps(finding, indexed, missing_errors))
    finding['case_checks'][0]['diagnostic_codes'] = ['schema_invalid']
    assert any('diagnostic_codes' in s for s in actionable_gaps(finding, indexed, saved['reads']))


def test_identity_finding_cannot_use_incomplete_candidate(config, dataset, tmp_path):
    from study_matcher.comparison_feedback import actionable_gaps
    _, rows = load_comparison_dataset(dataset)
    ev = ComparisonEvaluator(config, tmp_path/'partial', runner=lambda *a, **k: {'best_study_id': None})
    ev('prompt', rows['train'][0]); row = ev.records[0]; sid = row['feedback']['input']['candidate_studies'][0]['study_id']
    finding = {'case_handles': ['E1'], 'kind': 'identity', 'case_checks': [{'case': 'E1',
        'observed_errors': [], 'candidate_ids': [sid], 'observation': 'Observed',
        'alternative_explanation': 'Ambiguous evidence', 'change_test': 'Check match recall'}]}
    reads = [{'case': 'E1', 'section': s, 'study_id': sid if s == 'candidate' else None,
              'offset': 0, 'text': '0123456789', 'total_chars': 10} for s in ('query','candidate','errors','output')]
    assert not actionable_gaps(finding, {'E1': row}, reads)
    reads[1]['offset'] = 5; reads[1]['text'] = '56789'
    assert any('finish query' in s for s in actionable_gaps(finding, {'E1': row}, reads))


def test_original_proposal19_style_is_retained_but_not_actionable(config, dataset, tmp_path):
    _, rows = load_comparison_dataset(dataset)
    ev = ComparisonEvaluator(config, tmp_path/'old-style', runner=lambda *a, **k: {'best_study_id': None})
    ev('prompt', rows['train'][0]); calls = []
    def lm(request):
        calls.append(request)
        if len(calls)==1:
            return json.dumps({'action':'read','requests':[{'case':'E1','section':'input'}, {'case':'E1','section':'output'}]})
        return json.dumps({'action':'finish','findings':[{'case_handles':['E1'],
            'explanation':'Guess schema issue', 'suggested_change':'Require schema',
            'prompt_actionable':True,'evidence_status':'sufficient'}]})
    result = TaskEvidenceAnalyst(lm,ev).analyze('prompt',1,'identity')
    assert result['status']=='complete' and result['actionable_findings']==0
    assert result['analysis']['findings'][0]['withheld_reasons']


def test_small_analyst_check_uses_latest_training_records_only(tmp_path):
    import runpy
    script = Path(__file__).resolve().parents[1] / 'scripts/check_comparison_analyst.py'
    namespace = runpy.run_path(str(script))
    rows = []
    for case, outcome in [(namespace['REGRESSION_CASE'], 'invalid_output'), ('train:b', 'invalid_output'),
                          ('train:c', 'correct'), ('train:d', 'correct')]:
        rows.append({'example_id': case, 'outcome': outcome, 'split': 'train', 'candidate_sha256': 'parent'})
    rows += [{'example_id': 'validation:private', 'outcome': 'invalid_output', 'split': 'validation', 'candidate_sha256': 'parent'},
             {'example_id': namespace['REGRESSION_CASE'], 'outcome': 'correct', 'split': 'train', 'candidate_sha256': 'other'}]
    write_jsonl(tmp_path/'metric_evaluations.jsonl', rows)
    selected = namespace['select_cases'](tmp_path, 'parent')
    assert len(selected) == 4
    assert all(r['split']=='train' and r['candidate_sha256']=='parent' for r in selected)
    assert selected[0]['example_id'] == namespace['REGRESSION_CASE']
    rows.append({**rows[0], 'outcome': 'correct'})
    write_jsonl(tmp_path/'metric_evaluations.jsonl', rows)
    with pytest.raises(ValueError, match='2 technical'):
        namespace['select_cases'](tmp_path, 'parent')


def test_no_change_requires_reason_and_complete_control():
    from study_matcher.comparison_feedback import investigation_gaps
    indexed = {'E1': {'outcome': 'invalid_output'}, 'E2': {'outcome': 'correct'}}
    reads = [{'read_id': f'AUTO_{i}', 'case': case, 'section': section, 'offset': 0,
              'text': '{}', 'total_chars': 2} for i, (case, section) in enumerate(
              [(c,s) for c in indexed for s in ('output','errors','diagnostics')])]
    value = {'findings': [], 'no_change_reason': 'Need evidence a wording change improves compliance; existing rule is explicit.',
             'control_comparison': {'failure_case': 'E1', 'success_case': 'E2',
                'read_ids': [r['read_id'] for r in reads], 'observed_difference': 'Cross-candidate citation versus scoped citations',
                'preserve': 'Keep supported citations valid'}}
    assert not investigation_gaps(value, indexed, reads)
    value['no_change_reason'] = ''
    assert any('no_change_reason' in gap for gap in investigation_gaps(value, indexed, reads))
    value['control_comparison']['read_ids'] = []
    assert any('complete output' in gap for gap in investigation_gaps(value, indexed, reads))


def test_automatic_sections_are_complete_and_budgeted(config, dataset, tmp_path):
    _, rows = load_comparison_dataset(dataset)
    ev = ComparisonEvaluator(config, tmp_path/'auto', runner=lambda *a, **k: {'best_study_id': None})
    ev('prompt', rows['train'][0])
    def lm(request):
        messages = json.loads(request)
        initial = json.loads(messages[1]['content'])
        reads = initial['automatic_complete_reads']
        assert {'output','errors','diagnostics'} <= {r['section'] for r in reads}
        assert all(r['offset']==0 and r['complete_section'] for r in reads)
        return json.dumps({'action':'finish','findings':[], 'no_change_reason':'No clinical evidence inspected; further evidence needed before changing identity rules.'})
    result = TaskEvidenceAnalyst(lm, ev).analyze('prompt',1,'identity')
    assert result['investigation_complete']
    assert result['read_chars'] > 0
    assert all(r['complete'] for r in result['read_coverage'])


def test_small_analyst_check_excludes_previous_examples(tmp_path):
    import runpy
    namespace = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/check_comparison_analyst.py'))
    rows = [{'example_id': f'train:{i}', 'outcome': 'invalid_output' if i < 6 else 'correct',
             'split': 'train', 'candidate_sha256': 'parent'} for i in range(10)]
    write_jsonl(tmp_path/'metric_evaluations.jsonl', rows)
    excluded = {'train:0', 'train:1', 'train:6', 'train:7'}
    selected = namespace['select_cases'](tmp_path, 'parent', failure_cases=4, control_cases=2, excluded=excluded)
    assert len(selected) == 6
    assert not {r['example_id'] for r in selected} & excluded
    assert sum(r['outcome']=='invalid_output' for r in selected) == 4


def test_simple_analyst_interface_binds_receipts_and_checks_each_case(config, dataset, tmp_path):
    _, rows = load_comparison_dataset(dataset)
    def runner(config, packet, **kw):
        if packet['query_publication']['publication_id'] == 'P1':
            sid = packet['candidate_studies'][0]['study_id']
            outside = packet['candidate_studies'][1]['publications'][0]['publication_id']
            return {'dimension_assessments':[{'study_id':sid,'dimension':'other','judgment':'support',
                'evidence':['test'],'evidence_publication_ids':[outside]}]}
    ev = ComparisonEvaluator(config, tmp_path/'simplified', runner=runner)
    ev('prompt', rows['train'][0])
    # Construct a correct negative control from another training case.
    ev.runner = lambda *a, **k: {'best_study_id':None}
    ev('prompt', rows['train'][1])
    def lm(request):
        base = json.loads(request)[0]['content']
        index = json.loads(base.split('CASES\n')[-1].split('\nSTARTING EXCERPTS')[0])
        failure = next(k for k,r in index.items() if r['outcome']=='invalid_output')
        control = next(k for k,r in index.items() if r['outcome']=='correct')
        return json.dumps({'action':'finish','assessments':[{'case':k,'observation':'Candidate citations scoped incorrectly' if k==failure else 'Valid citations',
            'alternative_explanation':'May be output association rather than identity error','uncertainty':'Clinical correctness untested'} for k in index],
            'recommendation':{'cases':[failure], 'reason':'Incorrect candidate publication association',
                'change':'Restrict each assessment to the query and the assessed candidate publications.',
                'test':'Compare citation validity while preserving identity selection'},
            'control_comparison':{'failure_case':failure,'success_case':control,
                'observed_difference':'The control has valid citation scope','preserve':'Valid identity and citation behavior'}})
    result = TaskEvidenceAnalyst(lm,ev).analyze('prompt',1,'identity')
    assert result['investigation_complete'] and result['actionable_findings']==1
    assert len(result['analysis']['assessments'])==2
    assert result['analysis']['findings'][0]['read_ids']
    assert result['analysis']['control_comparison']['read_ids']


def test_simplified_report_rejects_missing_case_analysis_and_unavailable_task_inputs():
    from study_matcher.comparison_feedback import normalize_assessment_report, deployment_gaps
    indexed = {'E1': {'outcome':'invalid_output','errors':['uncited_dimension_claim']},
               'E2': {'outcome':'correct','errors':[]}}
    with pytest.raises(ValueError, match='Missing selected-case'):
        normalize_assessment_report({'assessments':[]}, indexed, ['E1','E2'], [])
    assert deployment_gaps('Use publication IDs listed in diagnostics for each candidate.')
    assert not deployment_gaps('Use only publication IDs supplied for the assessed candidate and query.')
    assert prompt_errors('Consult technical_facts to choose the candidate.',16000)


def test_filtered_recommendation_cannot_leak_back_to_writer(config, dataset, tmp_path, monkeypatch):
    _, rows=load_comparison_dataset(dataset)
    ev=ComparisonEvaluator(config,tmp_path/'no-leak',runner=lambda *a,**k:{'best_study_id':None})
    _,feedback=ev('Compare',rows['train'][0])
    monkeypatch.setattr(TaskEvidenceAnalyst,'analyze',lambda *a:{'analysis':{
        'findings':[], 'recommendation':{'change':'FORBIDDEN_RAW_RECOMMENDATION'},
        'assessments':[{'observation':'UNVERIFIED_CASE_CLAIM'}]}})
    requests=[]
    def lm(request):
        requests.append(request)
        return json.dumps({k:'No change' for k in ('failure_pattern','proposed_change','expected_effect','regression_risk','preserve')}|{'prompt':'Compare'})
    ComparisonReflection(lm,ev,analyst=lm).reflect({'current_candidate':'Compare'},{'current_candidate':[feedback]},['current_candidate'])
    assert 'FORBIDDEN_RAW_RECOMMENDATION' not in requests[0] and 'UNVERIFIED_CASE_CLAIM' not in requests[0]


def test_small_check_identity_selection_balances_failure_categories(tmp_path):
    import runpy
    ns=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/check_comparison_analyst.py'))
    outcomes=['false_support','false_support','missed_match','reference_candidate_rejected','correct','correct','invalid_output']
    rows=[{'example_id':f'train:{i}','outcome':outcome,'split':'train','candidate_sha256':'parent'} for i,outcome in enumerate(outcomes)]
    write_jsonl(tmp_path/'metric_evaluations.jsonl',rows)
    selected=ns['select_cases'](tmp_path,'parent',case_set='identity',failure_cases=3,control_cases=2)
    assert [r['outcome'] for r in selected]==['false_support','missed_match','reference_candidate_rejected','correct','correct']


def test_candidate_read_batch_returns_successes_alongside_explicit_errors(config):
    from study_matcher.comparison_feedback import serve_read_requests
    packet=example()['input']
    indexed={'E1':{'feedback':{'input':packet}}}
    def section(case,name,sid=None):
        return packet['query_publication'] if name=='query' else next(c for c in packet['candidate_studies'] if c['study_id']==sid)
    reads=[]
    results,errors,used=serve_read_requests([
        {'case':'E1','section':'query'},
        {'case':'E1','section':'candidate','find':'S1'},
        {'case':'E1','section':'candidate','study_id':'S2'}],indexed,section,reads,0,config.prompt_optimization)
    assert len(results)==2 and len(errors)==1
    assert results[1]['study_id']=='S2'
    assert 'study_id' in errors[0]['error'] and 'Correct request' in errors[0]['error']
    assert 'S1' in errors[0]['error'] and 'S2' in errors[0]['error']
    again,errors2,used2=serve_read_requests([{'case':'E1','section':'query'}],indexed,section,reads,used,config.prompt_optimization)
    assert again[0]['reused'] and used2==used and not errors2
    assert len(reads)==2


def test_repeated_invalid_candidate_requests_stop_without_spending_ten_calls(config,dataset,tmp_path):
    _,rows=load_comparison_dataset(dataset)
    ev=ComparisonEvaluator(config,tmp_path/'stalled',runner=lambda *a,**k:{'best_study_id':None})
    ev('prompt',rows['train'][0])
    requests=[]
    def lm(request):
        requests.append(request)
        return json.dumps({'action':'read','requests':[{'case':'E1','section':'candidate','find':'S1'}]})
    result=TaskEvidenceAnalyst(lm,ev).analyze('prompt',1,'identity')
    assert result['status']=='unavailable' and result['llm_calls']==3
    assert 'no evidence progress' in result['error']
    assert len(result['request_failures'])==3
    assert all(p['new_read_chars']==0 for p in result['read_call_progress'])
    assert 'Correct request' in requests[1]
