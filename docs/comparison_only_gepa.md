# Optimize study comparison as a standalone task

Implemented 12 October 2026. This is a separate experiment from the earlier complete-matcher GEPA runs. Existing runs and their prompts are preserved.

This document is the implementation reference for comparison-only GEPA: dataset construction, prompts, feedback, acceptance, statistical evaluation, commands and saved artifacts. Source map and feedback contracts updated through **13 October 2026**; see the analyst hardening section below for changes after the first completed runs. This documents behavior and preparation, not completion or improvement of either full optimization run.

## Source map: separate implementation and shared code

**Yes: comparison-only optimization has its own dataset, feedback/analyst and optimization modules.** It uses GEPA's `optimize_anything` engine with a custom reflection strategy and acceptance criterion. It does not run the previous complete-matcher optimization loop or optimize two prompts together. The comparison executor and several utility functions are shared to avoid divergence from deployment behavior.

Symbols below are searchable pointers; prefer them over line numbers, which move as development continues.

| Source | Symbols / responsibility |
|---|---|
| [comparison_dataset.py](../src/study_matcher/comparison_dataset.py) | `PACKET_QUESTION`, `prepare_comparison_dataset`, `prepare_withheld_comparison_dataset`, `select_replacements`, `validate_packet`, `load_comparison_dataset`: neutral task question, fixed evidence, exclusion/replacement, masking and integrity checks |
| [comparison_feedback.py](../src/study_matcher/comparison_feedback.py) | `TaskEvidenceAnalyst.analyze`: **analyst prompt**, allowed evidence reads, report validation and audit trail; `bounded_feedback`, `excerpt`: per-case feedback excerpts |
| [comparison_optimization.py](../src/study_matcher/comparison_optimization.py) | `OBJECTIVE`, `judge_comparison`, `prompt_errors`: objective, scoring and prompt validity; `ComparisonEvaluator.evaluate`: numeric score and feedback; `ComparisonReflection.reflect`: **writer prompt and exact GEPA feedback assembly**; `ComparisonReplay`: acceptance; `optimize_comparison`: GEPA configuration; `evaluate_comparison`, `aggregate`: paired evaluation and metrics |
| [comparison_seed.txt](../prompts/study_matcher/comparison_seed.txt) | **Task seed prompt**: the instructions GEPA changes; distinct from analyst/writer instructions |
| [agent.py](../src/study_matcher/agent.py) | `execute_comparison`: shared structured comparison execution; existing `compare_candidate_studies` tool delegates to it |
| [models.py](../src/study_matcher/models.py) | `CandidateComparison`, `CandidateDimensionAssessment`: authoritative structured-output schema, also supplied to the writer |
| [config.py](../src/study_matcher/config.py) | Prompt-optimization settings, defaults and validation, including feedback and analyst read limits |
| [matcher.alessandro-hard-gepa.toml](../matcher.alessandro-hard-gepa.toml) | Task/reflection model configuration and worker settings used by the prepared experiment |
| [cli.py](../src/study_matcher/cli.py) | `comparison-prepare`, `comparison-prepare-withheld`, `comparison-optimize`, `comparison-evaluate`, and later deployment via `run --comparison-prompt` |
| [run_comparison_ablation.sh](../scripts/run_comparison_ablation.sh) | Matched analyst-off/on launch commands, dataset, budgets and unique run IDs |
| [optimization_strategy.py](../src/study_matcher/optimization_strategy.py) | Shared `parse_reflection_response` and `proposal_quality` helpers |
| [optimization_analysis.py](../src/study_matcher/optimization_analysis.py) | Shared `_json_response` parser only; its older whole-matcher analyst is **not** the analyst for this experiment |
| [prompt_optimization.py](../src/study_matcher/prompt_optimization.py) | Shared `_ExampleLoader`, `_reflection_lm_kwargs`, `_package_version`; not the comparison loop's implementation |
| [test_comparison_optimization.py](../tests/test_comparison_optimization.py) | Dedicated offline tests for dataset, feedback, scoring, replay, real GEPA integration with fake models, and paired evaluation |

The analyst and writer prompts are assembled in Python, **not standalone prompt text files**. For their exact text in a particular run, read that run's saved `analysis/NNN.json` and `proposals/NNN.json`; current source may have changed since the run. The older [GEPA feedback guide](gepa_feedback_flow.md) describes the complete-matcher route and must not be substituted for this component-specific contract.

## Why isolate comparison

Earlier optimization evaluated a complete search-and-decision workflow. A good evidence-comparison prompt could still receive a poor reward because the reference study was never retrieved or supplied. The new task freezes the evidence first and asks a narrower question:

> Which, if any, supplied candidate describes the same underlying study as this incoming publication?

The task model and GEPA's prompt writer see a single task prompt, its input/output contract and relevant evidence. Their instructions do not describe a manager/subagent hierarchy, another prompt or a search policy. The selected prompt can later be used by the existing comparison tool, but that deployment relationship is not part of the learning task.

This isolation should make failures easier to attribute and each evaluation less expensive in model calls. It does not guarantee easier clinical judgments or a larger accuracy gain. It cannot repair retrieval failures, and component gains must subsequently be checked in the complete matcher.

## Prepared dataset

The prepared dataset is [alessandro-comparison-1k-withheld76-v2](../.cache/study_matcher/comparison_optimization/datasets/alessandro-comparison-1k-withheld76-v2/manifest.json). It derives from the repaired-metadata hard-case Alessandro cohort and its saved retrieval audits, with the 76 original comparison-labelled failure studies withheld and replaced within their original split and decision class. No embedding or Qdrant call is needed to prepare or run this experiment.

**These packets were reconstructed from study/publication profiles and ranked retrieval audits. They were not extracted from the historical `compare_candidate_studies` calls.** The first version retained all 1,000 studies. The active v2 dataset replaces the 76 comparison-labelled failure studies, while retaining the other 924 in their original splits. It still includes studies where the old workflow never invoked comparison. Historical failure counts describe complete-matcher outcomes, not verified comparison failures. Saved diagnostics supply provenance labels only; they do not choose the packet's candidate studies.

| Split | Source studies / packets | Reference candidate supplied | No matching candidate supplied | Original sweep failures / successes |
|---|---:|---:|---:|---:|
| Training | 800 | 400 | 400 | 159 / 641 |
| Optimization validation | 200 | 100 | 100 | 40 / 160 |
| Total | 1,000 | 500 | 500 | 199 / 801 |

Each study contributes one incoming-publication query and one fixed packet of **five candidates**:

- For an existing-study case: its reference study, represented by companion publications, plus four retrieved distractors.
- For a singleton/new-study case: five retrieved distractors and a null reference answer.
- Distractors are near-neighbors from the saved retrieval audit, not random unrelated publications. The reference source study is excluded from negative candidates.
- Candidate order is deterministically shuffled. IDs are replaced by packet-local `S1`–`S5` and `P1`… handles. Actual titles, authors, abstracts, registry identifiers and other available descriptive evidence remain intact.
- Every candidate includes all available linked publication metadata. The incoming publication is excluded from candidate publication lists. Missing fields remain unknown. No full-text excerpts are invented.
- Reference labels, retrieval ranks, source outcomes and provenance are outside the task model's input. Only the evaluator and training feedback can use the answer label.

The correct study is deliberately added to positive packets even when it was not in the original first five retrieved candidates: **77 training and 15 validation cases**. This removes retrieval as a reason to fail those cases. The resulting score measures **comparison conditional on supplied evidence**, not natural retrieval recall or complete-matcher accuracy.

Target-position counts vary by deterministic shuffle; position is not a label. Hashes lock every packet, split file and source input. Preparation refuses to overwrite an existing dataset. Loading rejects hash changes, duplicate source-study/query IDs and masked-publication leakage.

### Withheld comparison-failure benchmark

All **76 source studies** labelled `comparison_failure` in the original sweep are excluded from both optimization splits **and from candidate evidence**. This removed 61 training cases (12 target-present, 49 no-match) and 15 validation cases (one target-present, 14 no-match). Deterministic replacements come from the unused portion of the original 2,000-study sweep, all of which were original successes. Each replacement preserves the removed case's split and class; none comes from the 100-study MVP.

The [withheld-case manifest](../.cache/study_matcher/comparison_optimization/datasets/alessandro-comparison-1k-withheld76-v2/withheld_cases.json) records source-study IDs, query IDs, replacements and source hashes. The original v1 dataset is preserved and should not be used for the new on/off comparison. Both arms now use v2. A source cohort is saved alongside v2 so construction is reproducible; its background profiles are not sent to the models except through filtered packets.

These 76 studies are reserved for later historical-comparison replay. Their automatic categories and actual tool inputs still need review before scoring that benchmark. This step reserves them; it does not claim 76 validated replay packets already exist. They have informed prior development, so the later result is a withheld regression check, not a pristine generalization test.

### Dataset limitations

These are previously exposed development studies, not a new independent test. Training and validation query studies are disjoint but share the original search background. A background study can appear as a distractor across splits. The 199 retained original failures refer to the old complete matcher, not necessarily failures on these new packets.

Source membership provides a reference identity label. It does **not** supply adjudicated support/conflict/unknown labels for each clinical dimension, and some source groupings may be debatable. This experiment therefore does not claim to measure clinical explanation accuracy. Difficult or disputed cases should be reviewed rather than converted into permissive matching rules.

The first dataset's negative class comes from singleton studies. It does not include additional target-removed variants of multi-publication studies. A later robustness set can add those variants, grouped with the same source study and kept in its original split, to test rejection when retrieval misses an existing target. We have not multiplied correlated variants and treated them as independent studies.

## Task prompt, output and shared execution

The new [seed prompt](../prompts/study_matcher/comparison_seed.txt) describes biomedical study identity and the `CandidateComparison` schema. It has no search instructions or references to another agent. It explicitly assigns these meanings:

- `best_study_id`: one supported supplied candidate, or null.
- Null: none of the **supplied** candidates is supported; it does not assert that no matching study exists elsewhere.
- `compatible_study_ids`: candidates positively supported as the same study, not merely similar topics.
- `contradictory_study_ids`: candidates with explicit conflicting evidence. Uncertain candidates need not appear in either list.
- `dimension_assessments`: support/conflict/unknown judgments with concise evidence and visible publication citations.

A selected candidate must appear in the compatible list and have a cited support assessment. The output cannot mark the same candidate both compatible and contradictory. Citations must belong to the incoming publication or the particular candidate being assessed.

The standalone evaluator and existing comparison tool both call `execute_comparison` in [agent.py](../src/study_matcher/agent.py). They therefore share the model transport, structured-output schema, retry limit, content-JSON normalization and optional context-compaction behavior. The helper also checks that citations refer to publications actually in that comparison packet, rather than any previously discovered publication.

The old built-in comparison prompt is not silently replaced. A successful optimized prompt must be explicitly selected for later matcher evaluation.

## Objective and success metrics

The task retains the previous asymmetric +1/0/−1 idea, applied to fixed-candidate identity judgments:

| Outcome | Utility |
|---|---:|
| Correct candidate or correct null, with valid and consistent output | +1 |
| Null despite the reference candidate being supplied | 0 |
| Wrong candidate or false positive support in `compatible_study_ids` | −1 |
| Explicit rejection of the reference candidate | −1 |
| Invalid schema, inconsistent lists, invalid/unsupported citations, execution failure or invalid prompt | −1 |

False support in the compatible list is penalized even if `best_study_id` is correct. Otherwise the optimized output could look correct under top-one accuracy while still returning misleading positive evidence.

Output-validity checks establish structure and citation scope, not whether a cited sentence truly proves identity. Dimension judgments are not scored against fabricated gold labels. Correct reference selection is scored separately from the stricter valid-decision outcome so formatting regressions remain visible.

Reports include:

| Metric | Meaning |
|---|---|
| Mean utility | GEPA's selection objective |
| Exact selection accuracy | Selected ID/null agrees with reference; reported separately from output validity |
| Valid decision accuracy | Correct identity choice with all scored output checks satisfied |
| Target-present recall | Valid correct choices among packets containing the reference candidate |
| No-match specificity | Valid correct null outputs on negative packets |
| False-support rate | Fraction supporting an incorrect candidate via best ID or compatible list |
| Output validity rate | Structural, consistency and citation checks passed |
| Outcome counts | Correct, missed match, false support, reference rejected, invalid output, execution/invalid prompt |
| Efficiency | Model attempts, total tokens and latency |

The expected benefit is better identity discrimination: fewer incorrect positive supports without losing supported matches. **No numerical improvement target is claimed before measuring the new seed baseline.** These utilities and accuracies are not directly comparable with the earlier complete-matcher results because the task input and output checks differ.

## What GEPA receives

For each training minibatch, reflection receives:

1. The current standalone prompt, output schema and explicit objective.
2. Python-calculated outcome counts.
3. Per-case reference choice, actual structured output and concrete validation errors.
4. Bounded excerpts for the incoming publication and **every** supplied candidate; truncation is explicit.
5. An optional task-specific evidence-analysis report.

There are no retrieval-route recommendations, another prompt's text or manager/subagent responsibilities in this reflection request. The writer must identify a failure mechanism, propose one coherent change and explain the expected effect, regression risk and behavior to preserve. Architecture-specific instructions and copied case identifiers are rejected. Case handles are legitimate in task **outputs**, but must not be memorized in reusable prompts.

### Separate evidence analyst

The analyst is enabled by default. It considers the latest recorded training evaluation per study for the exact selected parent prompt, including earlier replay observations. It does not pool unrelated versions or read validation cases.

It starts with up to four failed and two successful examples and code-calculated counts. Through a bounded read protocol it can inspect **all observed training cases for that parent**, with access to full task inputs, individual query/candidate sections, outputs, execution records, errors and separately labelled references. The read interface pages the evidence rather than silently omitting later publications. The actual task model still receives the full fixed packet, subject only to the existing configured execution compaction policy.

Findings cite supporting case handles and actual read receipts. Code checks those receipts and counts supporting cases. Actionable findings must explicitly claim sufficient evidence and pass the technical/identity-specific complete-read requirements described below. Missing actionability defaults to false. Uncertain/reference-only findings stay in the audit artifact and are withheld from the writer's recommendations. Reference-only reads cannot justify a prompt change. This establishes access to evidence, not the correctness of every clinical causal assertion. An unavailable analysis report is explicitly recorded and supplies no findings; normal minibatch feedback remains available. The writer may retain the current prompt if a change is unjustified.

Library defaults allow six analyst calls, 100,000 characters of requested reads and 16,000 characters per page. Since 13 October the Alessandro experiment config explicitly allows **ten calls and 150,000 read characters**, retaining 16,000-character pages. Full raw evidence stays in saved evaluation records even when reflection uses excerpts.

Sources: [feedback and analyst](../src/study_matcher/comparison_feedback.py), [scoring, reflection, replay and GEPA integration](../src/study_matcher/comparison_optimization.py), [dataset builder](../src/study_matcher/comparison_dataset.py).

### Three model calls with different responsibilities

| Role | Prompt source | Receives | Produces |
|---|---|---|---|
| Task model | Seed or candidate prompt; `execute_comparison` | Incoming publication and fixed candidates, without reference answer | `CandidateComparison` |
| Optional analyst | `TaskEvidenceAnalyst.analyze`, local `base` string | Current parent prompt, objective, observed training counts, starting excerpts and controlled reads | Evidence-backed findings, preservation notes and uncertainties; **no replacement prompt** |
| GEPA reflection writer | `ComparisonReflection.reflect`, local `request` string | Current prompt, objective, schema, minibatch counts, bounded case feedback and optional filtered analysis | Replacement prompt plus its experimental rationale |

The analyst and writer currently use the same configured reflection LM object, through separate requests. Analyst-on adds an analysis stage; it does not replace the ordinary writer or scoring function. Model-facing instructions describe one standalone study-identity task, not a manager/subagent architecture.

### Exact evaluator-to-GEPA contract

`ComparisonEvaluator.evaluate` returns `(numeric_score, feedback)`. The score drives GEPA selection; the feedback dictionary supplies evidence for reflection. The dictionary contains:

```text
split
outcome
errors
reference_best_study_id
output
reference_note
input                      # included only for training cases
technical_diagnostics      # added 13 October; training only
```

The evaluator also writes a richer `metric_evaluations.jsonl` record: example/query/source-study IDs, packet and prompt hashes, expected ID, phase, score, output validity, selection correctness, false-support flag, structured output, feedback, latency, token usage, model attempts, trace events and execution error. The writer does **not** automatically receive every field or all records from this file.

`ComparisonReflection.reflect` accepts only `reflective_dataset["current_candidate"]` containing training feedback. It assembles the request in this order:

1. Instructions to identify one supported mechanism, preserve successes and propose one coherent behavioral change.
2. `OBJECTIVE`: fixed utility and interpretation of labels.
3. `OUTPUT SCHEMA`: `CandidateComparison.model_json_schema()`.
4. `CURRENT PROMPT`: the selected parent, which need not be the original seed.
5. `MINIBATCH COUNTS`: Python counts by outcome for this reflection batch.
6. `OPTIONAL TRAINING ANALYSIS`: null when analyst-off; otherwise report status, observed-case counts and filtered analyst output.
7. `TRAINING FEEDBACK`: one bounded feedback object per case in the reflection batch.
8. Required response fields: `failure_pattern`, `proposed_change`, `expected_effect`, `regression_risk`, `preserve`, `prompt`.

`bounded_feedback` retains reference/outcome fields, bounds errors and output, and replaces full input with separate query and candidate excerpts. Every candidate gets excerpt space. Each excerpt records `text`, `truncated` and `total_chars`. `feedback_max_chars` controls excerpt allocation; it is not a strict cap on the entire serialized request. Full packet evidence remains in the evaluator records and can be read by the analyst.

The response parser and quality checks run before the proposal is evaluated. A rejected proposal returns the unchanged parent and records the reason. `accepted_for_evaluation` in a proposal artifact means it passed these checks, **not** that it passed minibatch/replay or became the selected best prompt.

### What the analyst can inspect, and what it cannot

The analyst builds its index from in-memory evaluator records for the **exact parent prompt hash**, retaining the latest observation per training example. Thus its scope can exceed the current minibatch, including earlier replay observations for that same prompt. It does not combine failures from all candidate versions. It starts with up to four failures and two successes in a deterministic order that varies with proposal number; these are not guaranteed to represent all failure mechanisms.

| Read section | Content |
|---|---|
| `query` | Full incoming-publication metadata available in the fixed packet |
| `candidate` + `study_id` | One supplied candidate and its publication evidence |
| `input` | Entire fixed task packet |
| `output` | Actual structured task response |
| `errors` | Scoring/validation or execution errors |
| `diagnostics` | Deterministic error definitions, citation ownership and offending assessment/IDs (added 13 October) |
| `execution` | Saved trace events with `actor` fields recursively removed |
| `reference` | Expected best ID, explicitly marked reference-only |

This is a controlled read interface over relevant recorded artifacts, **not unrestricted filesystem access**. It cannot browse arbitrary Markdown analyses, older runs, source profiles, unseen cases, optimization-validation evidence or the reserved 76 studies. Historical failure categories are provenance, not an automatic causal summary injected into reflection. There is no retrieval trajectory to diagnose in this fixed-evidence task.

Reads accept an offset and optional literal `find`, return bounded pages and a `next_offset`, and create `READ_n` receipts with content hashes. One request can ask for one to four sections. Read limits come from `failure_analysis_max_calls`, `failure_analysis_max_read_chars` and `failure_analysis_page_chars` in the config. These limit requested evidence and call count, not total prompt tokens including repeated conversation history.

The analyst's final report contains at most six findings, each with `explanation`, `case_handles`, `read_ids`, `suggested_change`, `uncertainty`, `evidence_status` and `prompt_actionable`; code adds `supporting_case_count`. It also returns `preserve` and `uncertainties`. Supporting counts are counts of cited distinct cases, not estimates of how many uninspected cases share that root cause.

Before forwarding the report, code retains only findings explicitly marked actionable with sufficient evidence and complete required reads. Since 13 October, every actionable finding needs complete output and error reads; technical findings additionally need complete diagnostics, while identity findings need complete query and relevant candidate evidence (or the whole input). Non-actionable findings remain in the analyst artifact, and the writer sees their withheld count. Report-level preservation notes and uncertainties still reach the writer. Receipt checks verify what was read; they cannot prove the proposed clinical explanation is correct or that every decisive passage was inspected.

There are consequently **two different count scopes**: writer minibatch outcome counts, and analyst counts across all observed training examples for the exact parent. Neither is a full-dataset failure census. If the analyst exhausts its allowance without a valid final report, its status is `unavailable`; ordinary minibatch feedback remains usable.

### One proposal cycle and its audit trail

```text
Select a parent prompt and training minibatch
  -> evaluate parent (or reuse GEPA-cached evaluations)
  -> optional analyst reads observed training evidence for that parent
  -> writer receives counts + case feedback + filtered analysis
  -> validate proposed prompt
  -> evaluate challenger on the same minibatch
  -> require strict utility improvement
  -> fresh paired replay on separate training controls
  -> if replay passes, evaluate all 200 optimization-validation packets
  -> update candidate selection; repeat within the configured limits
```

With `skip_perfect_score=True`, GEPA may skip proposing a revision for a perfect minibatch. An iteration therefore need not create a proposal or an analyst report. The analyst runs **before writing a proposal**, using observations already available; it is not a mandatory report after every completed iteration. New candidate evaluations become eligible analyst evidence if that prompt is selected as a later parent.

For a particular proposal `NNN`, inspect:

1. `proposals/NNN.json`: `reflection_input` is the exact writer request, including the analysis actually forwarded; `raw_response`, `hypothesis`, `quality`, `error` and `proposed_prompt` explain the attempted change.
2. `analysis/NNN.json` when enabled: `history` stores exact analyst requests/responses; `reads` stores evidence receipts; `case_sources` maps temporary E-handles to evaluator example IDs; `result` retains the unfiltered report and counts.
3. `metric_evaluations.jsonl`: join on example IDs and prompt SHA to recover actual case evidence, decisions and scores. Proposal number alone does not identify an evaluator row.
4. `proposal_decisions.jsonl`: minibatch/replay scores and acceptance reason, indexed by GEPA iteration. Iteration number and proposal number are not interchangeable.
5. `provenance_manifest.json`, `seed_prompt.txt`, `best_prompt.txt`, `optimization_summary.json`: frozen settings/hashes and final selection. GEPA state under `gepa/` supplies candidate ancestry.

This distinguishes a numerical improvement, the writer's intended fix, the analyst's hypothesis and the evidence that actually supports it. None of those alone establishes an independent statistical improvement.

## Acceptance and statistical comparison

The proposed configuration uses **32-case minibatches, 32-case replay, 50 proposal iterations and a 10,000 metric-evaluation ceiling**. Eight workers come from the existing Alessandro config. A metric evaluation is a comparison task run, not necessarily one HTTP call: structured-output retries can make several model attempts. Analyst/reflection requests are additional and are saved separately from metric accounting.

Proposals require strict minibatch utility improvement. Replay uses fresh parent/challenger evaluations, including from the first proposal. It excludes the current minibatch and validation, balances target-present/absent controls where possible and prioritizes previous fixes/successes. Acceptance requires nondecreasing replay utility and **zero newly incorrect replay decisions**. Passing proposals receive full 200-case validation. This is regression protection, not a significance test.

The 10,000 ceiling can stop optimization before 50 iterations. With every proposal advancing, a nominal maximum would be `200 + 50 × (64 + 64 + 200) = 16,600` evaluations before caching. The saved summary records actual coverage, evaluator records and engine metric accounting; it does not claim the ceiling must be spent or every case evaluated equally.

`comparison-evaluate` runs fresh paired seed/selected evaluations, defaulting to three repetitions. It averages repetitions within each study and calculates class-stratified paired bootstrap intervals with 20,000 resamples. It does not treat 600 observations per prompt as 600 independent studies. Exact McNemar is also reported when using one repetition; it is not applied to pooled repeated calls.

This repetition check still uses the optimization-validation studies. It measures stability on reused cases, **not independent generalization**. Promotion needs a separately specified evaluation and then an end-to-end test with fixed search/decision behavior and the comparison tool enabled. Utility improvement alone does not establish preserved false-support behavior.

## Commands

The 1,000 packets have already been prepared. To reproduce them under a new output directory:

```bash
.venv/bin/python matcher.py comparison-prepare-withheld \
  --config matcher.alessandro-hard-gepa.toml \
  --source-dataset .cache/study_matcher/prompt_optimization/datasets/alessandro-hard-mix-1k-manager-direct-v5 \
  --sweep-sample .cache/study_matcher/samples/alessandro-seed-sweep-2k-v1 \
  --sweep-run .cache/study_matcher/runs/alessandro-seed-sweep-2k-v1 \
  --output-dir .cache/study_matcher/comparison_optimization/datasets/alessandro-comparison-1k-withheld76-v2
```

Do not rerun preparation into the existing directory; it deliberately refuses overwrites. To scale the cohort, prepare a different source cohort with the required metadata/audits, use a new output directory and increase the iteration/budget settings appropriately. There is no hard-coded 1,000-case limit in this pipeline.

Run optimization from the repository root:

```bash
.venv/bin/python matcher.py comparison-optimize \
  --config matcher.alessandro-hard-gepa.toml \
  --dataset .cache/study_matcher/comparison_optimization/datasets/alessandro-comparison-1k-withheld76-v2 \
  --seed-prompt prompts/study_matcher/comparison_seed.txt \
  --run-id "alessandro-comparison-v2-$(date +%Y%m%d-%H%M%S)" \
  --minibatch-size 32 --replay-size 32 --iterations 50 --budget 10000
```

The timestamp prevents run-directory collisions. Use `--no-analyze-failures` for a controlled analyst-off experiment. Qdrant and the embedding API are not used; the configured Gemma task and reflection endpoints must be available. This command starts a new run; interrupted runs are preserved but are not automatically resumed.

After optimization, substitute the actual run directory:

```bash
.venv/bin/python matcher.py comparison-evaluate \
  --config matcher.alessandro-hard-gepa.toml \
  --dataset .cache/study_matcher/comparison_optimization/datasets/alessandro-comparison-1k-withheld76-v2 \
  --optimization-run .cache/study_matcher/comparison_optimization/runs/ACTUAL_RUN_ID \
  --run-id "comparison-paired-$(date +%Y%m%d-%H%M%S)" --repeats 3
```

For later end-to-end evaluation, `matcher.py run` now accepts `--comparison-prompt PATH`. It refuses this option if the configured comparison tool is disabled. Keep the other prompt and all retrieval settings fixed when attributing a difference to this component. No automatic deployment of the optimized prompt occurs.

## Matched analyst-off / analyst-on experiment

Run both arms with one command from the repository root:

```bash
bash scripts/run_comparison_ablation.sh
```

The script runs analyst **off first, then on**, sequentially, with a shared timestamp in their distinct run IDs. It stops if either run fails and does not overwrite or resume historical runs. The script has been prepared; creating it does not launch optimization.

| Setting | Both arms |
|---|---|
| Dataset / seed prompt | Identical frozen 1,000-study packets and `comparison_seed.txt` |
| Task / reflection model | Same configured Gemma model |
| GEPA random seed | 20261012 |
| Minibatch / replay | 32 / 32; zero newly incorrect replay decisions |
| Maximum proposals / metric calls | 50 / 10,000 **per arm** |
| Workers | Eight from the current config |
| Difference | `--no-analyze-failures` versus `--analyze-failures` |

The off arm still receives numerical outcome counts, output errors and bounded case evidence. It disables only the separate artifact-reading LLM analyst. The on arm adds that analysis and its accepted recommendations. Both retain the same prompt-quality and replay checks.

The combined metric ceiling is 20,000. Analyst/reflection calls are additional; analyst-on is not an equal-total-compute experiment. Model inference can vary even with the same GEPA seed, so the two seeds may obtain different baseline scores and the search trajectories can diverge. A single sequential pair is exploratory. Compare within-arm gains, false support, validity, inference variability and resource usage, then freshly evaluate the frozen selected prompts on identical packets before drawing an analyst-benefit conclusion. These reused validation packets remain selection data.

For a later deployment-distribution check, a separate dataset can replay actual historical comparison tool inputs. Such a dataset would inherit which candidates the earlier workflow selected and omit cases where comparison was never called; it answers a different question from the current controlled comparison packets.

## Artifacts and verification

Optimization writes to `.cache/study_matcher/comparison_optimization/runs/<run-id>/`:

- `seed_prompt.txt`, `best_prompt.txt`, `provenance_manifest.json`.
- `metric_evaluations.jsonl`: packet hashes, outcomes, outputs, full execution evidence and resources.
- `proposals/NNN.json`: exact writer request/response, hypothesis and rejection reasons.
- `analysis/NNN.json`: analyst requests, responses, read receipts and case-source mapping.
- `proposal_decisions.jsonl`: paired minibatch/replay scores and acceptance.
- GEPA's candidate state, `optimization_summary.json` and readable `report.md`.

Paired evaluation has a separate immutable directory with records, provenance, `summary.json` and `report.md`. No old optimization artifacts are overwritten.

Automated coverage includes split/masking integrity, file-hash tampering, false-support penalties, candidate-specific citations, neutral reflection instructions, validation exclusion, analyst read receipts, first-proposal replay, an actual GEPA engine run with fake models that accepts a better candidate, and grouped repeated statistical evaluation. The existing matcher tests also cover the shared comparison execution path. See [tests](../tests/test_comparison_optimization.py) and [readiness record](comparison_only_gepa_readiness.json) for the verification snapshot.

## Completed first ablation

Both v2 analyst-off/on runs completed. See the [13 October results analysis](comparison_gepa_v2_results_2026-10-13.md) for scores, selected prompt changes, analyst reliability, replay behavior and exploratory paired statistics. The 76-case reserved benchmark remains unevaluated.

A [complete proposal-19 analyst/reflection example](comparison_gepa_example_019/README.md) preserves every saved model exchange and audits evidence coverage. It shows an actionable finding misdiagnosing a recorded cross-candidate citation error as a possible schema/enum problem.

## Analyst hardening after the proposal-19 audit — 13 October 2026

Implemented in `comparison_feedback.py` and `comparison_optimization.py`; protocol identifier `comparison-evidence-audit-v2`. Historical runs and transcripts remain unchanged. The complete-matcher analyst in `optimization_analysis.py` is not replaced by this component-specific protocol.

### Supplied facts and required investigation

- The analyst now receives the full `CandidateComparison` schema and explicit scoring-error definitions. The instructions state that `other` is a valid dimension and that a cross-candidate citation is not a dimension-enum error.
- Every indexed case exposes its actual errors alongside its outcome. A new `diagnostics` read returns query/candidate publication ownership plus each offending assessment index, cited IDs, allowed IDs and outside IDs, computed in Python.
- Task feedback now includes deterministic `technical_diagnostics`. Bounded writer feedback additionally retains a full `recorded_errors` list; clinical evidence excerpts remain bounded.
- Findings contain `kind` (`technical` or `identity`) and one `case_checks` entry per supporting case: exact observed errors, diagnostic codes, relevant candidate IDs, an observation, an alternative explanation and a testable change. This is a concise audit, not a request to expose hidden model reasoning.
- Every actionable finding requires complete output and errors reads. An invalid-output diagnosis must be technical, must read complete diagnostics and must preserve the actual error codes. No speculative schema substitution is accepted in those codes.
- An identity finding requires complete query and named candidate sections (or full input). Named candidates must include the reference and any positively selected/supported candidates. Labels still do not establish clinical evidence sufficiency.
- Execution/prompt failures cannot justify clinical prompt revisions. A technical diagnosis need not reread every long abstract, and must not claim the clinical judgment was validated merely because citation ownership was checked.

### Partial evidence and repair

`read_coverage` merges supplied character intervals per case/section/candidate. A search landing halfway through a section does not count as full inspection, even if it reaches the end. Multiple pages can collectively complete a section. The analyst receives coverage with explicit unread ranges, remaining calls and remaining read allowance after reads.

An attempted actionable finding with incomplete requirements gets one evidence-repair opportunity when calls remain. If it still lacks support, the finding is retained with `withheld_reasons`, marked non-actionable and withheld from the writer. It does not invalidate an otherwise parseable entire report. A null suggested change becomes an empty, non-actionable suggestion instead of forcing the model to invent a recommendation to repair the format. Unknown case/read handles remain errors.

Saved reports expose `read_coverage`, `actionable_findings`, per-call `request_chars`, finding coverage, deterministic `technical_facts` and protocol version. The writer receives the technical facts attached to actionable findings even when the cases came from earlier observations outside its current minibatch. Its instructions give recorded errors precedence over analyst hypotheses. A completed empty report remains distinguishable from useful actionable analysis.

This checks evidence access and technical consistency, not truth of every natural-language assertion. An LLM can still misinterpret biomedical evidence. Receipts prove text was supplied, not that it was understood. More cases or more calls do not automatically create a better diagnosis.

### Investigation allowance and model settings

The Alessandro config now permits up to **10 analyst calls and 150,000 requested evidence characters**, with **16,000-character pages**. Previous runs used 6/100,000/16,000. These are ceilings; targeted technical diagnoses may finish in fewer calls. Limits are exported in new run provenance. Extra calls can increase cost, and a future paid-model run needs measured provider usage/spend controls rather than relying on metric-call budgets.

Model/provider configuration was not changed. The reflection LM is still shared by analyst and writer. `_reflection_lm_kwargs` forwards the compatible Gemma endpoint/key when appropriate; it does not copy `agent.reasoning_effort` or task context-compaction settings. Thus the task config's `reasoning_effort = "none"` does not establish the analyst's effective thinking mode. No explicit analyst reasoning level is currently sent, and server-side behavior was not verified in this update.

Context capacity and evidence coverage are different: increasing the model's context limit cannot retrieve omitted pages or repair a wrong diagnosis when the actual error is already visible. The first-run analyst requests peaked at about 105,000 characters (roughly 26,000 tokens using the earlier heuristic), while writer requests were much larger. Actual tokenization, deployment context limits and output allowance must be checked before a model change; the configured task window is not a measured server capacity.

Gemma 4 supports thinking mode through model/template configuration; Google's [thinking documentation](https://ai.google.dev/gemma/docs/capabilities/thinking) describes `enable_thinking=True` for its Transformers path. An OpenAI-compatible deployment may expose different controls; do not assume a generic `high` reasoning parameter enables the intended mode. More reasoning is a testable option, not a guarantee of reliable analysis. A small, training-only comparison should measure diagnosis accuracy, unsupported actionable claims, read completion, report validity and cost before spending another full GEPA budget.

### Verification

Offline tests cover cross-candidate citation diagnosis (including valid `other`), malformed-output resilience, page/prefix coverage, required error/diagnostic reads, exact error-code preservation, blocked partial clinical evidence and withholding the earlier proposal-19-style unsupported recommendation. Existing GEPA integration and matcher/statistical suites passed as well. No new live Gemma or paid-model optimization was launched during this change.

### Small live analyst check before another optimization

From the repository root:

```bash
.venv/bin/python scripts/check_comparison_analyst.py
```

The [check script](../scripts/check_comparison_analyst.py) loads the latest saved observations for the selected prompt of the completed analyst-on run, selecting two invalid-output training cases (including the historical E17 case) and two successful training controls. No validation records enter analysis. It invokes only the updated analyst, capped at ten calls; it does not invoke the matcher, embeddings or reflection writer. New E-handles may differ from the historical ones.

Artifacts go into a unique `.cache/study_matcher/development_checks/comparison-analyst-<timestamp>/` directory. It saves selected records, provenance, exact analysis exchanges/read coverage, provider usage exposed by GEPA LM, deterministic error facts, summary and a readable report. A completed report can still contain no useful findings or incorrect natural-language diagnoses; review against the recorded facts before launching GEPA. Reported zero cost may mean missing model pricing.

`--dry-run` performs selection/preparation without contacting any model. `--max-calls` accepts 2–10. The configured reflection model is used; no model switch is implicit. This is a targeted citation-diagnosis regression check, not a broad clinical-analysis benchmark.

### Follow-up: complete technical packets and justified stopping (v3)

The first live check correctly identified citation errors but stopped with partial reads and no recommendation or reason. Protocol `comparison-evidence-audit-v3` now automatically supplies complete output/errors/diagnostics for the initially selected failures and successes whenever each section fits one page. These have `AUTO_n` receipts, count toward the read allowance, and are capped collectively at the smaller of 48,000 characters or half that allowance. Large sections still require paging; none is silently declared complete.

When failures and successes are available, the report must contain `control_comparison`: a failed case, a successful case, receipt IDs proving complete output/error/diagnostic coverage for both, an observed difference and behavior to preserve. A report without actionable changes must explain `no_change_reason`; it need not invent a change. Incomplete conclusions get a repair opportunity. Remaining checklist gaps are saved and all recommendations are withheld. `investigation_complete` distinguishes completion of the checklist from merely returning a parseable report; it is not a guarantee of clinical truth. The small-check command returns a nonzero exit code when the investigation is incomplete.

Evidence gaps are recorded even for non-actionable findings and downgrade their evidence status to uncertain. These checks cannot prove that an LLM correctly interprets supplied evidence; review findings against the computed facts. Existing optimization results remain unchanged.

### Simplified analyst interface — protocol v4

After the six-new-case check, the model-facing finish contract was simplified. This section supersedes the earlier model-authored receipt/case-check requirements; those details remain in saved audits but are generated by Python.

The analyst now returns:

```json
{
  "action": "finish",
  "assessments": [
    {
      "case": "E1",
      "observation": "What the output did and which evidence supports that observation",
      "alternative_explanation": "Another possible cause, or why it is unlikely",
      "uncertainty": "What this inspection cannot establish",
      "candidate_ids": []
    }
  ],
  "recommendation": {
    "cases": ["E1"],
    "reason": "The supported common mechanism",
    "change": "One reusable instruction change using only task-visible information",
    "test": "How to measure the intended fix and preserved successes"
  },
  "control_comparison": {
    "failure_case": "E1",
    "success_case": "E3",
    "observed_difference": "The contrast supported by the outputs",
    "preserve": "Successful behavior the change must preserve"
  },
  "no_change_reason": "",
  "uncertainties": []
}
```

This is a shape illustration; real output needs an assessment for **every initially selected case**, including the named success control. It can add other observed cases, up to twelve assessments. A recommendation can be null with an explicit reason when no change is justified. Identity recommendations still require relevant candidate IDs and complete clinical evidence reads. Technical assessments do not establish clinical correctness.

`normalize_assessment_report` binds the model's observations to the recorded errors and constructs the internal `case_checks`. Python attaches all actual supplied receipts for each named case and for the control comparison. Complete-read requirements remain: binding receipts cannot make an unread section complete. Case-specific observations, alternative explanations, uncertainty and a testable recommendation remain the model's responsibility. Missing/duplicate/unknown cases are rejected. Partial evidence is explicitly recorded.

The internal actionable findings retain the prior audit structure, so GEPA still receives checked findings with concrete technical facts. Raw assessments and the unfiltered combined recommendation stay in the analyst artifact; they are excluded from the writer request to prevent rejected recommendations leaking back through another field. Legacy finish-shaped reports can still be parsed, but new instructions ask only for the simplified format.

The analyst and writer now explicitly know that the deployed comparison task receives only `question`, `query_publication`, `candidate_studies` and the output schema. `deployment_gaps` conservatively flags explicit references to analyst-only diagnostics, receipts and reference answers in recommended changes and candidate prompts. For example, “use IDs listed in diagnostics” is rejected; “use IDs supplied for the assessed candidate and query” is permitted. This is a textual safeguard, not a proof that all natural-language dependencies are valid.

Protocol version `comparison-evidence-audit-v4` is saved in reports and new optimization provenance. No task scoring weights, data splits or clinical reference labels changed. Model behavior under the simplified interface has been tested offline with fake responses; a new live check has not yet been run for v4.

### Broader training-only identity check (same v4 interface)

```bash
.venv/bin/python scripts/check_comparison_analyst.py --case-set identity --failure-cases 3 --control-cases 2 --exclude-prior-checks
```

Selection cycles deterministically through `false_support`, `missed_match` and `reference_candidate_rejected`, then adds correct controls. Available categories are balanced where possible; provenance records actual outcomes. `--exclude-prior-checks` excludes cases from all completed live analyst checks (including incomplete-investigation summaries), not dry-run preparations. The verified first selection has one of each failure category and two correct controls, all new training cases for the same frozen parent prompt. At most ten analyst calls; no writer/task/embedding calls. Clinical evidence still needs independent review. The v4 model-facing interface is unchanged.

### Evidence-read recovery — protocol v5

The identity-failure check exposed a read-interface loop rather than exhaustion during productive analysis. Protocol `comparison-evidence-audit-v5` retains v4's assessment/recommendation schema and ten-call ceiling, with these read-layer changes:

- Every case index lists its actual supplied candidate IDs. The instructions show a candidate request containing `study_id` and explain that `find` searches text after selection; it cannot select a candidate.
- `serve_read_requests` handles each request independently. Successful reads and per-request failures are returned together. A malformed candidate read does not discard an earlier query result or skip later valid requests.
- Candidate errors contain valid IDs and a complete corrected request. Unknown/ambiguous IDs are not silently inferred from search strings.
- Repeated reads of the same case/section/candidate/offset reuse the recorded receipt and do not spend the read allowance again. The same data may still appear in another model request, so reuse is not a provider token-cache claim.
- Three consecutive read batches with invalid requests and no newly supplied evidence terminate with an explicit stalled-analysis error. This guard does not stop valid new reads, including successive pages. It does not claim to detect every possible unproductive behavior.
- Short query and relevant reference/positively selected candidate sections for identity failures are automatically supplied when each fits a page and the automatic-read allowance remains. Technical sections are supplied first. Total automatic reads retain the smaller-of-48,000-or-half-budget cap; large sections remain explicitly pageable. Reference labels do not become clinical evidence.

Reports record `request_failures` and `read_call_progress`: new evidence characters, successful/failed requests and reused reads per read call. This distinguishes progress from repeated context. These counters do not measure comprehension.

Offline tests cover mixed valid/invalid batches, explicit candidate error recovery information, later valid requests, duplicate reads and the repeated-invalid-request stop. Existing dataset, scoring, GEPA and analyst tests also run. No new live identity check was launched as part of this implementation.

### Synthetic analyst reasoning-effort probe

```bash
.venv/bin/python scripts/probe_analyst_reasoning.py
```

The [probe](../scripts/probe_analyst_reasoning.py) makes five direct HTTP requests to the configured analyst's compatible Gemma endpoint: omitted/default effort, then `none`, `low`, `medium`, `high`. All use the same synthetic identity/arithmetic task and output-token ceiling. No real publications or reference labels are sent. Direct requests ensure an SDK cannot silently drop an unsupported parameter. The existing analyst configuration is not modified.

Each request/response, HTTP acceptance/error, latency, usage, reported reasoning tokens and reasoning-field presence is saved under a unique `.cache/study_matcher/development_checks/analyst-reasoning-<timestamp>/`. `report.md` summarizes results; `results.json` preserves the server response. Acceptance alone does not establish that the server honors the requested level; missing thinking metadata does not prove thinking is disabled. Explicit rejection is useful evidence of incompatibility. One synthetic task is not an analyst-quality benchmark.

Use `--efforts default none low medium high --repeats 3` for repeated observations (15 calls), `--max-tokens` for output allowance, or `--dry-run` to inspect outgoing payloads without contacting the server. Thinking/template controls such as `enable_thinking` are a separate deployment-specific mechanism and are not silently substituted by this probe.

The [completed 13 October reasoning probe](analyst_reasoning_probe_2026-10-13.md) observed zero reasoning tokens for omitted/default and `none`, versus nonzero reasoning tokens and reasoning fields for `low`, `medium` and `high`. The analyst still omits this parameter. This supports testing an explicit thinking setting; it does not establish that the three enabled effort levels impose distinct budgets or improve biomedical analysis.

### Explicit analyst thinking: high

The Alessandro experiment now sets `prompt_optimization.analyst_reasoning_effort = "high"` and `analyst_max_output_tokens = 16384`. These settings affect the comparison analyst independently of the task model and reflection writer. Earlier statements about sharing the same LM object describe the pre-change implementation. Both roles still use the same configured model name by default, but now have separate instances and generation settings.

[comparison_analyst_model.py](../src/study_matcher/comparison_analyst_model.py) constructs the analyst. On the matching compatible Gemma endpoint, `CompatibleAnalystLM` uses the OpenAI SDK directly, with explicit reasoning_effort and output allowance, 180-second timeout and no automatic transport retries. This avoids LiteLLM dropping the requested effort. Other reflection providers use GEPA's LM wrapper; their reasoning support needs provider-specific verification. If effort is omitted and an existing writer LM is supplied, legacy sharing can still be used. Unsupported parameters are not silently replaced with a lower level.

The compatible adapter records per-call latency, finish reason and provider usage, including reasoning tokens when reported. Reasoning tokens are part of completion totals; do not add them to output totals again. Analyst artifacts record per-analysis usage deltas and call-level usage. Small checks also save cumulative `lm_usage.json`. A length-truncated completion raises an explicit error instead of being treated as a finished report. The output ceiling includes reasoning and the final answer; high thinking may increase latency/usage and can still exhaust it.

The next prepared check uses five new training cases (one each of false support, missed match and reference rejection, plus two successes) and the unchanged v5 evidence/assessment interface:

```bash
.venv/bin/python scripts/check_comparison_analyst.py --case-set identity --failure-cases 3 --control-cases 2 --exclude-prior-checks
```

Selection and high-effort request construction were verified offline. No live analyst request was sent during preparation. This tests operation on new cases; a model-quality comparison against default reasoning would need the same frozen cases and independent assessment of diagnoses.

### High reasoning for the comparison reflection writer — 14 October 2026

Following the controlled reflection check, the user chose to test high reflection reasoning on the full existing 1,000-case development dataset. `matcher.alessandro-hard-gepa.toml` now sets `reflection_reasoning_effort = "high"` and `reflection_max_output_tokens = 16384`, independently of the analyst's high/16,384 settings. The task model's reasoning, scoring and replay acceptance rules are unchanged.

`comparison_analyst_model.create_reflection_lm` constructs the standalone comparison writer. For the matching configured Gemma endpoint it reuses the direct SDK transport, explicitly sending effort and output allowance. `comparison_optimization.ComparisonReflection` saves per-call provider usage under `reflection_model_usage` in proposal artifacts, including reasoning tokens and finish reason. New run provenance records writer effort and output allowance. This change applies to `comparison-optimize`; it does not retrofit the historical manager optimizer.

Offline verification: 41 targeted tests passed; dataset hashes and 800 training/200 validation counts verified. The full run is prepared for terminal execution, not launched during configuration. The reserved 76 studies remain excluded. A timestamped run ID preserves previous artifacts.

```sh
.venv/bin/python matcher.py comparison-optimize \
  --config matcher.alessandro-hard-gepa.toml \
  --dataset .cache/study_matcher/comparison_optimization/datasets/alessandro-comparison-1k-withheld76-v2 \
  --seed-prompt prompts/study_matcher/comparison_seed.txt \
  --run-id "alessandro-comparison-v4-both-high-$(date +%Y%m%d-%H%M%S)" \
  --minibatch-size 32 --replay-size 32 --iterations 50 --budget 10000 --analyze-failures
```
