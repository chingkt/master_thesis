# What GEPA receives during prompt optimization

Implementation snapshot: 11 October 2026, current v8 code. This documents how evaluation results become prompt-generation feedback, not evidence that the resulting prompts improve performance. For experimental outcomes, see the [chronological summary](gepa_and_statistics_chronological_summary_2026-10-11.md).

For the standalone comparison-first workflow added on 12 October, see [its task-specific feedback and scoring guide](comparison_only_gepa.md). The manager-oriented context below belongs to the earlier complete-matcher optimizer and is not sent to that standalone task.

## The essential distinction

There are two consumers of evaluation results:

1. **GEPA's optimization engine** uses numerical utility scores to compare proposals, maintain candidate state and select prompts using optimization-validation results.
2. **The reflection LLM (prompt writer)** receives structured training feedback, evidence and instructions to propose a revised prompt. When enabled, a separate LLM analyst first examines saved training artifacts and supplies a report.

Thus, we supply both **failure numbers and failure analysis**, not just accuracy. The analyst and writer are separate calls even when they use the same Gemma model. Their instructions and responsibilities differ.

## 1. When feedback is constructed

The usual proposal sequence is:

```text
Select a parent candidate and a training minibatch
    ↓
Evaluate the parent on that minibatch (or reuse eligible cached results)
    ↓
Build case feedback and aggregate minibatch counts
    ↓
If enabled: analyze saved training artifacts for this exact parent
    ↓
Ask the reflection LLM for a hypothesis and replacement prompt
    ↓
Check proposal format and quality
    ↓
Evaluate the proposal on the same minibatch
    ↓
Require strict minibatch utility improvement
    ↓
If enabled: freshly evaluate parent and proposal on training replay cases
    ↓
If accepted: evaluate the candidate on optimization-validation cases
    ↓
Update GEPA's candidate state; select a parent for the next iteration
```

Feedback is assembled **before the proposal is generated**, using the selected parent's behavior. The next parent need not be the candidate proposed in the preceding iteration. GEPA can return to an earlier branch, so this is not a linear sequence in which every new prompt inherits the previous proposal.

If `skip_perfect_score` is enabled and all parent minibatch scores are perfect, GEPA skips reflection for that iteration. Invalid or cosmetic proposals can also fail to progress. An iteration, a generated proposal and a fully validated candidate are therefore different units.

The integration is in [`run_prompt_optimization`, `prompt_optimization.py`](../src/study_matcher/prompt_optimization.py#L1076). The installed GEPA implementation evaluates the parent and builds the reflective dataset in [`reflective_mutation.py`](../.venv/lib/python3.12/site-packages/gepa/proposer/reflective_mutation/reflective_mutation.py#L372). That dependency link is local and may change with the Python environment or GEPA version.

## 2. Each matcher evaluation returns a score and case feedback

The evaluator calls `classify_case` with the prediction, index audit and retrieval audit, then returns:

```python
return score, side_info
```

The utility rule is:

| Outcome | Score |
|---|---:|
| Correct existing-study assignment or correct `create_new` | +1 |
| Missed existing study: incorrect `create_new` | 0 |
| False match, wrong existing-study assignment or execution failure | −1 |

Invalid prompts are also penalized. Utility is not accuracy: changing a wrong match into a missed match improves utility while remaining incorrect.

`side_info` supplies these fields to reflection:

| Information | Fields |
|---|---|
| Case outcome | `split`, `expected_decision_type`, `outcome` |
| Automatic diagnosis | `failure_cause`, `failure_subtype` |
| Evidence availability and use | `target_retrieval_rank`, `target_disclosed`, `target_inspected`, `target_compared` |
| Resource use | `search_calls`, `comparison_calls`, `latency_seconds`, `total_tokens` |
| Revision guidance | `guidance` |
| Additional evidence-mode fields | `behavior`, `failure_scope`, `evidence_excerpt` |

The numeric score is returned separately; it is not a `score` field in the current writer's per-case feedback. The writer receives the outcome and scoring objective, while the engine compares numerical scores.

The complete diagnosis, trace path, hashes and feedback are also saved in `metric_evaluations.jsonl`. Successful cases receive preservation guidance; reflection is not restricted to failures.

Sources: [classification, scoring and fields](../src/study_matcher/prompt_optimization.py#L742), [evidence attachment and persistence](../src/study_matcher/prompt_optimization.py#L787), [objective definition](../src/study_matcher/optimization_feedback.py#L14).

## 3. The writer receives minibatch failure counts

`RecordedReflection.reflect` calculates an `OBSERVED MINIBATCH BEHAVIOR` block containing:

```text
case_count
outcomes
failure_causes
uncalled_reachable_routes
insufficient_depth_routes
interpretation
```

For route counts, the code considers unsuccessful cases where the target was not disclosed. It distinguishes a reachable route never called from a called route stopped before the target's audited rank. Route counts overlap: one failed case can have several unused or shallow routes. They must not be summed as independent failures.

These are **Python-calculated observations for the current minibatch**, not LLM estimates, full-dataset rates or a reward for using more tools. The instructions explicitly avoid mandating a fixed search-route order merely to satisfy coverage.

Sources: [aggregation](../src/study_matcher/optimization_strategy.py#L102), [route/depth diagnostics](../src/study_matcher/optimization_feedback.py#L98).

## 4. Evidence mode supplies individual case details

`evidence_feedback` constructs a bounded evidence packet:

- Expected decision and reference study, actual decision, execution status/error.
- Incoming publication metadata, including title, abstract, authors and registration IDs when available.
- Up to two reference companion publications, excluding the masked incoming publication.
- Retrieval/audit evidence and observed search behavior.
- Search attempts, including arguments and diagnostics.
- Recent candidate inspections and comparison inputs/results, when those tools ran.
- Comparison dimension judgments, including support, conflict and unknown.
- An optional explicitly supplied reviewed training note.

This packet is compacted and limited by `feedback_max_chars`. Identifiers are replaced with consistent aliases within each case, and truncation is marked. It is **not an exhaustive trace**. With the comparison subagent disabled, there is no subagent output to include; manager inspection and direct decision evidence remain available.

`failure_scope` distinguishes manager, comparison, retrieval, execution, reference/data and unknown problems. For example, the writer is told that changing a manager prompt cannot repair missing indexed evidence. These classifications are automatic diagnoses, not manual adjudication or proof of causation.

Sources: [packet construction](../src/study_matcher/optimization_feedback.py#L178), [failure scope](../src/study_matcher/optimization_feedback.py#L138).

## 5. The optional artifact analyst looks beyond the minibatch

When enabled, `ArtifactFailureAnalyst.analyze` runs before prompt writing. Its snapshot filters saved evaluations to:

```text
split == train
candidate_sha256 == selected parent's exact hash
query_id belongs to the eligible training set
```

It can therefore include earlier minibatches and regression-replay observations for that parent. It does **not** automatically pool all candidates, all previous runs or all 800 training cases. Only observed training cases for that version contribute to its case counts.

For aggregate outcomes it uses the latest recorded evaluation per query. It separately reports evaluation-record counts, repeated cases and cases with variable scores, so repetitions are not counted as independent studies.

### Available evidence

The analyst has a controlled, read-only artifact interface for:

- Code-calculated counts and the index of observed cases.
- Incoming-publication and reference metadata.
- Index and retrieval audits and optional reviewed notes.
- Saved evaluations, decisions and full execution traces.
- Actual inspection/comparison responses and a manager-visible evidence ledger.
- Parent prompts, tool contract and training search-corpus metadata.

It starts with a rotating shortlist covering failure subtypes and successful controls. Compact overviews and visible evidence are supplied automatically; further reads are paginated and bounded by call/read budgets. Full access does not mean every artifact was read.

Reference membership and retrieval audits are privileged diagnostic information. They are not proof that the manager saw a publication in a candidate tool response. The analyst must distinguish `manager_visible`, `reference_only`, `mixed` and `uncertain` evidence. Structured visibility claims are checked against actual inspection responses.

### Report sent to the writer

The saved report includes code-calculated counts and, when analysis completes:

```text
findings:
  title and explanation
  supporting case IDs and evidence citations
  evidence_basis and visibility_claims
  confidence
  prompt_actionable
  suggested_change
preserve
uncertainties
```

Supporting-case counts are checked/calculated from cases rather than invented by the LLM. The report also records read coverage, call/token usage, limitations and status. An unavailable report contains no usable LLM findings; the writer can still use normal minibatch feedback. The writer is instructed to use only actionable findings to justify prompt changes.

Citation and visibility checks do not verify every clinical interpretation. Findings remain hypotheses to test by evaluation.

Sources: [snapshot filtering and counts](../src/study_matcher/optimization_analysis.py#L44), [artifact catalog](../src/study_matcher/optimization_analysis.py#L75), [analyst instructions/report schema](../src/study_matcher/optimization_analysis.py#L383), [report persistence](../src/study_matcher/optimization_analysis.py#L495).

## 6. The exact prompt-writing request

`RecordedReflection.reflect` assembles these literal sections:

```text
CONTEXT
OTHER FIXED PROMPTS
CURRENT PROMPT
OBSERVED MINIBATCH BEHAVIOR
SEPARATE TRAINING ARTIFACT ANALYSIS   [only when enabled]
TRAINING FEEDBACK
```

`CONTEXT` defines utility, actual tools and arguments, evidence requirements, limits and component responsibilities. For example, search queries are derived from the publication; `rationale` is an explanation, not arbitrary query text. In alternating optimization, the writer is told which component may change and which partner remains fixed. In manager-only mode it is told the manager must compare evidence directly.

The writer is instructed to identify a concrete failure pattern, preserve successful behavior and make one coherent behavioral change. It must return:

```json
{
  "failure_pattern": "Observed pattern supported by training evidence",
  "proposed_change": "One behavioral change",
  "expected_effect": "Why the change could help",
  "regression_risk": "What might become worse",
  "preserve": "Successful behavior to retain",
  "prompt": "The complete replacement prompt"
}
```

This is a schema illustration, not an actual proposal. Only the replacement prompt is deployed to the matcher. The hypothesis and analyst report remain optimization artifacts.

Format and quality checks reject unusable responses, unchanged/cosmetic revisions, repeated proposals with the same fixed partner, certain copied identifiers and invalid decision names. These checks do not establish that a proposed behavioral change is beneficial.

Sources: [request assembly](../src/study_matcher/optimization_strategy.py#L115), [tool context](../src/study_matcher/optimization_feedback.py#L34), [quality checks](../src/study_matcher/optimization_strategy.py#L37).

## 7. What is not automatically supplied

| Material | Current treatment |
|---|---|
| Validation/test case feedback | Rejected as reflection input. Validation scores still influence GEPA selection. |
| Chat discussions or supervisor Markdown reports | Not automatically read. |
| Manual failure analysis | Only explicitly configured, reviewed, eligible training notes are incorporated. |
| Every previous proposal and its rationale | No automatic complete history in the writer request. |
| All candidates' accumulated failures | Analyst snapshot is restricted to the selected parent's exact hash. |
| Paired confidence intervals or McNemar tests | Not part of the prompt-writing objective or acceptance gate. Used for separate version analysis. |

Reviewed notes are validated for training membership, review status and label status. They do not change reference labels or scores. Uncertain/disputed notes must not justify general matching rules.

Validation exclusion from reflection does **not** make optimization-validation an independent test: it is repeatedly used to select candidates. Gains on that set remain selection results.

Sources: [split guard](../src/study_matcher/optimization_strategy.py#L75), [reviewed-note loader](../src/study_matcher/optimization_feedback.py#L117).

## 8. Replay is an acceptance check, not another failure-summary prompt

After strict minibatch improvement, enabled replay freshly evaluates parent and challenger on additional training cases. It prioritizes earlier fixes and successes and fills remaining slots with other training controls, balancing classes where possible. The current minibatch and validation/test cases are excluded.

Current v8 behavior includes replay for the first proposal even when historical fixes/successes are empty. Acceptance requires nondecreasing aggregate replay utility and no more than the configured number of correct-to-wrong regressions. Replay calls count against the metric budget. Saved replay evaluations can later become analyst evidence when their candidate hash matches the selected parent.

Replay protects a sample of behavior; it is neither exhaustive regression protection nor a statistical significance test. Model variability can affect its decisions.

Source: [`TrainingRegressionAcceptance`](../src/study_matcher/optimization_strategy.py#L200).

## 9. Real example: v8 proposal 001

Run: `alessandro-manager-analyst-v8-20261011-171318`.

The saved writer request contains these minibatch counts:

| Measure | Count |
|---|---:|
| Cases | 32 |
| Correct | 24 |
| False matches | 5 |
| Missed existing studies | 3 |
| Final-decision failures | 6 |
| Retrieval failures | 1 |
| Search-orchestration failures | 1 |

It also identifies uncalled condition/outcome routes and insufficient depth in semantic, intervention and participant routes. Those route counts overlap. At this first proposal, the analyst also had 32 observed cases for the parent, rather than the entire eligible set of 800.

The analyst report completed. Its single finding was marked `prompt_actionable: false`; successful report generation does not guarantee a usable prompt-change recommendation.

Inspect the actual artifacts:

- [Exact writer request and response: `proposals/001.json`](../.cache/study_matcher/prompt_optimization/runs/alessandro-manager-analyst-v8-20261011-171318/proposals/001.json). Read `reflection_input` to see everything sent to the writer.
- [Analyst counts, findings and coverage: `failure_analysis/001/report.json`](../.cache/study_matcher/prompt_optimization/runs/alessandro-manager-analyst-v8-20261011-171318/failure_analysis/001/report.json).

These are local run artifacts and may not be present in another checkout. The example is a recorded proposal input, not a final performance claim.

## 10. Configuration and audit trail

| Setting | Purpose | Code default |
|---|---|---:|
| `feedback_mode` | Summary versus bounded case evidence | `"evidence"` |
| `feedback_max_chars` | Evidence excerpt limit per case | 12,000 |
| `reviewed_feedback_path` | Explicit reviewed training notes | None |
| `failure_analysis_enabled` | Separate artifact analyst | false |
| `failure_analysis_max_calls` | Analyst call allowance per proposal | 6 |
| `failure_analysis_max_read_chars` | Analyst reading allowance | 100,000 |
| `failure_analysis_page_chars` | Per-read page limit | 16,000 |
| `regression_replay_size` | Additional paired training controls | 0 |
| `regression_max_regressions` | Allowed correct-to-wrong replay changes | 0 |

These are defaults, not a claim about every run. Config files and CLI overrides determine effective settings. The v8 experiment enables the analyst and uses 32-case minibatches and 32-case replay. Consult its `provenance_manifest.json` for recorded settings and source hashes. See [configuration definitions](../src/study_matcher/config.py#L165) and [v8 setup](gepa_v8_improvements.md).

Within each run directory, the main audit files are:

| Artifact | What it establishes |
|---|---|
| `reflection_context.json` | Objective, tool contract and limits |
| `metric_evaluations.jsonl` and referenced traces | Actual evaluations, diagnoses and feedback |
| `proposals/NNN.json` | Exact writer input, raw response, hypothesis and quality checks |
| `failure_analysis/NNN/report.json` | Analyst report, counts, evidence coverage and limitations |
| `proposal_hypotheses.jsonl` | Compact proposal history |
| `proposal_decisions.jsonl` | Minibatch/replay acceptance and regressions |
| `provenance_manifest.json` | Effective settings and source/input hashes |
| `optimization_summary.json` | Completed-run selection results; not an independent test |

## Historical scope

The v3 run that selected C8 used bounded case evidence and hypothesis recording, with a fixed comparison prompt and replay disabled. It did **not** have the separate artifact-reading analyst described here. Later runs added aggregate behavior feedback, analyst access and the v8 visibility/quality checks. Use a run's saved `reflection_input` and source hashes to establish what that historical run actually received, rather than assuming current code describes past experiments.
