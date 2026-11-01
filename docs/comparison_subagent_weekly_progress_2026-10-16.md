# Comparison subagent: development chronology, 12–16 October 2026

Written 16 October 2026 from saved experiment reports and artifacts. Monday refers to **12 October 2026**. Dates below distinguish run launch from subsequent analysis; they are not reconstructed Git commit dates. No new model evaluations were performed for this summary.

Follow-up: the [reserved 76-study benchmark was prepared on 16 October](reserved_comparison_benchmark_2026-10-16.md), after this chronology was written. All 76 final-call packets pass structural checks; clinical review and model evaluation remain pending. References below to an unprepared benchmark describe its status during the earlier runs.

## Result at the end of the week

We froze **v4 C1**, selected from proposal 005. Within that run, valid decision accuracy increased from **79% to 84%**, and mean utility from **0.600 to 0.725** on the same 200 development-validation cases. The main gains were output reliability and correctly rejecting unmatched candidates; true-match recall did not improve. The analyst also became substantially more reliable: completed reports increased from **24/50 to 50/50**, and reports with actionable findings from **1/50 to 46/50**.

These are two separate achievements: a more usable analysis pipeline and one selected comparison prompt with a better observed score. We have not established that high reasoning caused the improvement, that clinical diagnoses are consistently correct, or that the complete matcher/generalization performance improved. The subsequent main-agent run is incomplete because of connection problems.

## Dataset and evaluation contract

The comparison experiment isolates a component: given an incoming publication and **five candidate studies with publication evidence**, select the matching study or return no match. It does not test whether the main agent retrieves those candidates.

- **1,000 Alessandro cases:** 800 training and 200 development-validation; each split is balanced between target-present and no-matching-candidate cases.
- The dataset was constructed from the existing development cases and retrieved distractors, **not by extracting only historical comparison-tool failures**. Reference candidates were inserted where needed to construct target-present packets, so component accuracy is not end-to-end retrieval accuracy.
- **76 historical comparison-failure studies** and their 94 associated publications were excluded from query/candidate evidence. Replacement queries preserved split and class balance. The resulting development set contains **199 historical sweep failures and 801 successes**; these describe earlier matcher outcomes, not the new standalone comparison outcomes.
- The reserved 76 studies have not yet been evaluated as a prepared, adjudicated comparison benchmark. They are a selected difficult subset, not a representative generalization test.
- Alessandro remains development data. Cochrane remains reserved for the eventual external generalization stage.

GEPA evaluates a proposed prompt against its parent on a **32-case training minibatch**. A strict utility improvement proceeds to **32-case replay**, requiring no newly incorrect decisions, and then to the **200-case development-validation set**. Runs allow 50 proposals and a 10,000 metric-call budget. Replay reduces sampled regressions; it cannot guarantee no regressions elsewhere.

Valid decision accuracy requires both the correct decision and valid evidence/output. Exact selection accuracy measures the chosen ID/null separately. Utility rewards valid correct decisions with +1, assigns 0 to a missed match through abstention, and penalizes false support, invalid output and other defined errors with −1. The scoring contract was retained while we changed the analyst and reflection setup. Standalone comparison optimization makes no embedding calls.

Dataset and implementation details: [comparison-only GEPA guide](comparison_only_gepa.md).

## Monday, 12 October: analyst-on versus analyst-off baseline

We launched two runs using the same frozen dataset, with the separate failure analyst enabled in one and disabled in the other. Both completed 50 proposals and observed all 800 training cases; results were reviewed on Tuesday.

| Run | Seed valid accuracy | Selected valid accuracy | Selected utility | Promoted proposals |
|---|---:|---:|---:|---:|
| v2 analyst off | 83% | 83% | 0.685 | 0 |
| v2 analyst on | 81% | 83% | 0.685 | 1 |

The on-run's C1 clarified terminology versus protocol conflicts. Its expected improvement in positive-match identification did not materialize: recall fell from 83% to 81%, while no-match specificity and output validity increased.

The analyst was a bottleneck: **24 complete reports, 26 unavailable, 232 calls, and only one actionable finding** across 50 analyses. The winning proposal's analyst report contained no actionable finding, so its gain cannot be credited to the separate analyst.

Paired analysis of the on-run found **15 fixes and 11 regressions**, a +2 percentage-point accuracy difference with a 95% bootstrap interval of **−3 to +7 points**, McNemar p=0.557. The identical seed scored 83% and 81% in separate runs, with **20 case-level correctness flips**. This exposed meaningful inference/output variability before any prompt change.

Sources: [v2 results and paired statistics](comparison_gepa_v2_results_2026-10-13.md), including links to both run directories.

## Tuesday, 13 October: repair the analyst before another full run

### 1. Give the analyst exact technical facts and verify evidence coverage

Inspection of saved exchanges showed the analyst could misdiagnose a cross-candidate citation error as a schema problem. We added the actual output schema, scoring-error definitions and Python-computed citation ownership diagnostics. Recorded errors take precedence over speculative explanations.

We distinguished **technical findings** from **study-identity findings**. Technical findings require complete outputs, errors and diagnostics; identity findings require the complete available query and relevant candidate evidence. Read coverage tracks supplied character ranges and missing pages. Unsupported recommendations are retained for audit but withheld from the reflection writer. Access to evidence is checked; comprehension and clinical truth are not automatically established.

The investigation allowance increased from six calls/100,000 characters to **ten calls/150,000 characters**, retaining 16,000-character pages. We then learned that a larger cap alone did not resolve interface problems.

### 2. Automatically supply small evidence sections and simplify the report

We automatically supplied complete small output/error/diagnostic sections. The model-facing report was simplified to **one assessment per selected case plus one combined recommendation**, with a successful control comparison, uncertainty and an explicit no-change option. Python attaches receipts and deterministic facts instead of requiring the model to copy them correctly.

On the **same six saved training cases**, the simplified interface reduced calls from **3 to 1** and total reported tokens from **70,957 to 22,119 (−68.8%)**. Investigation completeness changed from no to yes, and actionable findings from zero to one. This is a small operational comparison, not evidence of general clinical improvement.

### 3. Fix evidence-read loops while keeping the simpler interface

A broader identity check exhausted ten calls because candidate reads omitted the required candidate ID. A malformed request also prevented other valid reads in the batch from reaching the model. We:

- Listed valid candidate IDs and supplied correct read examples.
- Returned successes and errors independently for each request.
- Reused duplicate read receipts without charging the evidence allowance again.
- Stopped repeated invalid batches that supplied no new evidence.
- Automatically supplied short query/relevant-candidate sections where possible, while keeping large evidence explicitly pageable.

The next five-case check completed in **four calls with zero request errors** and one actionable finding. It used different cases, so it is not a controlled before/after estimate. Some clinical recommendations still overgeneralized subset/follow-up relationships or misread sample sizes. A completed report is not necessarily a correct diagnosis.

### 4. Explicitly enable and measure analyst reasoning

A small reasoning probe found zero reported reasoning tokens for default/none and nonzero reasoning tokens for low/medium/high. This supported testing an explicit setting; it did not prove distinct effort budgets or biomedical benefit.

We configured the analyst with **high reasoning and a 16,384-token output allowance**, using a direct compatible API adapter so the parameter would not be silently dropped. Per-call usage now records input, completion and available reasoning-token metadata. The task model and reflection writer were not changed at this step.

Sources: [small-check chronology and exact exchanges](comparison_analyst_small_check_2026-10-13.md), [protocol and implementation history](comparison_only_gepa.md), [model adapter](../src/study_matcher/comparison_analyst_model.py).

## Tuesday evening–Wednesday, 13–14 October: v3 full run

The v3 run used the repaired analyst interface with high analyst reasoning, while reflection retained its prior setting.

- **50/50 analyst reports completed; 47/50 supplied actionable findings; 90 analyst calls.** This was a substantial operational improvement over v2's 24 complete reports and 232 calls.
- **27 proposals improved their minibatch, but all 27 failed replay.** No challenger reached full validation; the selected prompt remained the seed.
- Replay recorded 70 regression events across proposals: **41 invalid outputs, 14 execution failures, eight missed matches, five reference rejections and two false-support events**. These are events, not unique studies.
- The seed scored **78.5% valid accuracy and 0.600 utility**. Because this was measured before analyst-driven changes, the lower seed score cannot be attributed to the analyst harming the prompt.

This showed that more reliable analysis did not automatically produce a promotable prompt. Output reliability and the strict zero-regression replay gate remained major constraints. We retained replay; we did not retroactively relax the gate to promote rejected proposals.

Source: [v3 analysis](comparison_gepa_v3_results_2026-10-14.md).

## Wednesday, 14 October: test reflection reasoning, then launch v4

We compared default and high reflection on **three identical saved training-only reflection inputs**, holding analyst feedback fixed. Six reflection calls generated six prompts; each block evaluated seed/default/high on 16 fixed training cases: **144 task evaluations**, covering 47 distinct studies across the blocks.

Default prompts achieved **35/48 valid correct decisions and 0.5625 utility**; high achieved **36/48 and 0.5000**. High improved two blocks but lost on the third, including invalid citations and overgeneralized advice about projects containing trials. It used **9,712 completion tokens versus 2,178**, and approximately 141 versus 64 seconds of reflection latency.

The small check did **not** establish high reflection as superior. We nevertheless chose to test it on the full development dataset. Both analyst and writer were set independently to **high reasoning/16,384 output tokens**, with unchanged task settings, scoring, dataset and replay rules. Writer usage was saved per proposal. The v4 run launched Wednesday evening.

Source: [controlled reflection check](comparison_reflection_reasoning_check.md).

## Thursday, 15 October: v4 selects C1; freeze the result

Proposal **005** became **C1** and remained best. Candidate names are local to each run: this C1 is different from v2 C1 and from older manager candidates such as C8.

The prompt change was narrow: **a candidate cannot be selected or included among compatible studies if any of its dimension assessments is marked conflict**. The earlier evidence-comparison instructions stayed intact. Proposal 005's analyst recommendation explicitly suggested this consistency rule, and the writer adopted it. Here we can trace a concrete analyst recommendation into the winning prompt, although that does not establish universal clinical correctness.

The proposal improved minibatch utility sum **17→23** and replay **24→28**, with zero replay regressions. Out of 50 proposals, 13 entered replay and only this one passed. All 800 training cases were observed. The run stopped at the proposal ceiling, not the metric-call budget.

| Development-validation metric | Seed | v4 C1 | Difference |
|---|---:|---:|---:|
| Valid correct decisions | 158/200 (79%) | 168/200 (84%) | +10 cases / +5 pp |
| Exact selection accuracy | 85.5% | 86.5% | +1 pp |
| Mean utility | 0.600 | 0.725 | +0.125 |
| Target-present recall | 82% | 81% | −1 pp |
| No-match specificity | 76% | 87% | +11 pp |
| False-support rate | 4.5% | 4.0% | −0.5 pp |
| Valid-output rate | 88% | 94.5% | +6.5 pp |
| Invalid outputs | 14 | 5 | −9 |
| Execution failures | 10 | 6 | −4 |

There were **19 fixes and nine regressions** on aligned cases. Sixteen fixes were previously invalid outputs or execution failures. Therefore, the main demonstrated gain is valid decision/output reliability and no-match specificity, rather than stronger recovery of true matching studies. Execution variability remains a plausible contributor.

The analyst completed **50/50 reports**, with **46 actionable reports and 92 calls**. Analyst plus reflection usage was **8,435,700 input + 648,605 completion = 9,084,305 tokens**, excluding task evaluations. Reasoning tokens are already included in completion tokens. Historical v2 analyst/reflection usage was only retrospectively estimated; these v4 counts are provider reported.

We froze the exact selected prompt at [comparison_v4_c1.txt](../prompts/study_matcher/frozen/comparison_v4_c1.txt), with [provenance](../prompts/study_matcher/frozen/comparison_v4_c1.json). Its status remains **experimental, not independently validated**.

Sources: [v4 results and winning artifacts](comparison_gepa_v4_results_2026-10-15.md).

## Statistical interpretation

We compare the same study cases under two prompts, preserving the pairing rather than treating the two accuracies as independent samples. Fixes and regressions show which cases change. A paired bootstrap resamples aligned cases to estimate uncertainty in the performance difference; McNemar's test examines the imbalance between fixes and regressions.

For v4, 20,000 bootstrap resamples stratified by target presence gave:

- **Accuracy:** +5 percentage points, 95% interval **0 to +10 points**.
- **Utility:** +0.125, 95% interval **+0.025 to +0.225**.
- **McNemar:** 19 fixes versus nine regressions, exact two-sided **p=0.0872**.

These are exploratory calculations on the same 200 cases used for prompt selection. They do not correct for repeated selection, and the accuracy result does not meet a conventional p<0.05 threshold. The utility interval excluding zero does not establish independent generalization. Different runs also follow different stochastic search paths, so v3 versus v4 cannot isolate the effect of high reflection reasoning.

Saved calculation: [v4 paired statistics](comparison_gepa_v4_paired_statistics_2026-10-15.json). No meaningful seed-versus-selected test exists for v3 because the selected prompt was the unchanged seed and the same observations were reused.

## Thursday–Friday, 15–16 October: hand off to main-agent optimization

We prepared main-agent optimization with **comparison C1 frozen** so subsequent prompt changes target the manager. The main analyst and reflection were aligned to explicit high reasoning with separate usage tracking; a small analyst check exposed and fixed an API message-format problem before the full run.

The full main-agent run and its checkpoint continuation encountered connection/time-out problems. They do **not** establish any additional comparison or complete-matcher improvement. Frozen comparison C1 remains the completed component result.

Source: [main-agent handoff, checks and resume details](main_agent_gepa_frozen_comparison_2026-10-15.md).

## What we learned and what remains

1. **Keep the simpler analyst interface and deterministic diagnostics.** The measured improvement in report completion is substantial. These changes remain useful if the analyst model changes later.
2. **Treat high reasoning as an experiment setting, not a proven cause.** It generated measurable reasoning usage but still produced unsupported clinical generalizations.
3. **Keep the distinction between correct selection and valid usable output.** Most v4 fixes concern output/execution reliability; a single aggregate accuracy obscures that mechanism.
4. **Check the conflict veto's regressions.** An erroneous conflict assessment can now disqualify a true match. Sample-size, phase or outcome differences do not always establish separate study identity.
5. **Measure repeatability with frozen seed/C1 on identical packets**, then use fresh, uninspected Alessandro cases for stronger performance evidence. Review the reserved 76 cases separately as a difficult regression benchmark, including whether the supplied evidence supports the reference label.
6. **Complete the main-agent experiment once the connection is stable**, and evaluate the complete matcher with paired metrics. Component results cannot establish improved retrieval or end-to-end matching. Preserve Cochrane for the final generalization study.

## Source-code pointers

| Responsibility | Source |
|---|---|
| Dataset construction and comparison packets | [comparison_dataset.py](../src/study_matcher/comparison_dataset.py) |
| Standalone optimization, evaluation and reflection integration | [comparison_optimization.py](../src/study_matcher/comparison_optimization.py) |
| Analyst prompt, evidence reads, diagnostics and filtered feedback | [comparison_feedback.py](../src/study_matcher/comparison_feedback.py) |
| Explicit analyst/writer reasoning and usage capture | [comparison_analyst_model.py](../src/study_matcher/comparison_analyst_model.py) |
| Training-only analyst check | [check_comparison_analyst.py](../scripts/check_comparison_analyst.py) |
| Controlled reflection check | [check_comparison_reflection.py](../scripts/check_comparison_reflection.py) |

The linked experiment reports preserve exact run/artifact paths. This document summarizes their chronology rather than claiming an independently controlled causal chain from each code change to the final score.
