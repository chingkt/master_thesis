# Alessandro GEPA v7: artifact analyst off versus on

Analyzed 11 October 2026 from completed saved runs. **The analyst interface is much more reliable, but this experiment does not demonstrate better optimization from enabling it.** Analyst-off selected C6 at 82.5% accuracy / 0.740 utility; analyst-on retained its seed at 80.0% / 0.720. The small observed differences are uncertain, and a concrete analyst reasoning error propagated into a candidate prompt.

## Sources and scope

- [Analyst-off summary](../.cache/study_matcher/prompt_optimization/runs/alessandro-manager-c1-analyst-off-v7-retry1/optimization_summary.json)
- [Analyst-on summary](../.cache/study_matcher/prompt_optimization/runs/alessandro-manager-c1-analyst-on-v7-retry1/optimization_summary.json)
- [Derived metrics, paired case IDs, candidate statistics and audit findings](alessandro_analyst_on_off_v7_analysis.json)
- [Original comparison plan](gepa_analyst_v7_comparison_plan.json), [previous v6 analysis](alessandro_manager_analyst_v6_analysis.md)

Only the completed `retry1` runs are compared. The earlier incomplete run is excluded. Analysis used saved evaluator records, proposal decisions, prompt texts, analyst reports and transcripts. No new LLM, matching or embedding calls were made; runtime code and historical artifacts were not changed.

The two provenance manifests match on dataset hashes, source hashes, seed prompt, models, configuration and optimizer settings. Their only differences are run ID and `failure_analysis_enabled`. Current input/source hashes match provenance. Both used 800 training studies and the same 200 optimization-validation studies, with no study overlap. All evaluator trace files are present. All 800 training studies were evaluated in each run. Comparison-subagent calls and full-text calls were zero.

These are the existing Alessandro development splits, not a fresh external evaluation. Cochrane and held-out test studies were not evaluated. The analyst can read training reference labels for diagnosis; those must not be confused with evidence available to the matcher.

## Selected results

Utility remains +1 for a correct assignment, 0 for missed existing study, and −1 for false match, wrong existing assignment or execution failure.

| Metric | Off seed C0 | Off selected C6 | On seed and selected C0 |
|---|---:|---:|---:|
| Correct / 200 | 162 | **165** | 160 |
| Exact accuracy | 81.0% | **82.5%** | 80.0% |
| Mean utility | 0.725 | **0.740** | 0.720 |
| Existing-study correct / 100 | 71 | **76** | 70 |
| New-study correct / 100 | 91 | **89** | 90 |
| Missed existing study | 21 | 18 | 24 |
| Wrong existing assignment | 7 | 6 | 6 |
| False match on new study | 9 | 10 | 10 |
| Execution failure | 1 | 1 | 0 |

Off C6 gains five correct existing-study assignments but loses two correct new-study decisions. Its summary marks the new-study accuracy and false-match-rate no-regression checks **false**. The new-case execution failure explains why 89 correct plus ten false matches does not sum to 100. GEPA selected the highest utility; this is not an independent statistical promotion or a guarantee of class-wise non-regression.

### Paired statistical analysis

| Baseline → challenger | Failures recovered | Successes lost | Accuracy difference | 95% paired interval | Exact McNemar p |
|---|---:|---:|---:|---:|---:|
| Off seed → off C6 | 10 | 7 | +1.5 points | −2.5 to +5.5 points | 0.629 |
| On selected seed → off C6 | 11 | 6 | +2.5 points | −1.5 to +6.5 points | 0.332 |
| Off seed → identical on seed | 4 | 6 | −1.0 point | −4.0 to +2.0 points | 0.754 |

Off seed → C6 utility difference is +0.015, with 95% interval −0.050 to +0.080. On selected seed → off C6 utility difference is +0.020, interval −0.040 to +0.080.

These calculations use 20,000 paired bootstrap resamples, NumPy seed `20261011`, stratified by the 100 existing / 100 new cases. Each query corresponds to one distinct study. McNemar tests use the paired correctness disagreements. They were calculated after completion for this analysis, rather than produced by a prior `compare-runs` invocation.

**These are exploratory intervals and tests.** The same validation data selected the winners; the calculations do not adjust for that selection or multiple comparisons. One sequential on/off pair also cannot isolate analyst effects from generation and inference variability. The intervals include zero; there is no reliable improvement established here. On seed versus on winner is the same saved observation, not an independent replication, so its zero difference supplies no evidence of stability.

The identical seed changed correctness on **10/200 studies** between runs, even though configured task-model temperature is zero. Zero temperature did not deliver identical observed outcomes. This does not identify the source of variability, but it cautions against interpreting one or two additional correct cases as a prompt improvement.

## Candidate progression

Candidate numbers are local to each run. Only proposals admitted to full validation receive these numbers. “Fix/loss” compares saved validation correctness against that candidate's parent, not its minibatch.

| Arm | Candidate | Proposal | Iteration | Parent | Accuracy | Utility | Fix/loss vs parent | Analyst report |
|---|---|---:|---:|---|---:|---:|---:|---|
| Off | C0 seed | — | 0 | — | 81.0% | 0.725 | — | Disabled |
| Off | C1 | 3 | 3 | C0 | 80.0% | 0.715 | 5 / 7 | Disabled |
| Off | C2 | 13 | 14 | C0 | 80.0% | 0.705 | 4 / 6 | Disabled |
| Off | C3 | 14 | 15 | C2 | 80.5% | 0.720 | 5 / 4 | Disabled |
| Off | C4 | 18 | 19 | C3 | 80.5% | 0.720 | 6 / 6 | Disabled |
| Off | C5 | 21 | 22 | C4 | 81.5% | 0.735 | 6 / 4 | Disabled |
| Off | **C6 selected** | **43** | **46** | C5 | **82.5%** | **0.740** | **9 / 7** | Disabled |
| On | **C0 selected seed** | — | 0 | — | **80.0%** | **0.720** | — | — |
| On | C1 | 1 | 1 | C0 | 79.5% | 0.700 | 4 / 5 | Complete |
| On | C2 | 18 | 19 | C0 | 79.0% | 0.695 | 4 / 6 | Complete |
| On | C3 | 64 | 67 | C0 | 78.0% | 0.660 | 4 / 8 | Complete |
| On | C4 | 92 | 100 | C2 | 79.0% | 0.700 | 4 / 4 | Unavailable |

All four on-arm challengers scored below its seed. Off-arm progress was not monotonic, though the C2→C3→C4→C5→C6 lineage eventually exceeded its seed. No further off candidate reached validation after iteration 46.

### What the off winner changes—and actually does

Relative to the seed, C6 adds stronger requirements to search relevant routes, use depth at least ten, inspect at least three candidates before `create_new`, and inspect linked publications before treating sample-size or recruitment differences as disqualifying. These rules were generated by GEPA; this analysis did not add them.

Observed seed → C6 behavior:

- Mean search calls: **3.24 → 4.73** (about +46%).
- Mean manager steps: **7.48 → 9.00**.
- Mean inspection calls: **2.55 → 2.44**; these count calls, not unique inspected studies.
- Existing reference target disclosed: **92 → 92 / 100**; inspected: **85 → 87 / 100**.
- Automatic search-orchestration failures: **8 → 8**; candidate-inspection failures: **6 → 5**; final-decision failures: **23 → 21**.
- Mean total matcher tokens per validation case: **103,638 → 128,631** (about +24%). Latency 25.70 → 27.11 seconds is an uncontrolled sequential comparison.

More search did not broaden reference-target disclosure in aggregate. The small gain is accompanied by additional compute and new-study regressions. Automatic failure categories describe observed traces; they are not independently adjudicated causes.

Crucially, **C6 differs from C5 by just `was less than 10` → `is less than 10`**. Yet their validation correctness differs on 16 cases: nine fixes and seven regressions. The +1 point accuracy step is not convincing evidence of a substantive strategy advance. It motivates near-duplicate detection and repeat evaluation of finalists, not claims that a tense change solved the failures.

## Did the interface repairs work?

Largely yes, at the parsing/access level.

| Measure | Previous v6 analyst | v7 analyst-on |
|---|---:|---:|
| Completed reports | 47/88 (53.4%) | **89/92 (96.7%)** |
| Unavailable reports | 41 | **3** |
| Analyst LLM calls | 408 | 276 |
| Findings retained | 111 | 221 |
| Distinct cases read in detail | 61 in previous audit | 181 |

Coverage definitions changed with the improved interface; the case counts are descriptive, not a controlled test. In v7, **336 unique cases received automatic overview exposure**, while **181 had requested detailed sections**. There were 552 overview exposures and 316 detailed case exposures across reports. Repeated appearances are not independent studies. Only **17 distinct successful cases** were read in detail; 299 of 316 detailed exposures were failures. Two completed reports had no findings. Of 221 findings, **176 cited one supporting case**, and 45 cited multiple cases.

All **183 writer proposals** across both arms successfully normalized a `preserve` list to text; no writer-format rejection occurred. The old citation-string AttributeError and unknown-artifact errors did not recur in the saved analyst transcripts.

Remaining analyst failures:

- Proposal 22: final error `Expected bounded string list: preserve`.
- Proposal 40: final error `Invalid confidence or prompt_actionable`.
- Proposal 92: final error `Expected bounded string list: preserve`.

All exhausted six logical calls. The analyst has its own schema, distinct from the repaired writer `preserve` field. Across retries there were 28 call-level errors, plus 31 duplicate-section read errors and 27 exhausted-read-budget errors. These counts include recoverable errors and must not be equated to unavailable reports.

Reading is more targeted than v6, but still shallow in places: **540 successful requested reads**, including 289 `/trace`, 80 inspections, 39 query metadata and only three reference and three retrieval-audit reads. **361 requested pages had more content available; none used a nonzero continuation offset.** Other targeted sections can compensate for incomplete pages, so this is not proof that all analyses lacked necessary evidence. It does show that access to full artifacts is not the same as reading them completely.

## Why more reliable reports did not produce better prompts

### 1. A verified confusion between reference evidence and visible tool evidence

[Proposal 64 report](../.cache/study_matcher/prompt_optimization/runs/alessandro-manager-c1-analyst-on-v7-retry1/failure_analysis/064/report.json) says the manager failed to use a candidate's publication list containing both reports 2476 and 2478.

The [saved transcript](../.cache/study_matcher/prompt_optimization/runs/alessandro-manager-c1-analyst-on-v7-retry1/failure_analysis/064/transcript.json) contradicts that assertion:

- `READ_8`, privileged reference evidence, lists both publications.
- `READ_9`, the actual `get_candidate_study` response, lists **only 2476**, sets `publication_count_available: 1`, and explicitly says the incoming publication is excluded.
- 2478 is the masked incoming publication. Its membership is available to the analyst as a reference label, not as a candidate publication visible to the manager.

The manager did see aggregate characteristics including `5 6`, but the claim that its tool listed both publications is false. This is an analyst inference error, not evidence that `get_candidate_study` omitted an eligible visible publication. Removing the masking would undermine the matching task.

The analyst then recommended treating condition/sample-size differences as potential positive evidence of a shared study. This became on C3. It reduced missed-existing cases from 24 to 20, but false matches rose **10 → 15** and wrong assignments **6 → 9**; utility fell **0.720 → 0.660**. The direction is consistent with overly permissive matching, although one stochastic candidate evaluation does not prove causation.

### 2. Citation validity is not factual or causal validity

[Proposal 1](../.cache/study_matcher/prompt_optimization/runs/alessandro-manager-c1-analyst-on-v7-retry1/failure_analysis/001/report.json) suggests trial names S1/S2/BP1 may merely be background research. But the query text it read explicitly says the publication's methods obtain efficacy data from those trials. This looks like a pooled-publication/grouping question that merits adjudication, rather than a settled explanation that the manager mistook background citations for identity.

C1 also copied `S1` and `BP1` into its reusable prompt, contrary to the instruction to avoid case-specific identifiers. This is training-example specificity, not evidence of validation leakage. A citation validator establishes that the model read an artifact; it cannot establish that its conclusion follows from the artifact.

### 3. Narrow findings become broad rules

Many findings are supported by one case, successful controls receive little deep attention, and the writer repeatedly proposes “inspect three”, “search more”, or “allow discrepancies”. Those can help a particular missed match while weakening discrimination on new studies. On C2 increased mean inspection calls from 2.42 to 3.00, but target inspections only increased from 85 to 86 and accuracy fell from 80% to 79%. Call volume is not sufficient evidence of better comparison.

### 4. The selection checks are small and stochastic

| Stage | Off | On |
|---|---:|---:|
| Iterations | 100 | 100 |
| Perfect-minibatch skips | 9 | 8 |
| Proposal attempts | 91 | 92 |
| No strict minibatch improvement | 74 | 72 |
| Reached replay with nonempty pool | 17 | 19 |
| Rejected by replay | 11 | 16 |
| Passed replay | 6 | 3 |
| Accepted before replay pool existed | 0 | 1 |
| New candidates fully validated | 6 | 4 |

Eight-case minibatches plus 16-case replay reject many regressions, but cannot guarantee global preservation. On C1 was accepted at the first iteration when the replay pool was empty. Later replay protection does not stop a challenger from losing validation successes outside its sampled training cases. Validation did its job of retaining the seed in the on arm.

Both stopped at the **100-iteration cap**, including perfect skips, not the 26,000 metric-call ceiling. Off used 3,464 budgeted calls / 3,400 actual evaluator records; on used 3,144 / 3,144. Replay accounted for 536 and 608 actual records respectively. Adapter caching explains the off budget/record difference. Raising the budget alone would not extend these runs without changing the iteration cap.

## Resource use

The analyst-on stage used **276 LLM calls**, **5,602,544 input tokens** and **110,841 output tokens**. Provider-reported Gemma cost is zero. Both runs report **zero new embedding input tokens and zero incremental embedding cost**; this does not restate or erase historical cache costs.

Total task-model input/output tokens were approximately 403.10M / 2.59M off and 337.94M / 2.46M on. These totals are not a cost-efficiency comparison of fixed workloads: different candidates, validation counts and trajectories produced different numbers of matcher evaluations.

## Recommended next steps

1. **Repair analyst evidence attribution before another large analyst experiment.** Explicitly separate manager-visible tool evidence from reference-only labels. Require visibility-aware support for claims such as “the agent saw/ignored X”; verify those claims against tool responses. Use proposal 64 as a regression example. Preserve reference access for diagnosis rather than hiding useful labels entirely.
2. **Improve finding quality and inspection, not merely report completion.** Recover the remaining safe schema variations without weakening evidence checks; present compact decision/inspection/retrieval sections before large trace prefixes; include substantive successful controls. Separate observed error, possible explanation and disputed label. Review pooled-publication/grouping cases such as proposal 1 before turning them into general policy.
3. **Treat off C6 as a challenger, not a proven replacement.** Compare the frozen seed and C6 repeatedly on the same studies to estimate inference variability, then conduct a separately specified paired Alessandro evaluation on previously unexposed studies. Select that cohort and promotion rules before looking at results; keep Cochrane reserved. Include utility, exact accuracy, both class accuracies, false matches, tool use and token cost. Reused validation results alone should not trigger promotion.
4. **Reduce optimization noise before scaling iterations.** Detect near-duplicate prompt edits; use larger minibatches/replay as a planned experiment (for example 32/32), balanced across decision types and covering earlier fixes and successes. This is a tradeoff in evaluation work, not a guarantee. Repeated finalist evaluation is especially important given the one-word C5→C6 change.
5. **Retest analyst benefit with repeated matched runs after those fixes.** Freeze seed/runtime/data, repeat on/off under comparable conditions, and compare improvement from each arm's own starting evaluation. More iterations of the current analyst could amplify incorrect explanations or select noisy winners.

No implementation or promotion was performed as part of this analysis.
