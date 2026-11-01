# Comparison-only GEPA v2: completed analyst ablation

Analyzed 13 October 2026 from saved run artifacts. No fresh model evaluations or embedding calls were made for this analysis.

## Conclusion

Analyst-off retained the seed. Analyst-on selected one new candidate, C1, but there is no convincing evidence of improvement or analyst benefit yet. Both final selections scored 83% valid decision accuracy and 0.685 utility. The two independent evaluations of the identical seed differed by two percentage points, matching the apparent gain within the analyst-on run.

## Experiment and results

Both runs used the same frozen Alessandro 1,000-study comparison dataset: 800 training and 200 optimization-validation packets, with 50/50 target-present/no-match classes. Each packet contains five candidates. The 76 historical comparison-failure studies were excluded from both query and candidate evidence. They were not evaluated in these runs.

| Measure | Off: seed = selected | On: seed | On: selected C1 |
|---|---:|---:|---:|
| Valid correct decisions | 166/200 (83%) | 162/200 (81%) | 166/200 (83%) |
| Exact ID/null selection accuracy | 87.5% | 88% | 87.5% |
| Mean utility | 0.685 | 0.645 | 0.685 |
| Target-present recall | 81% | 83% | 81% |
| No-match specificity | 85% | 79% | 85% |
| False-support rate | 5.5% | 5% | 4.5% |
| Output validity | 93.5% | 91.5% | 93.5% |
| Invalid output cases | 10 | 14 | 11 |
| Execution failures | 3 | 3 | 2 |

Exact selection ignores some additional validity/consistency requirements. This explains why it exceeds valid decision accuracy. False-support flags and mutually exclusive outcome categories need not have identical counts.

Both runs reached 50 proposals and covered all 800 training examples. Neither exhausted its 10,000 metric-call ceiling. Off recorded 3,624 evaluator executions and 4,552 engine metric calls; on recorded 4,273 and 4,752 respectively. Engine accounting and physical evaluator records differ with caching; neither number is the total number of HTTP requests, which also includes retries and reflection/analysis.

## Proposal acceptance and replay

| Stage | Analyst off | Analyst on |
|---|---:|---:|
| Writer proposals | 50 | 50 |
| Prompt-quality/response rejection | 4 | 2 |
| No strict minibatch improvement | 32 | 32 |
| Minibatch improvements proceeding to replay | 18 | 18 |
| Rejected by replay | 18 | 17 |
| Passed replay and full validation | 0 | 1 |
| Candidates including seed | 1 | 2 |

Quality rejections are included in the proposal totals, not additional attempts. Of the 36 replay evaluations, 19 had nondecreasing utility, but only one had zero newly incorrect decisions and passed. Thus 18 proposals with nondecreasing replay utility were still blocked by the zero-regression rule. These fresh calls can contain both real prompt regressions and inference variability; the audit does not identify their respective shares.

The selected proposal is `proposals/005.json`, recorded at GEPA iteration 4 in the acceptance artifact. Proposal numbering and engine iteration numbering differ. Its minibatch utility sum improved 17 → 21; replay improved 28 → 30 with no newly incorrect cases. Subsequent validation nevertheless had 11 regressions relative to its own seed, showing that replay protects only the sampled controls.

## What C1 changed, and whether the intended fix happened

C1 emphasizes distinguishing terminological variation from fundamental protocol conflicts. It instructs the model not to reject a match merely because one intervention has a specific name and the other a broader category. It also adds the explicit warning that additional interventions alone do not establish a multi-arm relationship.

Its intended mechanism was improved positive-match recall and fewer incorrect conflict judgments. The aggregate evidence did not support that expectation: target-present recall fell from 83% to 81%, and reference-candidate rejection rose from 6 to 7. No-match specificity increased from 79% to 85%, while invalid-output cases fell from 14 to 11. Thus the measured gain was not the positive-match improvement the proposal predicted.

The prompt includes the concrete example “SESAME-inspired training” versus “Cognitive Remediation.” This is a case-derived illustration retained despite the identifier guard. It is not proof of memorization, but the current guard detects identifier patterns rather than all case-specific clinical wording. The wording that a specific intervention category can be treated as support also needs clinical scrutiny: hierarchical terminology alone does not establish shared study identity.

## Analyst reliability and actual contribution

Across 50 analyses, 24 completed and 26 were unavailable. They used 232 analyst LLM calls in total. Completed reports contained ten findings, only one marked actionable and eligible for forwarding.

Final error categories for the 26 unavailable reports:

- 13 lacked required input plus output/error receipts for actionable findings.
- Nine did not provide the required explanation/suggested-change fields in valid form.
- Two lacked supporting input/output/error receipts.
- One requested an unsupported section.
- One requested a candidate ID outside the supplied packet.

The winning proposal's analyst report completed with **zero findings, zero requested evidence characters and empty preservation/uncertainty lists**, after three LLM calls. Its counts covered 184 observed parent-prompt training cases. The writer still received ordinary minibatch evidence and counts, as designed. Consequently, this winning revision cannot be credited to an actionable analyst diagnosis. Empty completed reports are not evidence of a successful failure investigation.

## Paired statistical analysis

Calculated retrospectively from the saved 200-case validation outputs: 20,000 class-stratified paired bootstrap resamples, study as the unit, NumPy RNG seed 20261013, percentile intervals; exact two-sided McNemar for valid decisions. These are exploratory, unadjusted selection-set analyses, not independent confirmatory tests.

- **On seed → C1:** 15 fixes, 11 regressions; valid accuracy +2 percentage points, 95% interval **−3 to +7 points**; utility +0.040, interval **−0.060 to +0.140**; McNemar **p = 0.557**.
- **Identical seed, off → on:** eight fixes and 12 regressions; 20 case-level correctness flips despite unchanged prompt and packets. Valid accuracy 83% → 81%.
- **Off selected → on selected:** 13 fixes, 13 regressions; zero net accuracy/utility improvement; valid accuracy difference interval **−5 to +5 points**, McNemar **p = 1.0**.

These results do not establish that prompts are equivalent; the evidence is too imprecise to establish an improvement. Candidate selection on these same cases adds optimism not removed by an ordinary paired interval.

The paired results and changed-case records are saved in [comparison_gepa_v2_results_2026-10-13.json](comparison_gepa_v2_results_2026-10-13.json).

## Remaining bottlenecks and recommended order

1. **Audit citation errors first.** Every invalid-output error in the saved validation rows was `citation_outside_candidate_evidence`: ten for off seed, 14 for on seed and 11 for C1. Inspect the actual cited IDs against each candidate before deciding whether to change task instructions, citation handling or validation. Do not silently relax a meaningful check.
2. **Repair analyst report reliability before another analyst ablation.** The structured report/read protocol is a demonstrated bottleneck. Improve schema adherence and receipt handling while preserving evidence restrictions, then verify it on a small training-only sample. Do not equate a completed empty report with useful analysis.
3. **Measure repeatability before changing replay thresholds or increasing iterations.** Fresh repeated paired seed/C1 evaluation can estimate stability on the reused validation set. The current zero-regression gate is restrictive, but more permissive acceptance without measuring noise could admit harmful revisions.
4. **Construct and review the reserved 76-case historical comparison replay benchmark.** Use actual historical tool inputs and verify eligibility/expected answer, including whether the reference candidate was supplied. Keep multiple calls from the same study grouped. This is a previously inspected regression benchmark, not untouched generalization data.
5. Promote only after an appropriate frozen evaluation, followed by a controlled end-to-end matcher comparison. Component scores cannot establish retrieval or complete-matcher improvement. Keep the current seed as the operational baseline meanwhile.

## Artifact pointers

- [Analyst-off run](../.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v2-analyst-off-20261012-210537/optimization_summary.json)
- [Analyst-on run](../.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v2-analyst-on-20261012-210537/optimization_summary.json)
- [Selected C1 prompt](../.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v2-analyst-on-20261012-210537/best_prompt.txt)
- [Winning proposal and exact writer feedback](../.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v2-analyst-on-20261012-210537/proposals/005.json)
- [Winning proposal's analyst record](../.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v2-analyst-on-20261012-210537/analysis/005.json)
- [Implementation, prompts, feedback and commands](comparison_only_gepa.md)

## Estimated analyst/reflection token cost

Provider-reported analyst/reflection usage was not persisted by this pipeline. GEPA's `LM` accumulates usage in memory, but the comparison run exports neither those counters nor stage-level usage. Task-model token totals in the optimization summary are a different quantity.

A retrospective count of exact saved requests/responses gives the following **rough estimates at four characters per token**, including the full repeated conversation in every analyst request:

| Arm / stage | Calls | Estimated input tokens | Estimated visible output tokens |
|---|---:|---:|---:|
| Off / reflection | 50 | 3,648,840 | 53,967 |
| On / reflection | 50 | 3,664,953 | 54,602 |
| On / analyst | 232 | 3,440,731 | 55,092 |
| On / total | 282 | 7,105,684 | 109,694 |
| Both runs / total | 332 | 10,754,524 | 163,661 |

At illustrative rates of $3 per million input tokens and $15 per million output tokens, that is about **$11.76 for off, $22.96 for on, $34.72 combined**. These are hypothetical rates, not a quote for a named provider. They exclude task-model inference and embeddings. Changing only reflection configuration would leave task inference on Gemma; both the writer and analyst use the reflection model.

Three to five characters/token would put the on arm around 5.68–9.47 million input tokens and 87,755–146,260 visible output tokens, or approximately $18–31 at those illustrative rates. This is sensitivity to a heuristic, not a confidence interval or guaranteed bound. The local tokenizers could not load their uncached vocabulary without network access, so no model-specific tokenizer count is claimed. Hidden reasoning tokens, provider retries, chat framing and caching discounts are not included. A different model also changes response lengths, analysis behavior and proposal acceptance, so this estimates replaying a similar workload, not a fixed future bill.

Reflection requests average roughly 73,000 input tokens by this heuristic; the largest is about 76,000. Analyst requests average roughly 14,800. Per-request context capacity and actual tokenizer counts should be checked before choosing a model. The multi-case evidence repeated in writer requests is the main cost even with analyst off.

Before a paid run, persist provider usage per stage/call, including cached/reasoning tokens where exposed, and enforce a spending limit. Current GEPA metric budgets limit task evaluations, not analyst/reflection dollar spend. No model/configuration change was made during this estimate.

Raw character counts and assumptions: [token estimate JSON](comparison_gepa_v2_token_estimate_2026-10-13.json).

A [complete proposal-19 analyst/reflection example](comparison_gepa_example_019/README.md) preserves every saved model exchange and audits evidence coverage. It shows an actionable finding misdiagnosing a recorded cross-candidate citation error as a possible schema/enum problem.
