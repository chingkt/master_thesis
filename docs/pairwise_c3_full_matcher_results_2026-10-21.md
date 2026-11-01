# Pairwise C3: full-matcher comparison

Analysed 21 October 2026.

## Conclusion

C3 substantially repairs some mined failures, but does **not establish a reliable overall full-matcher improvement**. Accuracy increased from **1,702/2,000 (85.1%) to 1,712/2,000 (85.6%)**, with **70 fixes and 60 regressions**. The 95% paired bootstrap interval for the difference is **−0.6 to +1.6 percentage points**; exact McNemar p = **0.4300**.

C3 trades fewer missed existing studies for more false matches and wrong study assignments. Improvements are concentrated in development queries whose evidence contributed to optimization. Do not promote it as a generally superior replacement on this evidence.

## Fairness and provenance

Baseline: `alessandro-pairwise-v3-seed-recheck`.

Challenger: `alessandro-pairwise-v3-c3-sweep2000`.

Both completed all 2,000 query records. Saved provenance manifests are identical for configuration hash, source hashes, input hashes, model settings, retrieval, collection and execution settings. The manager prompt is identical. Only run ID and comparison-subagent prompt differ. This fresh baseline avoids mixing C3 with the older implementation used by the historical 84.2% sweep.

The manager uses the pairwise manager seed in both runs. The comparison subagent is either the pairwise verifier seed or v3 C3, hash `b9851403d0c76424d968fb544cb9c6d8c117c4c0bcf73785c0019f65c106feba`. These are stochastic model executions, not repeated deterministic measurements; one paired run cannot isolate every individual changed decision as caused solely by prompt text.

## Final decisions

| Metric | Seed | C3 |
|---|---:|---:|
| Exact final accuracy | 85.1% | 85.6% |
| Correct final decisions | 1,702 | 1,712 |
| Established weighted decision utility | **0.817** | 0.797 |
| Existing-study accuracy (1,000 queries) | 73.6% | 78.3% |
| New-study accuracy (1,000 queries) | 96.6% | 92.9% |
| Missed existing study outcomes | 230 | 170 |
| False matches on new-study queries | 32 | 61 |
| Wrong existing-study assignments | 30 | 43 |
| Execution failures | 6 | 14 |
| Existing-match precision | 92.0% | 87.3% |

Outcome rows are mutually exclusive. The metric evaluator's false-positive count (64 versus 114) has a broader definition than the `false_match` outcome category, so these should not be interchanged. Use mutually exclusive outcomes for the error breakdown above.

There were 1,642 cases correct in both runs, 70 fixes, 60 regressions, and 228 cases wrong in both. Of the regressions, 31 became false matches, 16 missed matches, 10 execution failures and three wrong assignments. Of the fixes, 62 were formerly missed existing studies, two false matches, three wrong assignments and three execution failures.

With the established full-matcher scoring rule (+1 correct, 0 missed existing, −1 false match/wrong assignment/execution failure), utility **declined from 0.817 to 0.797**. The slightly higher accuracy therefore does not constitute an improvement on this weighted objective.

## Where the gains occurred

| Query group | Cases | Seed correct | C3 correct | Fixes | Regressions | Difference |
| All sweep queries | 2000 | 1702 | 1712 | 70 | 60 | +0.5 pp |
| Optimization-source queries | 1000 | 856 | 874 | 46 | 28 | +1.8 pp |
| Other sweep queries | 1000 | 846 | 838 | 24 | 32 | -0.8 pp |
| Mined comparison-failure queries | 166 | 31 | 66 | 41 | 6 | +21.1 pp |

The mined-166 row is a subset of the optimization-source group, not an additional group. The remaining 834 successful optimization controls declined from **825 to 808 correct**. Thus the +35 correct decisions on mined failure queries was offset by −17 on successful controls, yielding +18 on optimization-source queries; the other 1,000 queries lost eight, yielding the net +10 overall.

For optimization-source queries, paired bootstrap difference interval is +0.2 to +3.5 pp, exact McNemar p = 0.0474. For the other 1,000 queries it is −2.2 to +0.7 pp, p = 0.3497. These are exploratory subgroup analyses, not multiple-testing-adjusted confirmatory tests.

The other 1,000 queries were not selected as the 1,000 direct optimization packets, but they belong to the previously inspected development sweep. They are not a newly collected independent holdout; this check also does not establish absence of overlap with candidate evidence or earlier development decisions. All 166 mined failures were intentionally used in training/selection validation and cannot be described as reserved tests.

The 800 training-source queries improved from 688 to 700 correct; the 200 selection-validation source queries from 168 to 174. These are **full-matcher results for those source queries**, distinct from direct-pair component accuracy (171 to 178 on the 200 supplied validation packets).

## Comparison behavior and diagnosis

| Automatic primary failure category | Seed | C3 |
|---|---:|---:|
| Comparison | 161 | 131 |
| Candidate inspection | 31 | 45 |
| Search orchestration | 69 | 72 |
| Retrieval | 24 | 24 |
| Final decision | 7 | 3 |
| Execution | 6 | 13 |

One additional C3 execution-failure outcome is automatically attributed to candidate inspection (`target_not_inspected`, query 42414), hence 14 execution outcomes versus 13 execution-primary diagnoses. These labels are automatic diagnoses, not manually adjudicated causal findings.

Within comparison-primary diagnoses, target-marked-contradictory cases fell from **128 to 64**, while comparison-false-support cases increased from **25 to 58**. This is consistent with C3's more permissive handling of metadata discrepancies. Matching clinical pillars while explaining sample-size or duration differences as presumed subsets can rescue real related reports, but also admit separate similar trials. Counts support this tradeoff; proving a root cause for each case requires reading its evidence and trace.

| Observed verifier calls | Seed | C3 |
|---|---:|---:|
| Total | 4,096 | 3,862 |
| Correct | 3,682 | 3,647 |
| Missed matches | 286 | 112 |
| False support | 54 | 103 |
| Error-envelope outputs | 74 | 0 |

These are manager-selected calls, with repeated calls per study and differing candidate/call distributions. They are not paired independent samples and should not be used for a simple significance test or interpreted as direct pair accuracy on a common test set. Error envelopes include validation errors; they are not all transport/network failures. C3 can have zero comparison error envelopes and still have manager-level execution failures.

Static retrieval quality was identical: candidate recall at 10 was **93.8%** and mean reciprocal rank **0.8531**. Dynamic tool choices can nevertheless differ as the manager reacts to changed verifier outputs.

## Runtime and token usage

| Metric | Seed | C3 |
|---|---:|---:|
| Input tokens | 214,246,540 | 198,854,771 |
| Output tokens | 3,190,089 | 2,986,361 |
| Total tokens | 217,436,629 | 201,841,132 |
| Mean case latency | 37.37 s | 35.60 s |
| Median case latency | 33.28 s | 30.65 s |
| P95 case latency | 65.10 s | 62.02 s |
| Search calls | 5,950 | 5,677 |
| Candidate detail calls | 2,602 | 2,511 |
| Verifier calls | 4,096 | 3,862 |

C3 used **7.17% fewer tokens** (15,595,497 fewer). Combined usage was **419,277,761 tokens**. Reasoning tokens are already included in output tokens, not added again. No GEPA, analyst or reflector runs occurred here. Paid embedding calls were blocked and the saved embedding estimates are zero. Recorded Gemma usage is useful for later paid-model budgeting but is not a paid-model invoice estimate.

Mean latency is per case. Summing case latencies with eight concurrent workers does not give elapsed wall-clock duration.

## Recommendation

Keep both seed and C3 as experimental references. C3 provides a useful recall-oriented candidate, but the total improvement is small and uncertain, and new-study accuracy and precision worsened. Do not label it a universally better frozen production prompt.

Before more expensive optimization, review a focused set of C3 false-support regressions next to its repaired false negatives. The next revision should require evidence supporting a shared underlying trial when reconciling discrepancies, instead of treating a hypothetical subset/follow-up explanation as proof. This is a proposal to test, not a change already applied to C3. Preserve the current utility objective, source labels and unbiased search-tool descriptions unless explicitly changing the experiment.

Use the existing 834 successful controls and replay to expose the preservation tradeoff during development. Any next winner still needs the same full-matcher check and a fresh study-disjoint evaluation for independent claims. Keep the planned Cochrane experiment separate for external generalization.

## Artifacts and method

Each run lives under `.cache/study_matcher/runs/<run-id>/`. Evidence includes `metrics.json`, `diagnostic_cases.jsonl`, `predictions.jsonl`, `pair_summary.json`, `pair_verifications.jsonl`, and `provenance_manifest.json`.

The accompanying [analysis JSON](pairwise_c3_full_matcher_results_2026-10-21.json) stores metrics, paired outcome transitions, changed cases, stratum results and provenance checks. Bootstrap uses 20,000 paired resamples of query-level correctness differences (equivalent multinomial resampling), random seed 20261021. Exact two-sided McNemar uses the binomial distribution conditional on discordant pairs. No live model requests were made for this analysis.
