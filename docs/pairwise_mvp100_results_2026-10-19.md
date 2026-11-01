# Single-candidate verifier: MVP 100 results

19 October 2026. Run `alessandro-pairwise-mvp100-20261019` completed all 100 existing Alessandro MVP queries: 80 existing-study cases and 20 new-study cases. It was stopped after 31 saved cases and resumed for the remaining 69. All 100 predictions and matching traces are present. No GEPA, analyst or reflection calls were made. Full text and paid embedding calls were disabled.

## End-to-end results

| Measure | Original prompts | Frozen C4/C1 | Pairwise seed |
|---|---:|---:|---:|
| Correct study decisions | 87/100 | 89/100 | **83/100** |
| Existing-study correct | 67/80 | 69/80 | **63/80** |
| New-study correct | 20/20 | 20/20 | **20/20** |
| Total task tokens | 7,366,473 | 8,194,658 | **9,480,548** |
| Mean case latency | 31.03 s | 36.63 s | **31.36 s** |
| Comparison/verifier calls | 83 | 104 | **135** |

The new run has zero failed matcher executions and zero false matches. All 17 incorrect decisions are missed existing studies, returned as `create_new`. Pairwise tokens are 28.7% higher than the original baseline and 15.7% higher than frozen C4/C1. The mean case latency is measured under concurrent execution; it is not wall-clock duration. The summed case latency is 3,136.29 seconds. Stopping/resuming and endpoint load further limit timing interpretation.

This experiment changes both the manager seed and comparison architecture/output schema. It does not isolate the effect of processing one candidate at a time. Same model, task reasoning setting, historical queries, corpus, eight workers and full-text setting are used. These 100 cases were previously inspected and are development evidence.

## Paired statistical comparisons

Local `compare_runs` reports used 20,000 source-study paired bootstrap resamples and exact two-sided McNemar tests, with saved version-description input artifacts.

| Reference arm | Fixes | Regressions | Accuracy change | 95% paired interval | McNemar p |
|---|---:|---:|---:|---:|---:|
| Original prompts | 2 | 6 | −4 pp | −10 to +1 pp | 0.2891 |
| Frozen C4/C1 | 2 | 8 | −6 pp | −12 to 0 pp | 0.1094 |

Observed performance is lower. These small, single-run comparisons do not establish a statistically conclusive loss; equally, they provide no evidence of improvement. Do not interpret the rounded bootstrap upper bound of zero against C4/C1 as overturning the exact paired test.

Reports:

- [Versus original prompts](../.cache/study_matcher/comparisons/pairwise-mvp100-20261019-vs-baseline/report.md)
- [Versus frozen C4/C1](../.cache/study_matcher/comparisons/pairwise-mvp100-20261019-vs-frozen/report.md)

## What the verifier actually did

There were **135 verifier calls across 99 query studies**. This is a policy-selected set of calls, not 135 independent benchmark cases.

- 84 positive pairs: 56 yes decisions, 28 false no decisions against source-membership labels.
- 51 negative pairs: 50 correct no decisions and one citation-validation failure.
- No observed false yes on negative pairs.
- Seven calls returned `insufficient_evidence=true`: six positive calls and one negative call.
- 134/135 calls returned a valid accepted output. The failed call cited a study ID where a publication ID was required; the manager still completed that query.

Positive-pair recall at the call level is 56/84 = 66.7%. Valid overall call accuracy is 106/135 = 78.5%. Neither is the end-to-end 83% accuracy. False no calls affect 20 source studies, but seven of those queries ultimately have correct manager decisions despite at least one negative verifier answer. Those cases are `14820`, `25035`, `38045`, `38423`, `4653`, `563`, and `6243` (all `query:bibliographic_report:*`). Thus, do not equate each false no call with a failed final decision or treat the manager as mechanically bound to verification.

## Failure review

Automatic primary causes for the 17 final errors are **13 comparison**, **2 candidate inspection**, and **2 search orchestration**. These are diagnostic categories, not manually adjudicated causality. Internal diagnostic names still use historical vocabulary such as `target_marked_contradictory`; the native task output is binary.

The 13 comparison failures were inspected using saved input packets and outputs:

| Publication ID suffix | Observed rejection / limitation |
|---|---|
| 16888 | Differences in year, venue and author list treated as evidence of different studies; incoming abstract absent. |
| 17415 | Sample size 46 versus 20 treated as different cohorts/studies despite common intervention and outcomes. |
| 17667 | Eight versus twelve weeks, efficacy rates and author-list differences dominate shared sample/interventions. |
| 19015 | Incoming record is a personal communication with no abstract; verifier explicitly reports insufficient evidence. Source label alone does not supply missing clinical linkage. |
| 19720 | Different sample sizes, outcome focus, haloperidol coverage and follow-up periods; source grouping needs review before declaring every discrepancy irrelevant. |
| 2593 | Positive-symptom versus movement-disorder reporting focus and author-list differences treated as different studies/reports. |
| 28187 | Treats “once-monthly” versus “intramuscular depot” as different interventions even though a supplied candidate abstract explicitly calls its intervention a once-monthly intramuscular depot formulation. Strong example of incorrect evidence interpretation. |
| 31442 | Group allocation, adverse-event rates and author differences dominate the shared total sample, duration and interventions. Source linkage needs adjudication. |
| 37940 | Rejects partly because the incoming publication is absent from the already-linked publication list. This is circular: the incoming record is deliberately withheld. Incoming abstract is absent, so positive identity is still not automatically proved. |
| 42813 | Open-label extension and preceding primary trial have different registration IDs. Requires an explicit dataset study-grouping definition rather than assuming distinct registrations always imply separate source groups. |
| 43505 | Psychometric validation versus intervention trial, with different sample size/design. Could reflect broad source grouping or a reference-label issue; do not force a match merely to improve scores. |
| 44848 | Compares EU and US registration identifiers as if differing namespaces imply conflict; also relies on aggregated characteristics containing Risperidone/“Treatment Resistant” while the linked publication describes aripiprazole/paliperidone. The query itself includes treatment-resistant schizophrenia in its condition text. Input aggregation quality and model reading both merit review. |
| 8877 | A discrepancy in the third drug between linked publication title and aggregated study interventions dominates matching authors/year; incoming abstract absent. |

The other four missed-reference cases are `28248` and `43510` (candidate not inspected), and `43008` and `7129` (relevant search route not called). A verifier-only optimization cannot directly repair candidates never supplied to it.

The observed pattern is conservative matching with several genuine reasoning errors, some missing evidence, and some potentially ambiguous source groupings. Binary output alone did not remove report-versus-study confusion or ensure accurate reading of evidence. The lower rate of structural/citation failures is useful but does not imply better identity judgment.

## Next step

Keep this unoptimized pairwise run as the architecture baseline. The runtime is functional enough for the planned 2,000-case baseline sweep, but it has not demonstrated better accuracy. Run that sweep with these same seed artifacts, then inspect mined failure pairs and ambiguous source labels before freezing the 800/200 GEPA cohort. Preserve the distinction between same underlying study, linked extensions, secondary analyses and merely related projects in the analyst/reflector's evidence review. Do not silently turn every source-labelled positive into a clinically certain match.

The 100 MVP cases should not be added to the existing 1,000-study GEPA cohort. After optimization, rerun this MVP as a historical regression check and use paired comparisons, while retaining the separate Cochrane generalization evaluation.

```sh
cd /Users/kei/master_thesis && .venv/bin/python scripts/run_pairwise_pipeline.py --stage evaluate
```

The command above starts the 2,000-case sweep; it has not been executed as part of this analysis.

Artifacts:

- [Metrics](../.cache/study_matcher/runs/alessandro-pairwise-mvp100-20261019/metrics.json)
- [Final failures](../.cache/study_matcher/runs/alessandro-pairwise-mvp100-20261019/failure_cases.jsonl)
- [All verifier calls](../.cache/study_matcher/runs/alessandro-pairwise-mvp100-20261019/pair_verifications.jsonl)
- [Verifier failures](../.cache/study_matcher/runs/alessandro-pairwise-mvp100-20261019/pair_failures.jsonl)
- [Architecture and workflow](pairwise_verifier_development_2026-10-19.md)
