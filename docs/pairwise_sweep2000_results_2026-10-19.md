# Pairwise verifier: 2,000-study baseline results

Completed run: `alessandro-pairwise-sweep2000-v1`. Analysis prepared 19 October 2026. All 2,000 queries have saved predictions/traces; 1,989 finished with a valid manager decision and 11 failed execution. No new LLM calls were made during this analysis or cohort preparation.

## Outcome and paired comparison

| Measure | Original prompts | Frozen C4/C1 | Pairwise seeds |
|---|---:|---:|---:|
| Correct outcomes | 1,727/2,000 | 1,730/2,000 | **1,684/2,000** |
| Overall accuracy | 86.35% | 86.50% | **84.20%** |
| Existing-study accuracy | 78.3% | 78.6% | **72.6%** |
| New-study accuracy | 94.4% | 94.4% | **95.8%** |
| Execution failures | 3 | 5 | **11** |
| Total task tokens | 152,184,839 | 189,004,074 | **219,795,008** |
| Mean case latency | 33.95 s | 38.19 s | **38.11 s** |

Pairwise tokens increase 44.4% versus original and 16.3% versus frozen. Case latency is measured under eight-worker execution, not total wall-clock runtime. Summed case latency is 76,215.09 seconds and cannot be interpreted as wall-clock duration. Full text was disabled, and the evaluation script blocks paid embedding calls.

The pairwise architecture plus new manager/verifier seed combination is more conservative: better new-study decisions, worse existing-study recall. It is not an improved final matcher at this stage. The experiment changes the manager instructions, verifier prompt and tool/schema together, so it cannot isolate the effect of single-candidate inputs.

Saved `compare_runs` reports use the same queries/profile/index input hashes, one run per arm, 20,000 source-study paired bootstrap resamples and exact two-sided McNemar tests. Version descriptions were saved as input artifacts.

| Reference arm | Fixes | Regressions | Net accuracy change | 95% paired interval | McNemar p |
|---|---:|---:|---:|---:|---:|
| Original | 55 | 98 | −2.15 pp | −3.35 to −0.95 pp | 0.000637 |
| Frozen C4/C1 | 47 | 93 | −2.30 pp | −3.45 to −1.15 pp | 0.000126 |

Unlike the small MVP, both comparisons show clear statistical evidence of lower accuracy on this historical sample. This remains exploratory development evidence: the dataset was previously inspected and overlaps optimization. Significance does not establish causal attribution to the verifier alone or performance on Cochrane.

Reports: [versus original](../.cache/study_matcher/comparisons/pairwise-sweep2000-v1-vs-baseline/report.md), [versus frozen](../.cache/study_matcher/comparisons/pairwise-sweep2000-v1-vs-frozen/report.md).

## Final failures and diagnostic categories

The 316 final errors comprise 241 missed existing studies, 35 false matches on new-study cases, 29 assignments to the wrong existing study, and 11 execution failures. Wrong-study assignments contribute to both false-positive and false-negative classification counts; do not add those classification counts as if they were disjoint cases.

| Automatic primary cause | Cases |
|---|---:|
| Comparison/verifier | 166 |
| Search orchestration | 69 |
| Candidate inspection | 39 |
| Retrieval | 22 |
| Final decision | 10 |
| Execution | 10 |

One execution outcome is assigned another primary diagnostic category, explaining 11 execution outcomes versus 10 primary execution causes. The 11 execution errors are four API timeouts, three manager step limits, three missing structured manager decisions and one undiscovered study selection. Automatic categories are hypotheses rather than manually adjudicated causes.

Within the 166 comparison diagnoses, 134 mark the reference candidate contradictory, six do not select it, and 26 give false support. These names are the existing internal diagnostic vocabulary; native verifier outputs remain binary. The manager still makes the final decision, so call-level errors and final outcomes are not interchangeable.

## Verifier-level findings

**4,022 calls across 1,972 query studies**, with 3,793 distinct query/candidate pairs. Repeated calls are not independent cases; 28 pairs changed outcome between their first and last recorded call.

| Reference pair | Correct | Incorrect decision | Citation failure | Total |
|---|---:|---:|---:|---:|
| Same study | 662 | 309 false no | 20 | 991 |
| Different study | 2,908 | 52 false yes | 71 | 3,031 |
| Total | 3,570 | 361 | 91 | 4,022 |

Call-level valid accuracy is 88.76%; positive-pair valid recall is 66.80%. Many easy negative pairs make overall call accuracy look high. The 309 false no calls affect 214 source studies; 52 false yes calls affect 51 source studies. These counts must not be treated as independent statistical observations or equated with the 241 missed final decisions.

All **91 citation failures include a `study:*` ID where a publication citation is required**. They are rejected by the visible-evidence validator, rather than accepted as no decisions. This is a concrete schema/task-instruction issue for GEPA feedback. It is separate from whether the clinical linkage was right. There were 72 insufficient-evidence outputs: 18 positive-pair false no and 54 negative-pair correct no.

Illustrative saved-output review (not a manual classification of every failure):

- `bibliographic_report:4684`: year/author-list and report-scope differences are used to reject a source-labelled positive. This repeats the report-versus-study confusion seen on MVP.
- `bibliographic_report:2115`: the incoming publication explicitly describes two studies; one linked candidate publication appears to match part of it, but aggregated candidate characteristics/sample size point to a different linked report. This exposes multi-study publications and study-level aggregation ambiguity. More prompt confidence cannot resolve a poor source grouping by itself.
- `bibliographic_report:38827`: the model accepts a protocol and results/pilot publication as the same TIMER study based on matching intervention/program context while source membership labels the pair negative. Shared project name or plausible protocol/results explanations are not proof of a shared cohort; source splits may also require adjudication.
- Other false-support examples include `28112`, `14956` and `29605`. They make coherent protocol/results or shared-trial arguments, so reference-label review remains important before declaring every apparent false support a model reasoning error.

## Exposure strata

| Query group | Original | Frozen | Pairwise |
|---|---:|---:|---:|
| Existing optimization query cohort (1,000) | 812 | 815 | **788** |
| Reserved historical comparison failures (76) | 22 | 25 | **37** |
| Other historical sweep queries (924) | 893 | 890 | **859** |

The gain on the reserved historical failures is real as an observed count, but it coexists with broader regressions. These 76 are already inspected development failures, not a pristine external test. The other 924 were originally selected from historically successful cases and are not representative independent samples either.

## GEPA cohort prepared offline

Dataset: `.cache/study_matcher/comparison_optimization/datasets/alessandro-pairwise-1k-v1`.

| Split | Positive | Negative | Actual observed packets | Frozen fallback packets |
|---|---:|---:|---:|---:|
| Training | 400 | 400 | 684 | 116 |
| Validation | 100 | 100 | 173 | 27 |
| Total | 500 | 500 | **857** | **143** |

The existing source-query split and the reserved-76 exclusion are preserved. One pair is selected per query; desired positive/negative labels are inherited from the previous cohort. Training prefers failed eligible calls. Validation selection does not use output scores. Fallback evidence is explicitly flagged and is not claimed to be an observed failure. The source-study, query, class balance, membership, masking and hash checks passed.

Training composition by observed outcome: 578 correct calls, 80 false no, 25 invalid outputs, one false yes, and 116 unobserved fallback pairs. Validation has no recorded training-outcome feedback. Thus this is **not** a cohort containing all 361 failed binary decisions from the sweep.

An important coverage limitation: of 51 distinct false-positive pairs, 26 have queries outside the fixed cohort, six belong to its validation queries, 16 belong to training queries assigned positive pairs, and only three belong to training queries assigned negative pairs. Candidate exclusions and one-pair selection further reduce representation to one selected training false positive. We should review/enrich negative training coverage before treating this as an adequate hard-negative optimization experiment. Do not move validation/reserved failures into training to achieve that.

A preparation bug was fixed: mixed observed outcomes and `None` fallback outcomes produced dictionary keys that sorted JSON could not serialize. Manifest fallback counts now use `unobserved`. The incomplete first preparation was preserved in a separately named directory. A regression test now exercises an observed positive together with fallback cases; all seven pairwise tests pass. This correction changes preparation metadata, not the completed sweep's runtime or prompts.

## Recommended next step

1. Inspect a small set of positive and negative pair failures, especially label ambiguities and aggregated candidate evidence.
2. Improve training hard-negative coverage within the frozen training partition, or explicitly retain the current narrow coverage as an experiment limitation. Preserve study grouping and disclose any weighting change; do not silently add multiple pairs per study to the primary metric.
3. Run verifier-only GEPA with the existing analyst/reflection setup and replay after that dataset decision. Keep manager instructions fixed during this optimization.
4. Evaluate selected versus seed on frozen pairs and then end-to-end on the same 2,000 cases, reporting paired changes, error-type tradeoffs, tokens and timing. Reused development results do not replace final Cochrane generalization.

No GEPA optimization was launched during this analysis.

Artifact pointers:

- [Sweep metrics](../.cache/study_matcher/runs/alessandro-pairwise-sweep2000-v1/metrics.json)
- [Final failures](../.cache/study_matcher/runs/alessandro-pairwise-sweep2000-v1/failure_cases.jsonl)
- [Verifier failures](../.cache/study_matcher/runs/alessandro-pairwise-sweep2000-v1/pair_failures.jsonl)
- [Cohort manifest](../.cache/study_matcher/comparison_optimization/datasets/alessandro-pairwise-1k-v1/manifest.json)
- [MVP analysis](pairwise_mvp100_results_2026-10-19.md)
