# Frozen pair regression evaluation

Prepared 19 October 2026. The wrapper runs the 100-study Alessandro MVP first, then the 2,000-study historical sweep. Each dataset receives a fresh baseline run using the exact manager/comparison texts archived in the original sweep and a challenger run using frozen manager C4/comparison C1. The model, retrieval tools, evidence requirements, corpus and query labels match within each pair. This estimates the combined prompt change, not the separate effects of the two components.

```sh
cd /Users/kei/master_thesis && .venv/bin/python scripts/evaluate_frozen_pair.py
```

Total: **4,200 task evaluations**, with the configured eight workers. There is one run per arm/dataset, rather than three repetitions. No GEPA, analyst or reflection calls are made. Index creation uses existing/cached vectors and explicitly refuses new paid embedding calls. An authenticated model-list preflight checks reachability; it does not guarantee subsequent generation will succeed.

Outputs:

- Timestamped experiment plan under `.cache/study_matcher/frozen_pair_evaluations/`.
- Four new matcher run directories with predictions, traces, token usage, diagnoses and metrics.
- Two paired statistical reports under `.cache/study_matcher/comparisons/`, with 20,000 bootstrap resamples.
- Reviewed version-difference text saved as a JSON input artifact for each comparison. It describes original versus C4/C1 prompts and identical current settings within each pair.

`--dry-run` validates local sample sizes, settings and prompt hashes without network calls or creating an experiment. It passed on the prepared data. Focused offline tests verify ordering, arm selection, comparison identities and blocked paid embedding methods. No live evaluations were started during preparation.

The MVP queries are excluded from the Alessandro optimization cohorts, but have been evaluated and inspected before. The sweep includes optimization cases and is therefore a development regression test. Its 924 studies outside all Alessandro optimization query cohorts were all historically correct and are a success-selected subset. Neither dataset substitutes for a fresh generalization evaluation. Whole-sweep results should be interpreted alongside exposure-stratified analyses and error-type tradeoffs; this wrapper's standard reports cover each complete dataset and do not yet generate those exposure strata automatically.

Source: [evaluate_frozen_pair.py](../scripts/evaluate_frozen_pair.py).

## Completed results, 19 October 2026

Experiment `frozen-c4-c1-20261019T074854905555Z` completed all four runs (4,200 task evaluations). These compare freshly rerun original prompts against manager C4/comparison C1 under identical current settings within each dataset. They measure the combined pair change and do not isolate either prompt's effect.

| Dataset | Baseline correct | Frozen pair correct | Difference | 95% paired interval | McNemar p |
|---|---:|---:|---:|---:|---:|
| Alessandro MVP | 87/100 (87%) | 89/100 (89%) | +2 pp | −3 to +7 pp | 0.6875 |
| Alessandro sweep | 1,727/2,000 (86.35%) | 1,730/2,000 (86.50%) | +0.15 pp | Rounded report: −0.8 to +1.1 pp | 0.8408 |

MVP paired transitions: four fixes, two regressions, 85 retained successes, nine persistent errors. Sweep transitions: **51 fixes, 48 regressions**, 1,679 retained successes and 222 persistent errors. Neither comparison establishes an accuracy gain. The development-validation improvement from 82% to 86% did not translate to a similarly sized gain on this broader historical sweep. Dataset/corpus differences and selection reuse mean this is not a controlled diagnosis of overfitting by itself.

### Error and efficiency tradeoffs

| Sweep measure | Baseline | Frozen pair |
|---|---:|---:|
| Existing-study accuracy | 78.3% | 78.6% |
| New-study accuracy | 94.4% | 94.4% |
| False matches on new-study cases | 55 | 52 |
| Wrong existing-study assignment | 36 | 31 |
| Missed existing studies | 179 | 182 |
| Execution failures | 3 | 5 |
| Mean latency per case | 33.95 seconds | 38.19 seconds |
| Total task tokens | 152,184,839 | 189,004,074 |
| Search calls | 5,563 | 6,172 |

Frozen pair task tokens increased **24.2%**. Paired mean latency increased **4.24 seconds**, with 95% interval **3.05 to 5.42 seconds**. These are per-case latencies under concurrent execution, not total wall-clock runtime. MVP mean latency also increased, from 31.03 to 36.63 seconds.

Automatic primary-cause counts on sweep errors:

| Cause | Baseline | Frozen pair |
|---|---:|---:|
| Search orchestration | 91 | 76 |
| Candidate inspection | 48 | 41 |
| Comparison | 76 | 102 |
| Final decision | 32 | 23 |
| Retrieval | 24 | 24 |
| Execution | 2 | 4 |

These causes are automatic classifications, not manual causal adjudications; execution outcome totals and execution primary-cause totals differ. Comparison subtypes shifted sharply: reference marked contradictory **8→51**, reference not selected **2→20**, false support **41→28**, undisclosed evidence **19→3**. Manager rejection of a comparison-supported target fell **25→0**, while forced unsupported matches rose **6→12** and overrides of contradictions **1→11**. This is consistent with a stricter comparison component plus a manager attempting to compensate, but simultaneous prompt changes and one stochastic run per arm do not prove attribution.

Among the 51 fixed cases, previous primary causes included 17 comparison, 13 search orchestration, 12 final decision, eight inspection and one execution. Among 48 newly incorrect cases, **33 were classified as comparison failure**, five inspection, four search orchestration, three final decision and three execution. Review those 33 newly incorrect comparison cases before strengthening either rule further.

### Exposure-stratified sweep results

Computed from the paired case artifact using source-study IDs and the current optimization/withheld manifests:

| Stratum | Studies | Baseline correct | Frozen correct | Fixes / regressions |
|---|---:|---:|---:|---:|
| Current optimization queries (train + validation) | 1,000 | 812 (81.2%) | 815 (81.5%) | 30 / 27 |
| Reserved historical comparison failures | 76 | 22 (28.9%) | 25 (32.9%) | 6 / 3 |
| Remaining sweep studies | 924 | 893 (96.6%) | 890 (96.3%) | 15 / 18 |

These are disjoint strata summing to 2,000. The remaining 924 were all successes in the original historical sweep and therefore are success-selected. The 76-study figures here are **end-to-end results with fresh retrieval**, one run per prompt pair. They differ from the earlier fixed-input comparison-only experiment with three repeats; those percentages should not be treated as directly paired results.

### Decision and next step

Keep the frozen artifacts as reproducible experimental versions. These results do not justify claiming C4/C1 is a reliably superior deployed pair. Before another GEPA run, inspect the newly incorrect comparison cases and run a controlled component ablation: original manager + comparison C1, and manager C4 + original comparison prompt, alongside the two combinations already evaluated. This tests which component and interaction drive the tradeoff. Start on the small historical MVP for diagnosis; a stronger performance claim still requires repeated/fresh evaluation. Any failure findings used for optimization remain development evidence.

Artifacts:

- [Experiment completion](../.cache/study_matcher/frozen_pair_evaluations/frozen-c4-c1-20261019T074854905555Z/completed.json)
- [MVP paired report](../.cache/study_matcher/comparisons/frozen-c4-c1-20261019T074854905555Z-mvp100/report.md)
- [Sweep paired report](../.cache/study_matcher/comparisons/frozen-c4-c1-20261019T074854905555Z-sweep2000/report.md)
- [Sweep paired cases](../.cache/study_matcher/comparisons/frozen-c4-c1-20261019T074854905555Z-sweep2000/cases.jsonl)
