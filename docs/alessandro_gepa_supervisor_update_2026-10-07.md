# Alessandro study matcher: supervisor update

*7 October 2026*

## Statistical evaluation concept and worked example

*Section added 8 October 2026; the experimental results below describe the completed manager-only GEPA run.*

Statistical evaluation helps us decide whether a new agent version improves performance, how large the improvement is, and how uncertain that estimate remains. This applies to changes in prompts, tools, search behavior, comparison logic, and failure-analysis feedback. A higher score on one run is useful evidence, but it may depend on which studies were evaluated or on variation in model responses.

### Compare versions on the same studies

We freeze a **baseline** and a **challenger**, recording their code, prompts, model settings, dataset, and index. We evaluate both on exactly the same queries and reference labels. Each study contributes one query in the current benchmark, so the basic comparison unit is the **study**. Pairing results this way lets us see which cases were fixed and which previously correct cases were broken. To identify the contribution of a particular change, keep other components fixed; otherwise the comparison measures the combined version change.

The main measures are:

- **Exact assignment accuracy:** fraction of all queries correctly assigned to their study or correctly identified as new. Execution failures count as incorrect.
- **Error types and class-specific accuracy:** false matches on new studies, wrong existing-study assignments, missed existing studies, and accuracy separately for existing and new studies.
- **Weighted utility:** the mean of +1 for a correct decision, 0 for a missed existing study, and −1 for other errors. GEPA uses this as its optimization objective; we also report accuracy so the weighting does not obscure incorrect decisions.
- **Efficiency and reliability:** completion rate, model tokens, latency, and tool calls.

### Estimate uncertainty in the version difference

For a **95% paired bootstrap interval**, repeatedly sample studies with replacement and recalculate the challenger-minus-baseline metric difference. Each sampled study carries both versions' results together. We resample within existing-study and new-study groups to preserve the evaluation cohort's class mix. The middle 95% of these resampled differences forms the reported percentile interval. An interval spanning zero means the comparison does not clearly establish whether the challenger improves that metric. It describes uncertainty for this evaluation design, not automatically for the full corpus's natural class distribution.

For exact correctness, an **exact McNemar test** additionally compares the number of cases fixed with the number broken. Its null hypothesis is that the two directions of change are equally likely. The p-value measures how unusual the observed imbalance would be under that hypothesis; it is not the probability that the versions are equivalent. Report it alongside the effect size and interval, rather than using it as the sole promotion rule.

### Actual example: seed versus C8 on 100 Alessandro studies

The separate MVP comparison produced these paired outcomes:

| | C8 correct | C8 incorrect | Total |
|---|---:|---:|---:|
| Seed correct | 89 | **1 regression** | 90 |
| Seed incorrect | **2 fixes** | 8 | 10 |
| Total | 91 | 9 | 100 |

Accuracy rose from **90% to 91%**: `(2 fixes − 1 regression) / 100 = +1 percentage point`. The **95% paired bootstrap interval was −2 to +4 percentage points**, and the **exact McNemar p-value was 1**. Only three cases changed correctness, so this result does not establish a reliable accuracy gain; it also does not prove that the prompts perform identically. C8 used **49% more tokens** and took **7.2 seconds longer per case on average**, which matters when judging whether a possible gain is worthwhile. These are measured results from the [saved paired report](../.cache/study_matcher/comparisons/alessandro-gepa-v3-mvp-paired/report.md).

### How this fits into ongoing development

GEPA's minibatch acceptance and validation ranking guide optimization; they are not significance tests. Statistical comparisons should evaluate frozen versions on cases outside the optimization loop. Results on GEPA's own selection set remain exploratory because the prompt was selected using those cases. The MVP was excluded from GEPA but informed earlier development, so it is an internal replication check rather than a pristine final test.

Bootstrapping saved predictions measures variation across sampled studies; it does not rerun the model. Repeated unchanged-version evaluations are still needed to measure model variability. Over the next development iterations, retain the version artifacts, paired case changes, uncertainty intervals, and efficiency results. Reserve the later Cochrane assessment for generalization after freezing the system. The detailed protocol is in the [statistical test plan](study_matcher_statistical_test_plan.md).

## Main message

We now have a reproducible evaluation and failure-analysis pipeline for developing the study-matching agent on the Alessandro dataset. GEPA found a manager prompt that improved the optimization validation score, but the gain was small on a separate 100-study development check and came with substantially higher model use. We have identified specific search, inspection, and comparison failures to address next.

The final architecture is intended for later application to the Cochrane MeSH corpus of **32,403 studies** to assess generalization.

## Data and baseline

The reference answer comes from the dataset's publication-to-study associations. We hide a publication's study membership and ask the agent to assign it to an existing study or create a new one. Training and evaluation splits are separated by study.

The seed prompt was evaluated on a deliberately balanced **2,000-study Alessandro sweep**: 1,000 existing-study queries and 1,000 new-study queries. This sample was designed to find failures; it does not estimate performance at Alessandro's natural class proportions.

| Baseline sweep outcome | Cases |
|---|---:|
| Correct | **1,725 / 2,000 (86.25%)** |
| Missed an existing study | 150 |
| Incorrectly matched a new study | 69 |
| Assigned the wrong existing study | 49 |
| Execution failure | 7 |
| **All failures** | **275** |

Existing-study accuracy was **79.5%**, compared with **93.0%** for new-study cases. Full-text retrieval was disabled for Alessandro after all **363** calls in the earlier sweep returned `no_local_pdf`.

## Failure analysis

For each query, the pipeline records searches, disclosed and inspected candidates, comparison evidence, decisions, and an independent retrieval audit. Automatic diagnoses attributed the 275 failures as follows. These are provisional cause labels, distinct from the outcome categories above.

| Automatic cause | Cases |
|---|---:|
| Search orchestration | 95, including **79** where a relevant route was not called |
| Comparison | 76, including **63** cases of unsupported positive support |
| Candidate inspection | 51 |
| Final decision | 25 |
| Retrieval limitation | 24 |
| Execution | 4 |

Search, inspection, and final-decision issues account for **171/275 failures (62%)** according to this automatic classification. Comparison accounts for another **76/275 (28%)**.

We reviewed **40** apparent retrieval/disclosure inconsistencies. In **39**, an independent audit could reach the target through a search route the agent had not called; in the remaining case, the agent stopped before reaching the target. This review also exposed an error in how the failure classifier compared search ranks and depths across routes, which we corrected. Three source study links still warrant clinical/domain review. The trace audit does not establish whether those reference links are correct.

## GEPA experiment

The optimization cohort contains **all 275 seed failures plus 725 successes** from the sweep. It is balanced between 500 existing-study and 500 new-study queries. The **800/200 study-disjoint split** contains:

| Split | Existing | New | Original seed failures | Original seed successes |
|---|---:|---:|---:|---:|
| Training | 400 | 400 | 220 | 580 |
| Validation | 100 | 100 | 55 | 145 |

Both splits search the same full 2,000-study, 4,564-publication sweep corpus while scoring only their assigned queries. This retains the sweep's search difficulty. The 100-study Alessandro MVP sample was excluded from GEPA optimization.

GEPA revises only the **manager prompt**. It compares a proposal with its selected parent on a **32-case training minibatch** and evaluates locally improving proposals on all **200 validation cases**. The utility score is **+1 for correct**, **0 for a missed existing study**, and **−1 for other errors**; we also report exact accuracy and error types separately.

We expanded the feedback given to GEPA with bounded publication and comparison evidence, the actual tool limits, explicit scoring guidance, and a saved hypothesis for each proposal. We also implemented optional reviewed training notes and training-only regression replay. Replay was off for this run.

The first hard-case run had a train/validation cache-ID collision, so its candidate validation scores were excluded from conclusions. After correcting the IDs, the new run completed **25 proposals**, accepted **14**, covered all **800 training cases**, and used **4,600 of the allowed 8,000 metric calls**. Every accepted candidate has a complete 200-case validation record.

## Results and interpretation

| Measure | Seed prompt | Selected prompt C8 |
|---|---:|---:|
| Optimization validation accuracy, 200 enriched cases | 74.0% | **78.5%** |
| Optimization validation utility | 0.600 | **0.680** |
| Validation false matches | 16 | **11** |
| Separate Alessandro MVP accuracy, 100 cases | 90% | **91%** |
| MVP mean latency | 28.7 s | **35.9 s** |
| MVP model tokens | 6.04 million | **8.98 million** |

On optimization validation, C8 fixed **12** seed errors and introduced **3** new errors. On the separate MVP, it fixed **2** and broke **1**. The MVP accuracy difference has a **95% paired bootstrap interval of −2 to +4 percentage points** (exact McNemar two-sided *p* = 1), so this check does not establish a reliable accuracy gain. C8 used **49% more model tokens** and took an average of **7.2 seconds longer per MVP case**. Both prompts correctly handled all **20 new-study MVP cases**, limiting what that small check can tell us about false-match reduction.

The MVP was excluded from GEPA but informed earlier agent development, so it is an internal development check rather than a pristine final test. GEPA selected C8 using the 200-case optimization validation set, which makes its observed gain on that set optimistic as an estimate of performance on new cases. Identical seed-prompt runs on those same 200 validation cases also differed on **15 individual outcomes**, demonstrating run-to-run variation despite the configured temperature of zero.

The evidence supports a clear conclusion: **the failure analysis identifies concrete development targets, while the current prompt improvement has not yet transferred convincingly enough to justify its additional computation.**

## Next steps to discuss

1. **Adjudicate uncertain cases.** Review the three questionable source links and representative remaining failures before using their labels to drive more optimization. Feed confirmed, training-only review notes back into GEPA.
2. **Test focused manager/tool changes.** Investigate how to enforce complementary search-route use, inspection of plausible candidates, and handling of a supported versus contradictory comparison result. Measure both decisions and extra tool use.
3. **Improve the comparison component separately.** It was fixed during manager-prompt GEPA, although 76 sweep failures were attributed to comparison. Keep this as a distinct experiment so its effect can be measured.
4. **Measure retained fixes and efficiency.** Enable the implemented training-only regression replay in a controlled follow-up, and compare accuracy, false matches, latency, and tokens. Inspect and simplify C8's potentially conflicting wording about identifiers before any deployment.
5. **Check repeatability and transfer.** Repeat paired runs to estimate model variation, then evaluate a frozen candidate on a larger separate Alessandro set. Keep the later Cochrane MeSH application as the generalization assessment.

## Supporting material

- [Seed sweep and setup](alessandro_seed_sweep.md)
- [Review of the 40 disclosure cases](alessandro_disclosure_review.md)
- [Hard-case GEPA cohort](alessandro_hard_gepa.md)
- [Iteration-by-iteration GEPA review](alessandro_gepa_v1_iteration_review.md)
- [Corrected evidence-run analysis](alessandro_hard_gepa_v3_analysis.md)
- [Paired MVP comparison](../.cache/study_matcher/comparisons/alessandro-gepa-v3-mvp-paired/report.md)
