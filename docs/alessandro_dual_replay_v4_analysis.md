# Alessandro GEPA: alternating prompts with replay

*Analysis: 8 October 2026. Run: `alessandro-hard-mix-1k-dual-replay-v4`.*

## Assessment

The run completed correctly, but it did not establish a useful improvement over its seed or the previous manager-only winner. GEPA selected **C3**, proposed at iteration 7. On the same 200 optimization-validation cases, exact accuracy rose from **74.5% to 76.5%**, while weighted utility rose only from **0.615 to 0.620**. Fewer existing studies were missed, but more new studies were incorrectly linked. The selected pair used approximately **21% more model tokens**.

The expected reduction in comparison failures did not materialize overall: C3 fixed three of the seed's twelve comparison failures, but total comparison-labelled errors rose from twelve to fifteen. These causes are automatic trace classifications, not manually adjudicated explanations. Do not promote this pair as a demonstrated improvement. A separate evaluation has not been run.

## Integrity and configuration

- All **25 proposals** completed: **13 manager** and **12 comparison** revisions. GEPA's built-in round-robin selector rotates per selected parent; global proposal order therefore does not alternate perfectly.
- **800/800 training cases** were evaluated. Validation contains 100 existing-study and 100 new-study queries; both splits search the same 2,000-study, 4,564-publication corpus.
- The **four candidates including the seed** each have exactly **200 unique validation records**, matching the expected split-prefixed IDs. Recomputed scores match the saved GEPA scores, and record component hashes match the corresponding prompt pairs.
- **2,752/8,000 metric calls** were used: 800 validation evaluations, 1,600 training minibatch evaluations, and 352 replay evaluations. Recorded calls and GEPA budget accounting agree for this run. The run stopped at the 25-proposal limit.
- Replay used 16 earlier training cases per promising proposal, with zero allowed new correctness regressions and nondecreasing utility. All eleven promising proposals had a full replay batch.
- Utility remained +1 for correct, 0 for missed existing study, and −1 for other errors. No aggregate failure summary or semantic-search priority was present in the saved reflection context. Full text remained disabled.
- The selected prompt-pair artifact matches C3 exactly. Both original seed component hashes and prepared-input hashes match v3. No MVP result for v4 is present.

## Validation results

| Metric | Seed C0 | Selected C3 | Change |
|---|---:|---:|---:|
| Exact accuracy | 149/200 (74.5%) | 153/200 (76.5%) | +4 correct; +2 points |
| Weighted utility | 0.615 | 0.620 | +0.005 |
| Existing-study accuracy | 64/100 | 70/100 | +6 |
| New-study accuracy | 85/100 | 83/100 | −2 |
| False matches on new studies | 14 | 17 | +3 |
| Wrong existing-study assignments | 11 | 12 | +1 |
| Missed existing studies | 25 | 18 | −7 |
| Execution failures | 1 | 0 | −1 |
| Total model tokens, 200 cases | 12,078,276 | 14,612,042 | +21.0% |
| Mean latency | 32.97 s | 32.70 s | −0.27 s |
| Median latency | 29.32 s | 31.23 s | +1.91 s |
| Mean search calls | 2.645 | 2.505 | −0.140 |
| Mean explicit detail calls | 1.310 | 1.495 | +0.185 |

The small utility gain follows directly from its weights: seed utility is `(149 − 14 − 11 − 1) / 200 = 0.615`; C3 is `(153 − 17 − 12) / 200 = 0.620`. The four additional correct decisions are mostly offset by an increase from 26 to 29 errors penalized at −1. This is a case where accuracy alone would overstate improvement against the chosen objective. The saved no-regression flags fail for new-study accuracy and false-match rate.

Paired correctness: **143 correct under both**, **41 wrong under both**, **10 fixed**, and **6 newly broken**. All six new correctness regressions are false matches on new-study cases. Of the ten fixes, six were missed existing studies, three false matches and one timeout. Three other cases remained incorrect but changed error type: two missed matches became wrong assignments, and one wrong assignment became a missed match.

A descriptive class-stratified paired percentile bootstrap (20,000 resamples, random seed 20261008) gives an accuracy-difference interval of **−2 to +6 percentage points** and utility-difference interval of **−0.065 to +0.075**. Exact McNemar two-sided **p = 0.4545** for the ten fixes versus six regressions. These statistics are exploratory: C3 was selected using these same validation cases. They do not establish generalization or account for repeated candidate selection.

## Accepted candidates and prompt changes

| Candidate | Proposed at iteration | Parent | Revised component | Utility | Correct | False matches | Wrong assignments | Missed existing | Execution failures |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| C0 | 0 | — | Seed pair | 0.615 | 149 | 14 | 11 | 25 | 1 |
| C1 | 2 | C0 | Comparison | 0.610 | 152 | 15 | 14 | 18 | 1 |
| C2 | 3 | C1 | Manager | 0.605 | 151 | 15 | 14 | 19 | 1 |
| **C3** | **7** | **C1** | **Manager** | **0.620** | **153** | **17** | **12** | **18** | **0** |

**C1 changed only the comparison prompt.** It added instructions to reconcile enrollment, analyzed subsets and completed participants; recognize follow-ups and sub-analyses; prioritize shared research lineage; and use trial identifiers found in any text field. Relative to C0, it fixed eleven validation cases and broke eight. Accuracy improved by three cases, but utility fell. This provides a direct comparison-only candidate in the existing run, although one stochastic evaluation cannot establish its causal effect reliably.

**C2 added manager inspection guidance** for candidates with aligned clinical characteristics despite secondary metadata discrepancies. Relative to C1 it fixed seven validation cases and broke eight; both accuracy and utility fell.

**C3 kept C1's comparison prompt** and instructed the manager to inspect comparison-supported candidates and avoid rejecting them solely for sample size, year or minor author differences. It also said to use all available search routes. Relative to C1 it fixed six validation cases and broke five. It was the highest-utility candidate, but exceeded the original seed by just one summed utility point over 200 cases.

The selected pair consistently emphasizes research lineage and tolerating discrepancies. That can help identify follow-ups and subgroup analyses. However, a common research program, intervention, population or study design does not itself establish that two publications describe the same underlying study. This is a plausible explanation for increased false matches, not a proven attribution from the aggregate results. Any wording revision should be treated as a new experiment, rather than editing the saved winner.

## Did comparison failures improve?

The freshly evaluated v4 seed had **12 comparison-labelled failures**: eleven unsupported-positive cases and one target incorrectly marked contradictory. This differs from v3's sixteen because baseline outcomes and traces varied across runs. Use each run's own baseline when reporting recovery rates.

| Measure | C0 | C1 | C2 | C3 |
|---|---:|---:|---:|---:|
| Correct among the same 12 baseline comparison failures | 0 | 3 | 4 | 3 |
| All comparison-labelled failures on validation | 12 | 14 | 15 | 15 |
| Unsupported-positive comparison failures | 11 | 13 | 13 | 14 |

C3 fixed the baseline comparison cases `13146`, `40398`, and `17970`, all `bibliographic_report` query IDs. It introduced five comparison-labelled false matches on previously correct cases: `8535`, `33770`, `22386`, `40903`, and `5210`. A sixth new false match (`23816`) was classified as insufficient verification.

The ten total fixes were attributed to comparison (3), final decision (4), candidate inspection (1), execution (1), and search orchestration (1). Missing-route failures decreased from 18 to 15, while insufficient-depth failures rose from two to three. Search orchestration and comparison remain the largest remaining automatic cause groups, at eighteen and fifteen respectively.

## Replay: effects and limits

**Eleven proposals improved minibatch utility. Replay accepted three and rejected eight.** Fourteen others failed the initial minibatch check. Replay therefore materially changed which proposals reached full validation.

Seven of the eight replay rejections had exactly one newly broken replay case; the eighth had two. Four rejected proposals (iterations 9, 10, 16, and 20) had equal or better summed replay utility, but still failed the zero-new-regression rule. For example, iteration 10 improved replay utility by three summed points and fixed two cases, yet was rejected because it broke one different case. This is the configured preservation rule working as specified, not an acceptance bug.

The replay pool was strongly influenced by a small set of early fixes. Iterations 9, 10 and 15 were all vetoed by `bibliographic_report:33443`. Repeated evaluation of that exact query with the unchanged seed produced two correct and two missed-match outcomes; with unchanged C3, it produced two correct and one missed-match outcome. Across the run, **8 of 77 repeatedly evaluated prompt-pair/query combinations** had varying utility scores. These repeated examples are selected and not representative of all queries, but they demonstrate variability directly.

Consequently, a replay veto cannot always be confidently attributed to the prompt revision. The results justify reviewing recurrent veto cases and measuring repeatability before weakening or strengthening the gate. They do not prove that rejected proposals would have generalized better: those proposals never received full validation.

Replay also protects only its sampled earlier cases. Each of the three accepted proposals broke one case in its current minibatch while improving total minibatch utility. This is allowed by the implementation: the zero-new-regression rule applies to replay, while the main minibatch uses strict utility improvement. Passing replay does not promise zero regressions across training or validation.

### All proposal decisions

| Iteration | Component | Parent | Minibatch utility sum | Replay utility sum | New replay regressions | Decision |
|---:|---|---|---|---|---:|---|
| 1 | Manager | C0 | 17 → 16 | — | — | Rejected on minibatch |
| 2 | Comparison | C0 | 19 → 20 | 16 → 16 | 0 | Accepted as C1 |
| 3 | Manager | C1 | 19 → 20 | 16 → 16 | 0 | Accepted as C2 |
| 4 | Comparison | C1 | 21 → 21 | — | — | Rejected on minibatch |
| 5 | Comparison | C2 | 14 → 16 | 16 → 14 | 1 | Rejected on replay |
| 6 | Manager | C0 | 23 → 24 | 16 → 14 | 1 | Rejected on replay |
| 7 | Manager | C1 | 24 → 26 | 14 → 16 | 0 | Accepted as C3 |
| 8 | Manager | C2 | 20 → 19 | — | — | Rejected on minibatch |
| 9 | Comparison | C3 | 20 → 21 | 12 → 13 | 1 | Rejected on replay |
| 10 | Comparison | C0 | 24 → 25 | 12 → 15 | 1 | Rejected on replay |
| 11 | Comparison | C1 | 25 → 25 | — | — | Rejected on minibatch |
| 12 | Manager | C3 | 21 → 18 | — | — | Rejected on minibatch |
| 13 | Manager | C0 | 26 → 26 | — | — | Rejected on minibatch |
| 14 | Comparison | C3 | 24 → 24 | — | — | Rejected on minibatch |
| 15 | Comparison | C0 | 14 → 18 | 16 → 15 | 1 | Rejected on replay |
| 16 | Manager | C0 | 20 → 24 | 13 → 13 | 1 | Rejected on replay |
| 17 | Comparison | C0 | 18 → 16 | — | — | Rejected on minibatch |
| 18 | Manager | C3 | 22 → 21 | — | — | Rejected on minibatch |
| 19 | Comparison | C3 | 24 → 23 | — | — | Rejected on minibatch |
| 20 | Manager | C3 | 20 → 23 | 11 → 13 | 1 | Rejected on replay |
| 21 | Manager | C0 | 19 → 23 | 12 → 9 | 2 | Rejected on replay |
| 22 | Comparison | C2 | 22 → 18 | — | — | Rejected on minibatch |
| 23 | Comparison | C3 | 21 → 18 | — | — | Rejected on minibatch |
| 24 | Manager | C1 | 23 → 21 | — | — | Rejected on minibatch |
| 25 | Manager | C2 | 19 → 13 | — | — | Rejected on minibatch |

## Relationship to v3 and next steps

The earlier manager-only C8 scored **0.680 utility, 78.5% accuracy and eleven false matches**, versus v4 C3's **0.620, 76.5% and seventeen** on the same validation query set. The new method did not exceed the previous observed winner. However, this is not a controlled attribution of replay or comparison optimization: both changed, reflection instructions changed, and model responses vary. The unchanged seed's correctness differed on eleven of the same 200 queries between v3 and v4 (six improvements and five regressions); twelve changed outcome category.

Recommended next steps:

1. **Review the new false matches and recurrent replay veto cases.** Check whether “research lineage” is being mistaken for study identity, and whether the repeated veto cases have uncertain labels or variable model behavior. These findings are diagnostic; do not feed validation-specific case facts into proposal generation.
2. **Measure repeated paired outcomes for frozen prompts.** Use separate Alessandro cases to compare the seed, v3 C8 and v4 C3, reporting false matches as well as accuracy, utility and tokens. The existing MVP can provide an internal check but has only twenty new-study cases and has informed development.
3. **Evaluate the replay rule as its own experiment if necessary.** Repeated checks of suspected regressions may distinguish persistent losses from stochastic flips. Retain replay unless evidence supports a revised rule; do not infer that a zero-regression gate is optimal or harmful from acceptance counts alone.
4. **Keep component attribution explicit.** C1 already gives a comparison-only revision within this run. Further targeted comparisons should keep the partner prompt and evaluation cases fixed. Extra iterations alone will not resolve weak transfer evidence or noisy replay decisions.

No prompts, objective weights, replay thresholds or search priorities were changed during this analysis. No new live matcher or embedding calls were made.

## Source artifacts

- [Run summary](../.cache/study_matcher/prompt_optimization/runs/alessandro-hard-mix-1k-dual-replay-v4/optimization_summary.json)
- [GEPA candidates and lineage](../.cache/study_matcher/prompt_optimization/runs/alessandro-hard-mix-1k-dual-replay-v4/gepa_result.json)
- [Proposal acceptance and replay records](../.cache/study_matcher/prompt_optimization/runs/alessandro-hard-mix-1k-dual-replay-v4/proposal_decisions.jsonl)
- [Recorded hypotheses](../.cache/study_matcher/prompt_optimization/runs/alessandro-hard-mix-1k-dual-replay-v4/proposal_hypotheses.jsonl)
- [Per-case evaluations](../.cache/study_matcher/prompt_optimization/runs/alessandro-hard-mix-1k-dual-replay-v4/metric_evaluations.jsonl)
- [Selected manager prompt](../.cache/study_matcher/prompt_optimization/runs/alessandro-hard-mix-1k-dual-replay-v4/best_prompt.txt)
- [Selected comparison prompt](../.cache/study_matcher/prompt_optimization/runs/alessandro-hard-mix-1k-dual-replay-v4/best_comparison_prompt.txt)
- [Previous v3 analysis](alessandro_hard_gepa_v3_analysis.md)
