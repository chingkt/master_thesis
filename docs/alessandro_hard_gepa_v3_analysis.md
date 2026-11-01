# Alessandro hard-mix GEPA evidence run: analysis

Run: `alessandro-hard-mix-1k-evidence-v3`; source files are in `.cache/study_matcher/prompt_optimization/runs/alessandro-hard-mix-1k-evidence-v3/`. The analysis below uses exact candidate hashes and paired validation query IDs.

## Result and interpretation

The selected prompt is candidate C8, proposed at iteration 12 from C1. On the 200-case development validation set, its weighted utility rose from 0.600 (seed) to 0.680 and exact assignment accuracy from 148/200 (74.0%) to 157/200 (78.5%). The candidate fixed 12 seed errors and introduced three new errors; 145 cases were correct under both prompts and 40 remained wrong under both. Of the 12 fixes, six were missed existing studies and six were false matches. The three regressions were two missed existing studies and one false match. Two other cases changed from wrong-study assignments to missed existing studies: their utility improved, but they remain errors.

These are observed development-set results. GEPA selected C8 using this same validation set, so even a paired interval computed here does not have nominal 95% coverage for future cases. The cohort deliberately contains 55 seed failures from the source sweep among 200 validation cases. The old v1 candidate validation scores suffered from cache contamination and are not a valid comparison. A separate paired check on the existing 100-study MVP, followed by final Cochrane evaluation after freezing the system, is needed to assess transfer.

All 15 candidates have exactly 200 unique validation metric records; 4600 recorded calls equal the GEPA count. The split-prefixed IDs prevented the earlier cache collision. The v3 seed and the v1 seed used the same prompt, config, and 200 validation IDs, yet 15 individual case outcomes differed between those seed evaluations (v1: 149 correct; v3: 148). Temperature zero therefore did not yield identical runs. The observed C8 gain should be checked with repeat paired evaluations before attributing it confidently to wording.

## Seed versus selected candidate

| Metric | Seed C0 | Selected C8 | Difference |
|---|---:|---:|---:|
| Weighted utility (+1 correct, 0 missed existing, −1 other error) | 0.600 | 0.680 | +0.080 |
| Exact assignments | 148/200 (74.0%) | 157/200 (78.5%) | +9 (+4.5 points) |
| Existing-study accuracy | 64/100 | 68/100 | +4 |
| New-study accuracy | 84/100 | 89/100 | +5 |
| False matches on new-study cases | 16/100 | 11/100 | −5 |
| Wrong existing-study assignment | 12 | 10 | −2 |
| Missed existing study | 24 | 22 | −2 |
| Execution failures | 0 | 0 | 0 |
| Mean search calls | 2.585 | 3.510 | +36% |
| Mean explicit candidate-detail calls | 1.250 | 1.695 | +36% |
| Median latency | 29.35 s | 38.19 s | +8.84 s (+30%) |
| Mean latency | 31.27 s | 39.78 s | +8.51 s (+27%) |
| Total model tokens over these 200 cases | 11.61m | 20.50m | +76% |

A class-stratified paired bootstrap over these 200 validation cases (20,000 resamples, fixed random seed) yields a descriptive 95% interval of +1.0 to +8.5 percentage points for exact accuracy and +0.025 to +0.140 for weighted utility. These intervals are exploratory because candidate selection used the same cases. They do not replace an untouched evaluation.

## Candidate trajectory

GEPA accepted 14 of 25 proposals after local 32-case comparisons; 11 proposals were rejected. Fourteen accepted proposals were evaluated on all 200 validation cases, but acceptance did not imply a validation gain. C8 was the highest utility candidate. Later candidates did not exceed it. The 800 training cases were covered; replay was configured off (`regression_replay_size=0`), so there is no across-iteration training regression check in this run. All 25 reflection outputs had valid structured hypotheses.

| Candidate | Iteration | Parent | Validation utility | Exact accuracy | False matches | Wrong assignments | Missed existing | Execution failures |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 | 0 | — | 0.600 | 148/200 | 16 | 12 | 24 | 0 |
| C1 | 1 | C0 | 0.650 | 150/200 | 11 | 8 | 30 | 1 |
| C2 | 3 | C1 | 0.655 | 152/200 | 11 | 10 | 27 | 0 |
| C3 | 4 | C1 | 0.640 | 150/200 | 13 | 8 | 28 | 1 |
| C4 | 6 | C0 | 0.620 | 148/200 | 14 | 10 | 28 | 0 |
| C5 | 7 | C1 | 0.675 | 156/200 | 11 | 9 | 23 | 1 |
| C6 | 8 | C3 | 0.675 | 157/200 | 11 | 10 | 21 | 1 |
| C7 | 9 | C5 | 0.660 | 154/200 | 13 | 9 | 24 | 0 |
| C8 | 12 | C1 | 0.680 | 157/200 | 11 | 10 | 22 | 0 |
| C9 | 17 | C8 | 0.660 | 153/200 | 11 | 9 | 26 | 1 |
| C10 | 18 | C5 | 0.665 | 156/200 | 12 | 10 | 21 | 1 |
| C11 | 19 | C8 | 0.625 | 150/200 | 15 | 9 | 25 | 1 |
| C12 | 20 | C2 | 0.635 | 150/200 | 13 | 9 | 27 | 1 |
| C13 | 21 | C2 | 0.630 | 153/200 | 15 | 11 | 20 | 1 |
| C14 | 24 | C9 | 0.675 | 155/200 | 12 | 7 | 25 | 1 |

C1 added search expansion when initial routes showed incompatible candidates. C8 kept that search strategy and added explicit inspection of a plausible study before `create_new`. On its own minibatch, the C8 proposal fixed two cases and broke none (score 17→19); on full validation, it scored 0.680 versus its parent C1 at 0.650. This is an association, not proof of mechanism: generation varies between runs, and C8 also fixed false matches even though its stated hypothesis mainly targeted missed existing studies.

## Paired case changes

| Validation query | Seed outcome → C8 outcome | Seed subtype → C8 subtype |
|---|---|---|
| `query:bibliographic_report:1277` | false_match → correct | comparison_false_support → — |
| `query:bibliographic_report:9989` | false_match → correct | comparison_false_support → — |
| `query:bibliographic_report:44770` | missed_existing_study → correct | target_not_inspected → — |
| `query:bibliographic_report:7591` | missed_existing_study → correct | relevant_search_route_not_called → — |
| `query:bibliographic_report:13125` | missed_existing_study → correct | manager_rejected_supported_target → — |
| `query:bibliographic_report:33201` | correct → missed_existing_study | — → manager_rejected_supported_target |
| `query:bibliographic_report:18822` | false_match → correct | comparison_false_support → — |
| `query:bibliographic_report:35858` | false_match → correct | comparison_false_support → — |
| `query:bibliographic_report:31933` | missed_existing_study → correct | relevant_search_route_not_called → — |
| `query:bibliographic_report:41186` | wrong_study_assignment → missed_existing_study | relevant_search_route_not_called → target_not_inspected |
| `query:bibliographic_report:17970` | false_match → correct | comparison_false_support → — |
| `query:bibliographic_report:3598` | missed_existing_study → correct | relevant_search_route_not_called → — |
| `query:bibliographic_report:40398` | correct → false_match | — → comparison_false_support |
| `query:bibliographic_report:1252` | wrong_study_assignment → missed_existing_study | insufficient_search_depth → insufficient_search_depth |
| `query:bibliographic_report:5210` | false_match → correct | comparison_false_support → — |
| `query:bibliographic_report:39393` | missed_existing_study → correct | relevant_search_route_not_called → — |
| `query:bibliographic_report:41075` | correct → missed_existing_study | — → relevant_search_route_not_called |

Among the remaining 43 C8 errors, automatic diagnoses identify 11 missing relevant search routes, nine uninspected targets, nine cases of unsupported comparison support, and seven rejected supported targets; one target was not retrieved at all. These are automatic trace classifications, not adjudicated causes. They show both manager behavior and comparison quality still need attention.

## Cost, limits and next check

The optimizer stopped at the configured 25-proposal limit after 4600/8000 metric calls. The run logged 2.41m reflection input tokens and 19,448 reflection output tokens. The reported USD estimate is zero because Gemma rates are configured as zero and no new embeddings were billed in this optimization stage; compute time and hardware load remain substantial. Full-text calls and regression replay calls were zero. No reviewed training-case notes were provided.

The selected prompt contains a potentially confusing sentence that forbids putting “case identifiers, aliases, or case-specific facts” in its reasoning or output, while its goal requires a matched study ID and visible publication IDs. Inspect this wording before deployment. It also mandates `get_candidate_study` for plausible candidates even though `compare_candidate_studies` already loads details and counts as inspection; that may add avoidable calls. These are hypotheses from the prompt and tool contract, not proven explanations for the observed latency increase.

The next decision should use a frozen C8 and a paired seed/C8 run on the separate 100-study Alessandro MVP with no prompt selection on its results. Report exact accuracy, false matches, missed existing studies, weighted utility, latency, tokens and the paired case changes. Because the MVP informed earlier agent development, treat it as an internal replication check. Repeat runs if practical to measure run variability, then freeze the architecture/prompt before the later Cochrane MeSH generalization test.
