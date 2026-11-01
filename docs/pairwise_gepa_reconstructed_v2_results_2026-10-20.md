# Binary comparison GEPA: reconstructed v2 results

Analysed 20 October 2026. Completed run: `alessandro-pairwise-reconstructed-v2-gepa`. This optimized only the standalone single-candidate verifier instructions. It did not optimize or execute the manager, evaluate the reserved 166 cases, or rerun the complete matcher.

## Selected result

**C3 was selected**, tied with C4 on validation utility. It is saved in the run's `best_prompt.txt`, hash `4a3e8aa55ab3369eded5c6b13c95211d218ba877c6c67026adb61e745b7c9123`.

| Metric on 200 selection-validation pairs | Seed C0 | Selected C3 |
|---|---:|---:|
| Valid decision accuracy | 191/200 = 95.5% | 192/200 = 96.0% |
| Identity-choice accuracy, ignoring output-validity errors | 96.0% | 96.0% |
| Utility | 0.945 | 0.955 |
| Positive-pair valid recall | 92% | 93% |
| Negative-pair valid specificity | 99% | 99% |
| False positive support | 1 | 1 |
| Missed positive pairs | 7 | 7 |
| Invalid output | 1 | 0 |
| Insufficient-evidence output rate | 2.5% | 3.0% |
| Mean case latency | 4.97 s | 4.45 s |
| Task tokens for this 200-case pass | 510,790 | 521,873 |

This is a small selection-set gain, not evidence that clinical comparison broadly improved. Valid accuracy rose by one case net, while identity-choice accuracy was unchanged. A single output-format difference can be sampling variation, especially because C3's output instructions retain the seed's citation rule.

### Paired cases

There were **190 retained correct cases, two fixes, one regression and seven persistent errors**.

| Publication suffix | Seed → C3 | Interpretation |
|---|---|---|
| 14041 | Invalid output → correct | Both chose yes. Seed cited `['P1,P2']` as one combined string; C3 cited a visible publication ID correctly. This is a citation-format fix, not recovered identity reasoning. |
| 41184 | Missed match → correct | C3 linked a psychoeducation protocol and a CBT results report using shared authors, first-episode population, design and outcome battery despite N=184 versus 177 and intervention-description differences. This is a fix against source labels; no independent clinical adjudication was performed. |
| 11369 | Correct → missed match | C3 became uncertain whether a PANSS cluster-analysis report (N=663) was a secondary analysis of a one-year effectiveness trial (N=684). Seed accepted it. This remains the report-versus-study issue that the revision aimed to address. |

Exploratory paired analysis on these reused selection cases: **+0.5 percentage points**, 95% paired percentile-bootstrap interval **−1.0 to +2.5 points**, exact two-sided McNemar **p=1.0**. Utility difference +0.010, interval −0.010 to +0.035. Bootstrap used 20,000 paired source-study resamples, seed 20261020. These post-selection statistics are descriptive, not an independent confirmatory test.

## Candidate progression

The run reached **50 GEPA iterations**, generating **43 reflection proposals**. Seven iterations skipped reflection because the parent minibatch was perfect. Of 43 proposals, 42 passed proposal validation and one failed response-field validation (`preserve`). Five passed minibatch improvement plus replay and received full validation, creating five retained candidates in addition to the seed.

Iteration numbers below follow the terminal display; `proposal_decisions.jsonl` stores zero-based iteration indices.

| Candidate | Iteration | Proposal | Parent | Validation correct | Utility | Main change |
|---|---:|---:|---|---:|---:|---|
| C0 | 0 | Seed | — | 191/200 | 0.945 | Original binary task instructions |
| C1 | 4 | 4 | C0 | 190/200 | 0.940 | Identifier/title linkage for sparse non-primary reports |
| C2 | 8 | 7 | C1 | 189/200 | 0.940 | Treat enrollment/analysis/subgroup counts as potential report variations |
| **C3** | **19** | **16** | **C0** | **192/200** | **0.955** | Prioritize identifiers and contextualize clinical/report variations |
| C4 | 28 | 24 | C0 | 192/200 | 0.955 | Additional treatment of sample sizes, communications and pharmacological variants |
| C5 | 34 | 29 | C4 | 189/200 | 0.925 | Broader program/derivative-report relationships; two false supports and two invalid outputs |

Candidates passing training gates can score worse on validation; acceptance is not promotion to best. C3 remained the selected best despite later proposals, and C4 did not establish superiority over C3. More permissive study/program relationships were not consistently beneficial.

Acceptance decisions: 34 without strict improvement, four rejected by replay and five passing replay. Replay used 32 training cases and disallowed previously-correct regressions on that replay set. It cannot guarantee preserving every prior success outside the sampled cases.

GEPA reported **4,752 metric calls** against a 10,000 budget, while the evaluator saved **4,575 actual evaluation records**. Record breakdown: 1,200 validation executions, 2,799 ordinary training executions and 576 replay executions. Logical engine accounting/cache handling and actual saved executions should not be treated as interchangeable; usage totals below come from saved execution records, not the larger logical count.

All **800 training query studies were observed across the run's prompts**. That does not mean each prompt saw all 800: C0 has 455 distinct recorded training cases and C3 446. The 200 validation cases were evaluated for every retained candidate. The run stopped at its iteration/proposal ceiling before exhausting the metric budget.

## Prompt change and risks

C3 replaces the seed's general evidence paragraph with three explicit priorities:

1. Give trial registration IDs, shared authors and unique study names/codes greater weight.
2. Treat dose, design, phase and population-granularity differences as possible report/phase/subset variations rather than automatic mismatch vetoes.
3. Avoid defaulting to insufficient evidence when clinical detail is sparse but strong identifiers are present.

The schema and output instructions remain intact. However, C3 removes the seed's explicit sentence that a possible explanation is not proof of identity. It also groups shared authors with high-certainty identifiers and uses the broader phrase “same underlying research program.” Shared authors or a common development program do not by themselves establish the same randomized cohort. Those are concrete risks to check on difficult negative pairs and through the full matcher.

The selected proposal's analyst recommendation cited training cases 33733, 18245, 23779 and 38341. Those are not the eleven specifically mined negative queries. This does not establish that known label conflicts had no indirect effect, but there is no basis to claim C3 learned a direct correction of all eleven negatives.

Recorded observations of flagged negatives remain mixed. C3 was still source-labelled false support on CHANGE 29605, WAIST 33232, iloperidone 18657 and Fenton 8761 when those cases were observed. Several of these are the very negatives the earlier review identified as likely/clear source-label conflicts. Do not call these four clinically wrong matches just because their source-reference utility is negative. Conversely, seed falsely supported the distinct MIDAS/ReCAP pair 29829, but C3 was not evaluated on that exact case in the saved records, so no repair can be claimed there. MK-8189 42526 was not evaluated under C0 or C3 in saved records; another candidate supplied overall run coverage.

## Analyst and reflection reliability

- 43 analysis reports: **41 complete**, **2 unavailable**.
- **39/43 investigations** passed the procedural completeness checks; 39 actionable findings were recorded.
- The two unavailable analyses (proposals 27 and 37) exhausted ten calls with invalid read/finish requests. Two complete reports (29 and 42) lacked an adequate no-change reason; their findings were withheld as appropriate.
- **106 analyst calls** and **43 reflection calls**. Both roles used high reasoning and 16,384-token output allowances, as saved in provenance.

These receipts establish protocol completion and evidence access, not clinical correctness. Normal minibatch feedback remained available when analysis was unavailable. No reserved study evidence was supplied for optimization. Full-text evidence remained disabled/empty.

## Token use

| Role | Input tokens | Output tokens | Total tokens | Reasoning tokens included in output |
|---|---:|---:|---:|---:|
| Task/verifier, 4,575 saved evaluations | 11,125,383 | 1,390,071 | 12,515,454 | 8 |
| Analyst, 106 calls | 3,512,823 | 464,513 | 3,977,336 | 367,041 |
| Reflection, 43 calls | 2,406,435 | 156,937 | 2,563,372 | 129,123 |
| **All roles** | **17,044,641** | **2,011,521** | **19,056,162** | **496,172** |

Analyst plus reflection consumed **6,540,708 tokens** (5,919,258 input and 621,450 output). Reasoning tokens are a subset of output tokens, not an additional chargeable count to add again. These are the saved Gemma usage fields, not estimates of tokenization or prices for another model. No paid embeddings were invoked.

## Interpretation and next step

The seed's 95.5% component score is not inconsistent with 84.2% in the complete matcher: positive reference candidates are supplied directly, the negative task has one supplied distractor, and comparison-primary failures were deliberately reserved. Most source failures retained in the 1,000-study cohort came from retrieval/inspection/execution, which the fixed-input task removes. Therefore this validation set has limited headroom and does not directly measure repair of the difficult 166 reserved comparisons.

**Keep C3 as the selected experimental candidate, not a proven replacement for deployment.** The next informative test is paired seed versus C3 on the **166 reserved historical verifier packets**, with repeated/interleaved evaluations and paired source-study analysis. Then test the complete matcher with its manager fixed and only the verifier prompt changed. A fresh paired validation repeat can also assess whether the one-case citation difference persists, but it remains reused development evidence.

There is no justification from this run alone for claiming improved end-to-end performance or launching a larger optimization budget. The known source-label findings remain applicable; the user chose to proceed with those labels, and no labels were changed during optimization or this analysis.

## Artifacts

- [Machine-readable analysis, all six prompts and paired case changes](pairwise_gepa_reconstructed_v2_results_2026-10-20.json)
- [Selected C3 prompt](../.cache/study_matcher/comparison_optimization/runs/alessandro-pairwise-reconstructed-v2-gepa/best_prompt.txt)
- [Optimization summary](../.cache/study_matcher/comparison_optimization/runs/alessandro-pairwise-reconstructed-v2-gepa/optimization_summary.json)
- [Selected proposal and exact reflection input](../.cache/study_matcher/comparison_optimization/runs/alessandro-pairwise-reconstructed-v2-gepa/proposals/016.json)
- [Selected proposal's analyst evidence reads and report](../.cache/study_matcher/comparison_optimization/runs/alessandro-pairwise-reconstructed-v2-gepa/analysis/016.json)
- [Label review](pairwise_label_review_2026-10-19.md)

Analysis was read-only with respect to optimization inputs, prompts and completed run outputs. No new model evaluations were launched.

## Comparison with the previous five-candidate comparison setup

Reference old run: `alessandro-comparison-v4-both-high-20261014-221321`, selected C1. Both experiments use 800 training / 200 selection-validation examples and high-reasoning analyst/reflection, but the actual examples and task/scoring contracts differ.

| Metric | Old seed | Old best C1 | Binary seed | Binary best C3 |
|---|---:|---:|---:|---:|
| Valid decision accuracy | 79.0% | 84.0% | 95.5% | 96.0% |
| Identity-choice / exact selection accuracy | 85.5% | 86.5% | 96.0% | 96.0% |
| Positive-case valid recall | 82% | 81% | 92% | 93% |
| Negative-case valid specificity | 76% | 87% | 99% | 99% |
| Output validity | 88% | 94.5% | 99.5% | 100% |
| Utility (different detailed scoring rules) | 0.600 | 0.725 | 0.945 | 0.955 |
| Mean comparison latency | 16.46 s | 16.46 s | 4.97 s | 4.45 s |
| Tokens for 200 validation examples | 3,190,513 | 3,030,091 | 510,790 | 521,873 |

Old optimization improved valid accuracy by 5 percentage points (ten net cases); binary improved by 0.5 point (one net case). Old exact selection improved by one point (two net cases); binary exact identity-choice accuracy did not improve. Old gains were also concentrated in output/execution reliability: 16 of its 19 fixes were invalid outputs or execution failures. Thus the old result was not an unequivocal clinical-reasoning improvement either.

These columns are descriptive, not a controlled cross-architecture statistical test. The old input contains five candidates and requires ranking/null selection, compatible/contradictory lists and dimension-level assessments. Binary requires yes/no and evidence for one candidate. Old validation includes 40 historically failed full-matcher queries; binary includes 26 and excludes a different union of comparison-primary sources. The old scoring also penalizes explicit contradiction of a reference candidate by −1; binary false no receives 0, whether definite or uncertain. The higher binary utility therefore cannot be attributed wholly to performance.

Per fixed example, binary evidence and output are smaller and faster. The complete manager may need multiple binary calls, so these per-example savings are not full-workflow savings. The existing 2k sweep comparison demonstrates this: old frozen C4/C1 scored 86.5% with 189.0 million tokens; new manager/binary seeds scored 84.2% with 219.8 million tokens. Binary C3 has not yet been tested end-to-end, and the manager seed changed between those historical runs. No causal architecture gain is established.

Old analyst/reflection totals were 9,084,305 tokens across 92 analyst + 50 writer calls, versus 6,540,708 across 106 analyst + 43 writer calls now. Different prompt lengths, evidence and search paths limit direct efficiency attribution.

Sources: [old v4 results](comparison_gepa_v4_results_2026-10-15.md), [old 2k frozen-pair results](frozen_pair_historical_evaluation_2026-10-19.md), [binary 2k seed results](pairwise_sweep2000_results_2026-10-19.md).
