# Comparison GEPA v4: analyst and reflection both high

Completed run: `alessandro-comparison-v4-both-high-20261014-221321`. Analysis date: 15 October 2026. This report uses saved artifacts; no new model calls were made.

For the changes leading to this result since Monday, 12 October, see the [12–16 October development chronology](comparison_subagent_weekly_progress_2026-10-16.md), covering the dataset, analyst repairs, reasoning experiments, paired statistics and frozen-prompt handoff.

## Selected prompt and search

Proposal 005 became C1 and remained selected. Seed SHA: `90c7c90fcc660871489f6a46829865d3a571527e75aa3e7e7db77f8dbc8b6a0e`; selected SHA: `cd2148fe45b98b9e7d4a71ccc8f3e082b1d9d1af972337bff4f400174b5d5a7a`.

The change is confined to output instructions: a candidate may be selected or included in compatible_study_ids only if none of its dimension assessments have a conflict judgment. All original evidence-comparison instructions remain. The analyst's proposal-005 recommendation explicitly suggested this veto for candidates with conflicting sample size/duration despite other support. The writer adopted it. This demonstrates feedback flow, not proof that the diagnosis or universal rule is correct.

Proposal 005: minibatch utility sum 17→23 over 32 cases; replay 24→28 over 32, with zero correct-to-incorrect regressions. It then improved full development-validation utility and became C1.

Fifty proposals: 37 no strict minibatch improvement, 13 entered replay, 12 replay rejections and one pass. No recorded proposal-quality rejection. Twenty-eight proposals used the seed as parent; 22 used C1. No later proposal was promoted. All 800 training cases were observed. Recorded evaluations: 4,041; GEPA metric accounting: 4,432. The run reached the proposal limit, not the 10,000 metric-call budget. No embedding calls.

## Validation results

The same existing dataset was used: 800 training and 200 development-validation cases. Reserved 76 source studies remain excluded; no independent test was evaluated.

| Metric | Seed | C1 |
|---|---:|---:|
| Valid correct decisions | 158/200 (79%) | 168/200 (84%) |
| Exact selection accuracy | 85.5% | 86.5% |
| Mean utility | 0.600 | 0.725 |
| Target-present recall | 82% | 81% |
| No-match specificity | 76% | 87% |
| False-support rate | 4.5% | 4.0% |
| Valid-output rate | 88% | 94.5% |
| Invalid outputs | 14 | 5 |
| Execution failures | 10 | 6 |
| Missed matches | 4 | 9 |
| Reference-candidate rejections | 5 | 4 |

The improvement is concentrated in no-match cases and output reliability. Exact selection improves only two cases; valid correct decisions improve ten. Recall falls one point, so this is not evidence of better recovery of true matches.

Paired correctness: 19 fixed cases and nine regressions. Of the fixes, nine were previously invalid outputs and seven execution failures; two were false support and one a reference rejection. The regressions were four execution failures, three reference rejections, one false support and one missed match. Sixteen of nineteen fixes concern output/execution reliability; single-call variability remains a plausible contributor.

## Exploratory paired statistics

Recomputed from aligned saved validation cases with 20,000 paired bootstrap replicates stratified by target presence (100/100), RNG seed 20261015:

- Accuracy difference +5 percentage points; percentile 95% interval [0, +10] points.
- Utility difference +0.125; percentile 95% interval [+0.025, +0.225].
- Exact two-sided McNemar test on 19 fixes versus nine regressions: p=0.0872.

These are exploratory statistics on reused selection data. The utility interval excludes zero in this retrospective calculation, but does not correct for optimizer selection or repeated reuse. Accuracy does not provide a clear conventional p<0.05 result. Neither establishes independent generalization or a causal benefit of high reflection reasoning. Saved details: [paired statistics](comparison_gepa_v4_paired_statistics_2026-10-15.json).

## Analyst and reflection operation

All 50 writer calls explicitly used high effort and reported nonzero reasoning tokens. Writer provider usage: 4,266,049 input tokens; 179,071 completion tokens, including 146,017 reasoning tokens.

All 50 analyst reports completed; 46 passed investigation requirements and had an actionable finding. Analyst calls: 92. Analyst provider usage: 4,169,651 input tokens; 469,534 completion tokens, including 378,157 reasoning tokens. A procedurally actionable finding is not independently adjudicated clinical truth.

Combined analyst and writer: 8,435,700 input plus 648,605 completion tokens = 9,084,305 total tokens. Reasoning is already included in completion tokens. Task evaluation usage is additional. V3 had no promoted challenger; v4 found one, but different stochastic evaluations and search paths prevent attributing the difference solely to reflection reasoning.

## Interpretation and next step

Keep C1 as the selected experimental prompt, not an independently validated replacement. Its absolute conflict veto can amplify erroneous conflict assessments: differences in cohort size, trial phase or outcome focus may be compatible with study identity. The unchanged seed cautions against such judgments, but the new veto depends on the model applying that caution correctly. The writer called regression risk minimal; the observed nine validation regressions and lower recall warrant a more cautious interpretation.

Next: freeze seed and C1, perform repeated paired evaluations on identical packets to quantify execution variability, and assess evidence sufficiency/reference ambiguities in regressions. Prefer fresh, uninspected Alessandro cases for a stronger generalization estimate. Reserved historical failure cases require a prepared/adjudicated evaluation and represent a selected difficult subset, not population accuracy. Keep Cochrane for the eventual external generalization stage. Do not adjust scoring or accept this result as a confirmatory test after inspecting these outcomes.

## Artifacts

Run root: `.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v4-both-high-20261014-221321/`

- [Selected prompt](../.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v4-both-high-20261014-221321/best_prompt.txt)
- [Summary](../.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v4-both-high-20261014-221321/optimization_summary.json)
- [Winning proposal and exact reflection exchange](../.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v4-both-high-20261014-221321/proposals/005.json)
- [Winning proposal's analyst evidence](../.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v4-both-high-20261014-221321/analysis/005.json)
- [Replay decisions](../.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v4-both-high-20261014-221321/proposal_decisions.jsonl)
