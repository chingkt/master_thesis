# GPT-6 Sol four-arm pilot — 24 October 2026

Run suffix `sol-factorial-20261023T220221157900Z`, under `.cache/study_matcher/comparison_optimization/runs/`. A remains Gemma/Gemma; B Sol/Gemma; C Gemma/Sol; D Sol/Sol. Paid model was exactly gpt-6-sol, not gpt-6.1-sol. Fixed Gemma task evaluator; same frozen seed and 200 training/200 selection-validation pairs, high reasoning, 32-case minibatch/replay, full text disabled. Arms A/C/D completed ten proposals; B stopped after eight completed proposals because its next maximum-cost reservation did not fit its arm allowance.

| Arm | Status | Seed valid accuracy → selected | Seed utility → selected | Incremental paid USD |
|---|---|---:|---:|---:|
| A | Completed | 86.0% → 87.0% | .840 → .845 | 0 |
| B | Incomplete budget stop | 86.0% seed best so far | .830 seed best so far | 1.8669420 |
| C | Completed | 85.0% → 86.0% | .820 → .835 | 1.3347700 |
| D | Completed; retained seed | 85.5% → 85.5% | .830 → .830 | 3.4705500 |

For B, two proposed candidates reached validation before the stop. Their saved results were 85.5%/.820 and 86.0%/.825, both below the seed's .830 utility. This is a provisional observation, not a completed/published optimization summary. Do not compare B as if it received the same completed optimization budget as A/C/D.

Costs above come from the shared ledger increments, preserving previous usage. This batch cost $6.672262. Overall spend including prior runs/checks is $7.6861224, leaving $2.3138776 globally. B's cumulative arm usage is $2.0170667/$2.50; it stopped early because the remaining allowance could not cover the next conservative reservation, not because it had actually spent $2.50. No unknown charges or global halt flag. The $8 warning flag was set when accounted usage plus temporary reservations crossed $8; final settled usage subsequently fell below that threshold.

## Performance and statistics

A selected proposal 002, emphasizing that N/arm/metadata variation must be weighed against core study identifiers and clinical evidence. C selected proposal 008, prioritizing specific shared study anchors before report-level discrepancies. D admitted no new candidates; all proposals failed to improve the minibatch or were unchanged. A admitted two candidates; C one. B admitted two before its stop. Training coverage reached all 200 cases in A/C/D.

Paired within-run validation results (20,000 percentile bootstrap samples, pair as unit, numpy default_rng seed 20261024):

- A: five fixes, three regressions; accuracy +1 pp, 95% interval [-1.5, +4.0] pp; utility +.005, interval [-.035, +.045]; exact McNemar p=.727.
- C: nine fixes, seven regressions; accuracy +1 pp, interval [-3.0, +5.0] pp; utility +.015, interval [-.040, +.070]; exact McNemar p=.804.
- D: seed retained; no distinct selected prompt to compare. Its zero difference is reuse of the same seed evaluation, not proof of equivalence under repeated inference.

These are exploratory selection-validation results; selection bias, repeated inspection, multiple comparisons, one optimizer replicate per arm and model variability preclude confirmatory conclusions. The identical seed varied between 85% and 86% valid accuracy. No independent test or end-to-end matcher evaluation occurred.

No evidence here shows GPT-6 Sol improves optimization over Gemma or the earlier Luna pilots. The larger model did not produce a better observed selected validation result. This does not prove model capacity is irrelevant or that no future paid-model setup can help; B is incomplete and optimization/task randomness remains material.

## Output reliability

Zero execution_failure records in all four arms, including the partial B run: the previous structured-output failure clusters did not recur. Invalid-output records across all phases were A=5, B=1, C=7, D=1, primarily citation violations that remain correctly penalized. No completed proposal was rejected by the hidden-artifact validator. A/C had one unavailable analyst artifact each alongside completed reports; D completed all ten saved investigations.

## Recommendation

Preserve the prompts and results and avoid extending paid optimization merely to seek a favorable validation score. The next informative work is analysis of remaining clinical/evidence errors and optimization acceptance/replay behavior, followed by a fixed, paired evaluation of selected prompts with repeated task inference where appropriate. An independent cohort is needed before generalization claims. B should remain explicitly incomplete; do not automatically raise its allowance or reset the ledger.

Machine-readable paired counts/intervals: `gpt6_sol_four_arm_results_2026-10-24.json`. No additional model calls were made during this analysis.
