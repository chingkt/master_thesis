# Gemma/Luna four-arm pilot — 23 October 2026

The matched small pilot did not demonstrate a benefit from replacing Gemma optimizer roles with GPT-6 Luna. Gemma-only produced the highest selected validation utility and valid accuracy. This is one exploratory optimization replicate per arm, not a definitive model ranking.

All arms used the same frozen seed SHA `d7f344c9a627f6f57091e5949ec5df477241cfae9e6686871a4286aae12b3956`, 200 training pairs (33 historical failures, 167 successes), the same 200 validation pairs, high reasoning for optimizer roles, 10 iterations, 32-case minibatches, 32-case replay, 4,000 metric-call maximum, binary Gemma task evaluations, and full text disabled. Arm C is the earlier completed run; A/B/D were run sequentially afterward. Source hashes for the key evaluator, feedback and transport modules match across the experiment artifacts.

| Arm | Analyst / reflector | Valid accuracy seed → selected | Utility seed → selected | Selected false positives / missed matches | Paid run cost USD |
|---|---|---:|---:|---:|---:|
| A | Gemma / Gemma | 86.5% → 89.0% | .840 → .865 | 5 / 17 | 0 |
| B | Luna / Gemma | 85.0% → 85.0% | .825 → .825 | 5 / 25 | .1501247 |
| C | Gemma / Luna | 84.5% → 88.0% | .810 → .840 | 8 / 16 | .0724267 |
| D | Luna / Luna | 84.5% → 88.5% | .810 → .840 | 9 / 14 | .2301122 |

All four selected outputs had 100% validity on their saved 200-case validation evaluations. B retained the seed; A/C/D selected revised prompts. A/C/D improvements emphasize weighing reporting differences (sample sizes, years, authors and outcomes) against affirmative evidence of study identity. The paid-role winners recover more matches but also produce more false positives than A, reducing their utility.

Arm A's winner was proposal 002 (first accepted candidate), C's proposal 004, and D's proposal 008. A admitted three new candidates, B two, C one and D one; admitting a candidate does not imply it beats the seed on validation. All 200 training pairs were covered in each run.

## Statistical interpretation

Within-arm paired results, valid correctness as endpoint:

| Arm | Fixes / regressions | Accuracy change | Exploratory paired 95% interval |
|---|---:|---:|---:|
| A | 9 / 4 | +2.5 pp | -1.0 to +6.0 pp |
| B | 0 / 0 | 0 | Same saved seed evaluation, not a repeat measurement |
| C | 13 / 6 | +3.5 pp | -0.5 to +7.5 pp |
| D | 14 / 6 | +4.0 pp | -0.5 to +8.5 pp |

Direct selected-prompt comparison against A: C is -1.0 pp (95% interval -4.5 to +2.5 pp), D is -0.5 pp (-4.5 to +3.5 pp). Their utility differences versus A are both -.025; intervals include zero. B is -4 pp in this observed comparison (unadjusted exact McNemar p=.0386), but this is not a confirmatory paid-analyst effect: winner selection, multiple comparisons and one stochastic run per arm preclude that interpretation.

Identical seed prompts scored 84.5%–86.5%, showing evaluation variability on the same cases. Larger improvements from a lower seed baseline do not establish better optimizer quality. Validation selected these winners and was previously inspected development data, not an independent test. No end-to-end matcher run or generalization evaluation occurred.

Intervals use 20,000 paired percentile bootstrap resamples of the 200 validation pairs; numpy default_rng seed 20261023. Exact McNemar is two-sided binomial. Machine-readable run paths and paired counts are in `luna_four_arm_pilot_results_2026-10-23.json`.

## Cost and technical limitations

Four optimization runs together cost **$0.4526636** in the shared SQLite ledger. Including earlier interface checks, total recorded spend is **$0.6727992**, leaving **$9.3272008**. Ledger amounts include all settled calls, including those absent from per-analysis usage subsets. In B, the ledger records 37 paid analyst calls/$0.1501247, whereas the saved per-analysis usage arrays cover only 34/$0.1404566. Use the ledger for cost, not the incomplete subset. Other run receipt totals reconcile. No ledger halt flags or unknown charges were present.

Structured-output retry exhaustion produced 36 execution-failure records in C and 117 in D, versus none categorized as execution_failure in A/B. These are saved failed task records, not unique study counts. Some candidate prompt changes therefore introduce technical incompatibility with the fixed Gemma task; a poor candidate score is not always a biomedical reasoning failure. Invalid-output records were A=2, B=3, C=3, D=2 across all phases.

The analyst completed a full investigation on 9/10 proposals in A/B/C and 10/10 in D. A's remaining report was unavailable; B/C had an incomplete investigation. The deployment-artifact validator still rejected one C proposal and two D proposals. C's known rejection was a false positive for a prohibition mentioning a gold label. Do not retroactively treat rejected proposals as evaluated improvements.

## Recommended next step

Preserve the four results and their selected prompts. Investigate the residual validator false positives and structured-output failure clusters using saved artifacts before another optimization run. Then compare the fixed selected prompts on identical repeated evaluation schedules (and an appropriate independent cohort when available), rather than choosing optimizer models from these small selected-validation differences. A stronger paid reflector remains an untested hypothesis: Luna results do not establish what GPT-6.1 Sol would do.

No new model calls were made for this analysis.

## Follow-up: output-interface repair

See `luna_structured_output_fix_2026-10-23.md` and `luna_output_recovery_audit_2026-10-23.json`. Offline recovery validates 31/36 C failures and 117/117 D failures without model calls, mostly by removing exact schema annotations copied into decision JSON. Selected validation scores above are unchanged; two rejected D proposals become potential minibatch winners under the repaired parser and still require replay/validation. The historical numbers must not be interpreted as a comparison under the repaired interface.
