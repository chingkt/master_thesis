# C/D rerun with repaired comparison interface — 23 October 2026

Runs: `binary-arm-c-luna-factorial-20261023T164818586270Z` and `binary-arm-d-luna-factorial-20261023T164818586270Z`, under `.cache/study_matcher/comparison_optimization/runs/`.

Same 200 training / 200 selection-validation pairs, frozen seed, high reasoning, 10 iterations, Gemma task model, full text disabled. C uses Gemma analyst/Luna reflector; D uses Luna for both. All 200 training cases were covered. Original results remain unchanged.

| Metric | C before repair | C rerun | D before repair | D rerun |
|---|---:|---:|---:|---:|
| Retry-exhausted execution records, all phases | 36 | 1 | 117 | 1 |
| Selected valid accuracy | 88.0% | 87.5% | 88.5% | 88.5% |
| Selected mean utility | .840 | .835 | .840 | .850 |
| Selected false positives | 8 | 7 | 9 | 6 |
| Selected missed matches | 16 | 17 | 14 | 16 |
| Selected validation execution failures | 0 | 1 | 0 | 1 |

The schema-copy failure clusters disappeared. The remaining C failure is validation query bibliographic_report:802: nonempty evidence claims with an empty citation list across all three attempts. D's remaining failure is validation query bibliographic_report:38779: the model repeatedly added the unsupported task field target_publication_id. These are retained errors; the metadata cleanup must not fabricate citations or indiscriminately drop task fields. C also had seven invalid-output records across all phases; D had two.

All ten saved analyst reports in each rerun completed their investigations. No proposal was rejected by the hidden-artifact deployment guard. D returned three unchanged proposals, which were correctly not treated as useful revisions. C admitted two candidates and selected proposal 007 (C2); D admitted one and selected proposal 002 (C1).

C's selected prompt adds an explicit citation whitelist/check. D's selected prompt emphasizes distinguishing study identity from report-level variation while requiring affirmative converging evidence. Both prompts remain component candidates rather than independently validated end-to-end winners.

## Seed-relative paired results

C: seed 86.0%/.830 utility to selected 87.5%/.835. Eleven fixes, eight regressions; accuracy delta +1.5 percentage points, exploratory 95% paired bootstrap interval [-3.0, +5.5]; utility delta +.005, interval [-.055, +.065]. Exact McNemar p=.648.

D: seed 85.0%/.820 to selected 88.5%/.850. Ten fixes, three regressions; accuracy delta +3.5 percentage points, interval [0, +7.0]; utility delta +.030, interval [-.020, +.080]. Exact McNemar p=.0923.

Intervals use 20,000 pair-level percentile bootstrap resamples, numpy default_rng seed 20261023. Validation selected the winner and is reused development data; results are exploratory and do not correct selection/multiple-comparison effects. D is promising but its seed-relative gain is not statistically conclusive. Different stochastic seeds/evaluation outputs and optimization trajectories prevent attributing before/after score differences solely to the interface fixes.

Historical A remains 89.0%/.865, but it used the pre-repair interface/instructions. It is not a controlled counterpart for the repaired C/D runs. These reruns do not show that Luna improves over Gemma-only, nor that a stronger paid reflector cannot help.

## Spending

Shared ledger increment for these reruns: **$0.3410612** (C $0.0718642; D $0.2691970). Ledger totals include calls absent from some saved per-analysis usage arrays; use ledger amounts for paid spending. Overall accounted spend is **$1.0138604**, leaving **$8.9861396** of the $10 shared ceiling. No halt flags or unknown charges. No new model calls were made during analysis.

Suggested next step: stop modifying evidence-judgment prompts solely from these validation results. Preserve the selected prompts, then compare them and a Gemma-only baseline under the same repaired runtime on a fixed evaluation schedule, with repeats to measure stochastic variability. An independent test is needed for generalization claims.

Machine-readable paired results: `luna_cd_repaired_rerun_2026-10-23.json`.
