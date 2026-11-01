# Arm C GPT-6 Luna pilot — 23 October 2026

Run: `.cache/study_matcher/comparison_optimization/runs/binary-arm-c-luna-20261022T222933Z`.

Binary comparison component only; full text disabled. Gemma task evaluations and analyst; GPT-6 Luna reflector, high reasoning. Training: 200 pairs (100 positive/100 negative; historically 28 missed matches, 5 false positives, 167 correct). Selection validation: 200 source-study-disjoint pairs, 100 positive/100 negative. Previously inspected development data; no independent test.

## Results

| Metric | Seed | Selected candidate C1, proposal 004 |
|---|---:|---:|
| Correct and valid | 169/200 (84.5%) | 176/200 (88.0%) |
| Mean utility | 0.810 | 0.840 |
| Positive recall | 75% | 84% |
| Negative specificity | 94% | 92% |
| False positive pairs | 6 | 8 |
| Missed matches | 24 | 16 |
| Invalid output | 1 | 0 |

Use valid_decision_accuracy here: seed exact_selection_accuracy is 85%, but includes one invalid cited output with the correct binary decision. That invalid decision receives negative utility and is not counted as a valid success.

Paired validation changes: 13 fixes and 6 regressions. Exploratory 95% paired percentile bootstrap intervals (20,000 resamples, numpy default_rng seed 20261023, pair as sampling unit): accuracy difference +3.5 percentage points [-0.5, +7.5]; utility difference +0.030 [-0.030, +0.085]. Exact two-sided McNemar p=0.1670684814453125. Both intervals include zero. Selection occurred on this same validation set, so intervals are descriptive and do not correct winner selection bias.

This does not establish that a paid reflector outperforms Gemma: the historical Gemma-only experiment used a larger training pool and a longer optimization budget. A matched Gemma-only control is needed.

## Optimization and prompt

Ten reflection proposals were generated. Only proposal 004 passed minibatch and replay and entered validation as C1; candidate_count=2 includes the seed. Its minibatch utility total improved from 29 to 31; replay passed. Proposals 002, 006 and 008 improved the minibatch but failed replay. Other proposals did not improve or failed proposal validation. All 200 training pairs were covered. There are 1,115 saved evaluation records; GEPA reports 1,296 metric calls. These are distinct counters, not numbers of unique studies.

The selected prompt explicitly weighs reporting-level differences against positive identity evidence. Different sample sizes, statistical results, titles and publication years are not automatic vetoes. However, a hypothetical subset/follow-up/reporting-stage explanation is not affirmative linkage; material core-study conflicts remain evidence against identity. This improves recall while introducing two additional false positives on validation.

## Cost and quality limitations

Ten Luna reflection calls: 542,102 input and 36,433 output tokens, accounted $0.0724267 (7.24 cents). Gemma calls are unpriced locally. Shared experiment spend including both earlier checks is $0.2925623; remaining $9.7074377. No paid embeddings.

The analyst produced reports for all ten proposals; proposal 009 had investigation_complete=false and no actionable finding. Proposal 001 failed reflection response validation, and proposal 009 was unchanged.

Proposal 007 exposed another false positive in the narrow deployment guard: “Do not use insufficient_evidence as a gold label...” was interpreted as dependence on hidden labels. It was rejected; this result has not been retroactively altered. The earlier fix covered direct prohibitions such as “Do not use reference labels,” but not this construction.

There were 36 saved task records with structured-output retry exhaustion and three citation violations across training/replay/validation. These technical failures can obscure prompt-quality comparisons and should be investigated before scaling. The winner itself has valid outputs on all 200 validation cases.

## Key artifacts

- `optimization_summary.json`: seed/best metrics and coverage.
- `best_prompt.txt`: selected C1 prompt; SHA256 `90d36935e675e8dee53b897965ed1c6dbaae83e339a6d047ea350b10e010c185`.
- `proposals/004.json`: winning proposal, full reflection input/output and usage.
- `proposal_decisions.jsonl`: minibatch and replay decisions.
- `analysis/`: analyst reports and read receipts.
- `metric_evaluations.jsonl`: saved per-case outputs and errors.

No further model calls were made during this analysis.
