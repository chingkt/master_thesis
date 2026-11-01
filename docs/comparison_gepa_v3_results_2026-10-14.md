# Comparison GEPA v3: high-reasoning analyst

Run: `alessandro-comparison-v3-analyst-high-20261013-201227`.
Analysis date: 14 October 2026. This is an analysis of saved artifacts; no new model calls or implementation changes.

## Outcome

No proposal was promoted. The selected prompt is byte-hash-identical to the seed (`90c7c90fcc660871489f6a46829865d3a571527e75aa3e7e7db77f8dbc8b6a0e`). Only the seed received full validation evaluation; no challenger reached it. This is failure to find an acceptable improvement under the configured gates, not proof that all proposed prompts are worse on the full dataset.

| Metric | Seed and selected prompt |
|---|---:|
| Validation cases | 200 |
| Valid correct decisions | 157 (78.5%) |
| Exact selection accuracy | 83.5% |
| Mean utility | 0.600 |
| Target-present recall | 80% |
| No-match specificity | 77% |
| False-support rate | 4% |
| Valid-output rate | 89% |

Validation outcomes: 157 correct, 11 execution failures, 11 invalid outputs, 8 false support, 6 missed matches, 7 reference-candidate rejections. Ten invalid outputs violated candidate citation scope; one had an uncited dimension claim. All eleven execution failures exhausted the three-attempt structured-output allowance. An inspected trace included a malformed tool name, nested evidence arrays, and subsequent empty tool-call responses; this example does not establish the exact mechanism of all eleven failures.

The same seed scored 83% in v2 analyst-off and 81% in v2 analyst-on. Its 78.5% here is measured before analyst-driven prompt changes, so cannot be attributed to the analyst worsening the prompt. Inference/backend variability and output failures need investigation. Cross-run percentages are not a controlled estimate of analyst benefit.

## Search and replay

Dataset unchanged: 800 training cases (400 target-present/400 absent) and 200 development-validation cases (100/100); reserved 76 historical comparison-failure source studies excluded. All 800 training cases were observed. Recorded evaluation rows: 4,264; GEPA metric accounting: 5,128. Fifty proposals were attempted, below the 10,000 metric-call ceiling. No embeddings were called.

- 23 decisions recorded no strict minibatch improvement. This includes two proposals rejected before meaningful new-prompt evaluation: proposal 16 had invalid JSON escaping, and proposal 33 failed case-specific identifier checks.
- 27 proposals improved their minibatch and entered 32-case paired replay.
- All 27 failed the zero-regression replay rule.
- Replay utility decreased for 16, increased for 9, and tied for 2.
- Across replay there were 70 correct-to-not-correct regression events: 41 invalid outputs, 14 execution failures, 8 missed matches, 5 reference rejections and 2 false support. These are events across proposals, not 70 unique studies.
- All proposals branched from the seed. There was no accepted sequence accumulating fixes.

Selected examples (utility sums over 32 cases; proposal numbering starts at 1):

| Proposal | Minibatch before → after | Replay before → after | Lost successes |
|---|---|---|---:|
| 1 | 15 → 19 | 19 → 23 | 1 invalid output |
| 6 | 23 → 31 | 29 → 31 | 1 missed match |
| 21 | 21 → 23 | 24 → 29 | 2: reference rejection and missed match |
| 50 | 19 → 27 | 24 → 28 | 1 invalid output |

These are promising local results, not validated winners. Replay deliberately favors prior successes and is not a random population estimate. Increasing iteration count alone is unlikely to address a gate that rejects every proposal with any lost success, especially with stochastic output failures.

## Analyst

High effort was configured separately from task and reflection writer, with protocol v5, ten-call maximum and 150,000-character read allowance.

- 50/50 reports parseable and complete in status.
- 47/50 passed investigation requirements and supplied one procedurally actionable finding each.
- 90 analyst calls, zero recorded read-request errors.
- Provider-reported totals: 4,768,979 input tokens; 435,162 completion tokens, including 349,150 reasoning tokens. Total 5,204,141 tokens. Reasoning tokens are already included in completion tokens. These totals exclude task evaluation and reflection writing.

For comparison, historical v2 analyst-on produced 24/50 complete reports, 26 unavailable reports, and only one actionable finding, using 232 calls. The present pipeline is operationally much more reliable, but multiple interface and model-setting changes occurred; this does not isolate a causal benefit of high reasoning.

Clinical correctness is not guaranteed by the evidence-access checks. Recommendations include recurrent citation-scope reinforcement, stricter conflict handling, and softer handling of subset/follow-up differences. Some overgeneralize: proposal-29 analyst advice equates a project describing several trials with those trials; proposal-31 analyst advice says never to use sample-size differences as a conflict. Neither is a universally justified identity rule. Some recommendations still refer to analyst-derived fields such as `allowed_ids` or `candidate_publication_ids`; task-visible dependencies need checking beyond the existing textual filter. The writer does not necessarily reproduce the analyst recommendation verbatim (for example, proposal 31 ultimately focuses on citation isolation).

The current audit verifies reliability and representative reasoning weaknesses; it does not clinically adjudicate every analyst assessment.

## Recommended next steps

1. Inspect and fix structured-output reliability with representative saved failures; do not silently drop invalid citations or convert them into correct decisions. Re-evaluate the frozen seed to establish repeat-run variability.
2. Keep replay, but evaluate a replacement for the absolute zero-loss gate: use paired net utility, a predefined false-support constraint, and repeated checks for ambiguous regressions. Predefine rules before a fresh optimization; do not retroactively promote these proposals.
3. Add the proposed training-only dataset contract and evidence-quality context to the analyst. Require counterevidence and distinguish insufficient evidence/reference ambiguity from a prompt-fixable error.
4. Compare analyst variants on the same frozen training cases. Better completion rates alone do not prove better diagnoses or final accuracy.
5. After selecting frozen prompts, conduct paired evaluation on the same cases with uncertainty estimates. Current validation is reused selection data; reserved or fresh evaluation is needed for a stronger performance claim.

No seed-versus-selected statistical test is informative here: they are the same prompt and the summary reuses the same 200 observations. No new independent test was conducted.

## Artifact pointers

Run directory: [v3 run](../.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v3-analyst-high-20261013-201227/).

- [Summary](../.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v3-analyst-high-20261013-201227/optimization_summary.json)
- [Proposal and replay decisions](../.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v3-analyst-high-20261013-201227/proposal_decisions.jsonl)
- [Evaluation records](../.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v3-analyst-high-20261013-201227/metric_evaluations.jsonl)
- [Analyst reports and exact exchanges](../.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v3-analyst-high-20261013-201227/analysis/)
- [Proposals and writer inputs](../.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v3-analyst-high-20261013-201227/proposals/)
- [Provenance](../.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v3-analyst-high-20261013-201227/provenance_manifest.json)
