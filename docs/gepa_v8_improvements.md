# GEPA v8: evidence grounding, proposal checks and replay

Implemented 11 October 2026 after the [v7 on/off analysis](alessandro_analyst_on_off_v7_analysis.md). These changes address observed optimization weaknesses; they do not establish a higher matcher accuracy. Full optimization has not been launched.

## Analyst evidence attribution

The analyst now receives evidence with explicit scope: manager-visible, reference-only, or mixed diagnostic material. Reference study membership stays accessible for diagnosing failures, but it is explicitly identified as an answer label rather than a candidate tool response.

A new `visible_evidence` section extracts an inspection ledger directly from the saved `get_candidate_study` responses. It lists the publication IDs actually returned for each study, deduplicates repeated inspections, includes compact query/publication excerpts, the final decision, and search actions. It never reconstructs candidate publication membership from reference labels. Full inspection evidence remains accessible.

Findings now declare `evidence_basis` and `visibility_claims`. A claim that a study inspection showed particular publications is checked against that actual ledger. The original v7 proposal-64 mistake—claiming the masked incoming publication appeared in the candidate's publication list—is rejected. Actionable findings need manager-visible citations for every supporting case. Reference-only or explicitly uncertain findings cannot remain actionable. The prompt writer is instructed to use only actionable findings when justifying a change.

These checks validate structured evidence attribution, not every natural-language causal assertion. An analyst can still misinterpret legitimate clinical evidence. Citation validity and high model confidence do not establish factual correctness. The saved tests and live checks must not be interpreted as elimination of hallucinations.

## Reading and preservation of successes

Every selected case, including successful controls, automatically receives both a compact diagnostic overview and manager-visible evidence. Together these use at most one third of the configured reading allowance. The two-thirds remainder is available for model-requested reads.

Overviews omit the large coverage-warning checklist, reducing the risk of treating an unmet coverage preference as an established failure cause. Read receipts identify evidence scope and whether the section is complete. Excerpts identify themselves as excerpts. Successful-control exposure is recorded separately from requested detailed reads; automatic inclusion does not prove the model fully analyzed it.

The existing `full_trace` named section now starts at the complete execution result, avoiding the outer repeated prompt/query preamble. `raw_trace` retains access to that full envelope. `inspections`, `query`, `retrieval`, `decision`, and advanced JSON-pointer access remain available. No artifact access has been removed.

Citation validation errors now identify the specific finding/case and list already available visible-evidence receipts. A live check showed that generic error messages caused Gemma to repeat an invalid citation unchanged. The more specific feedback allowed a subsequent check to complete.

## Report normalization

The remaining saved v7 schema failures are recoverable without inventing findings:

- Missing `preserve` or `uncertainties` becomes an explicitly logged empty list. This means no preservation/uncertainty claim was supplied; it does not manufacture one.
- Missing `prompt_actionable` becomes **false**, never implicitly true.
- Equivalent text/list forms and boolean text are normalized conservatively. Invalid citations, fabricated publication visibility and malformed substantive fields still fail.
- All normalizations remain recorded. Legacy v6/v7 report fixtures remain readable; newly generated reports use the stricter v3 evidence protocol.

## Prompt proposal checks

Before matcher evaluation, proposals are rejected if they are unchanged apart from whitespace, change only a single `is/was/are/were` token, repeat a previously proposed prompt with the same fixed partner, copy recognizable case-specific identifiers from feedback, or introduce the invalid decision name `create_existing`.

The filter is intentionally conservative: high textual similarity alone is not a rejection. Small changes to negation, numeric search depth, evidence requirements or tools can be meaningful and remain eligible. Identifier checks cover recognizable patterns, not arbitrary semantic memorization.

The raw proposed prompt, quality-check reasons and token-difference measures are saved. Rejection retains the parent; it does not silently rewrite the proposal. GEPA still counts the loop iteration, and parent minibatch evaluation may already have occurred; this is not a claim that rejected proposals consume zero engine budget.

An offline check of the 183 saved v7 proposals flags:

| Arm | Saved proposals | Flagged |
|---|---:|---|
| Off | 91 | 8 unchanged/whitespace-only; 1 tense-only |
| On | 92 | 1 copied trial-ID example; 1 invalid decision name |

See the [saved proposal audit](gepa_v8_saved_proposal_audit.json). This audit does not rerun GEPA or predict the counterfactual score trajectory.

## Replay from the first proposal

Replay prioritizes earlier fixes and successes, then fills unused slots with other training examples. Selection balances expected existing/new decision classes where the available pool permits. Historical fixes retain priority, so exact balance is not guaranteed when their class distribution is skewed.

This removes the first-iteration exemption when the replay history was empty. Both parent and challenger are evaluated freshly on the selected controls; the current minibatch and validation/test cases remain excluded. If no other training examples exist, enabled replay rejects the proposal instead of silently skipping the check.

Replay still requires non-decreasing aggregate utility and at most the configured number of newly incorrect decisions (zero for this experiment). Calls are charged to GEPA's budget, including reserving enough for the candidate's full validation. Reports record class counts, fresh control IDs and prior fixes. Accepted replay fixes also enter the preservation pool.

The next run uses **32-case minibatches and 32-case replay**, versus 8/16 in v7. This increases evaluation work and can reject more proposals under stochastic inference; it is a planned tradeoff, not a guarantee of progress. Utility and its weights are unchanged.

## Clean seed and configuration

The [v8 seed](../prompts/study_matcher/manager_v8_seed.txt) derives from v6's selected C1. One contradictory sentence was corrected: a blanket ban on identifiers in matcher output is replaced by permission to return the tool-visible study/publication IDs required by the schema. Search policy is unchanged. [Seed provenance](../prompts/study_matcher/manager_v8_seed.provenance.json) records the source and hashes.

The manager-only contract check now tolerates line wrapping, preventing an identical contract from being appended twice merely because whitespace differs. The new seed resolves to a single contract without modification.

The prepared dataset and index hashes match the previous run. The next command supplies optimizer overrides, so there is no need to change the data configuration, prepare again, re-index, or generate new embeddings. The comparison subagent and full-text tool remain disabled; the manager still performs direct study comparison. Cochrane is untouched.

The [readiness manifest](gepa_v8_readiness.json) records the effective seed, input/source hashes and intended settings. Multiple runtime and evaluation changes are bundled, so a v8-versus-v7 score difference will not isolate the contribution of the analyst alone.

## Verification

Regression coverage includes actual saved v7 visibility evidence, all three previously unavailable final response shapes, the tense-only winner, identifier copying, preservation of meaningful small edits, first-proposal balanced replay, budget charging, split isolation, manager-only contract idempotence and GEPA integration with fake models.

Live Gemma checks reuse six saved training cases, with **no new matcher or embedding calls**. The first network-restricted attempt made no successful model calls. The first connected check exposed insufficiently specific citation-repair feedback and did not finish a valid report. After that feedback repair, two development checks completed in five calls each. They still produced hypotheses requiring evaluation; neither checked matcher accuracy. One later packet-assembly correction is covered by the execution/inspection regression test. These are development smoke checks, not an estimated population completion rate.

Artifacts are under `.cache/study_matcher/development_checks/artifact-analyst-v8-visibility*`. Test results and verification usage are recorded in the readiness manifest.

## Run

From the repository root, paste this single command. The timestamp avoids collisions with existing run directories.

```bash
.venv/bin/python matcher.py optimize-prompt \
  --config matcher.alessandro-manager-only.toml \
  --run-id "alessandro-manager-analyst-v8-$(date +%Y%m%d-%H%M%S)" \
  --seed-prompt prompts/study_matcher/manager_v8_seed.txt \
  --components manager \
  --analyze-failures \
  --reflection-minibatch-size 32 \
  --regression-replay-size 32 \
  --budget 26000
```

The iteration cap remains 100. The 26,000 budget is a metric-evaluation ceiling, not a dollar budget or guaranteed usage. Gemma usage and cached embeddings follow the existing configuration.

After completion, compare seed versus winner on paired cases, inspect class-wise regressions and actual behavior, and repeat evaluation of frozen finalists before promotion. Independent Alessandro evaluation is still required for a generalization claim; keep Cochrane reserved. Larger minibatches and these repairs do not remove stochastic selection noise or make the reused 200-case optimization-validation set independent.
