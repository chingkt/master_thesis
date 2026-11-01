# Pairwise GEPA audit before the first full run

**Review completed:** [all 21 pairs have now been assessed](pairwise_label_review_2026-10-19.md). Findings: 3 clear conflicts, 5 likely conflicts, 10 supported negatives and 3 unresolved. The user elected to proceed with exploratory GEPA on the unchanged labels. The earlier recommendation to review before running is retained below as audit history.

Audit completed 19 October 2026. **Only the standalone comparison/verifier prompt is optimized.** The manager does not run during these component evaluations. Technical checks pass offline, but dataset label review is recommended before launching the full optimization. No live model requests were sent during this audit and no source labels were changed.

## Scope and interface verified

`optimize_comparison` loads the binary manifest, dispatches to `PairwiseEvaluator`, and passes only `verification_seed.txt` as GEPA's `seed_candidate`. The writer can update only `current_candidate`; additional components are rejected. Task execution calls `execute_comparison` with one query publication and one candidate, not `run_query` or the search tools. No manager prompt is passed to task execution, analyst or reflection.

The task packet has exactly `identity_question`, `query_publication`, `candidate_study` and `targeted_full_text_evidence`. Output is the strict `StudyVerification` schema. The scalar booleans, support/conflict requirements and visible publication citations are checked. Citation validity does not prove that the cited evidence supports the clinical claim.

The analyst receives only observed training cases for the exact parent prompt hash, with the latest observation per example. The index can exceed the current minibatch; starting selections are up to four failures and two successes. The read service provides the complete prepared input, query, single candidate, output, errors, technical diagnostics, execution and separately labelled source reference through a paged interface. It does not have arbitrary filesystem/repository access. Read receipts, coverage requirements and requested-read/call limits are enforced.

Reflection receives the current prompt, objective, binary schema, outcome counts, bounded minibatch evidence/output/error feedback and filtered actionable analyst findings. It does not receive all 800 complete packets every iteration. Truncation is explicit. When the analyst cannot finish or justify a finding, ordinary feedback remains usable; a complete report is not a guarantee that the clinical reasoning is correct.

The task itself never sees the source answer, diagnostics, analyst recommendations or GEPA scoring feedback. Analyst reference labels are feedback for prompt development, not extra task-time evidence. Deployment-dependent instructions using `reference_same_study` are rejected. Tests verify that validation, reserved and different-parent evidence cannot enter the analyst reader, and reflection rejects non-training feedback.

## Corrections made during the audit

1. **Citation rejection was misclassified.** A task answer rejected for citing a study ID was being treated as `execution_failure`, and the analyst intentionally disallows infrastructure failures as grounds for clinical changes. It now receives `invalid_output` with `citation_outside_candidate_evidence`, allowing a specific technical citation fix. Utility stays −1. Historical completed-run artifacts are not rewritten.
2. **Rejected answer audit.** The original rejected structured answer is retained in the execution trace. The manager still receives an error envelope, not an accepted yes/no answer. The evaluator can inspect the raw rejected output and distinguish clinical selection agreement from citation validity.
3. **Old schema vocabulary.** Binary feedback now uses `reference_same_study`; reference-only reads use boolean `same_study`, rather than legacy `reference_best_study_id` / `best_study_id`. Analyst/reflection instructions use the actual `identity_question` field and a single-candidate read example.
4. **Evidence completeness in reflection.** Bounded binary feedback now includes the neutral question and explicitly bounded targeted-full-text evidence in addition to query/candidate excerpts. Full text is currently disabled, so this field is empty in the active cohort; the input contract remains honest if it is populated later.

## Verification evidence

**50 relevant tests passed** across pairwise verification, reconstruction and comparison optimization. Added tests cover:

- Runtime citation rejection through to deterministic technical feedback, retaining the rejected answer.
- A technically justified citation recommendation reaching reflection through a complete, receipt-checked analyst report without claiming a clinical mechanism.
- Attempts to read validation, reserved and older-parent training cases; only current-parent training evidence is available.
- The real installed GEPA engine accepting a controlled improvement, running full validation and exporting the best standalone binary prompt, with scripted task/reflection models.
- Prompt checks against evaluator-only reference dependencies.

These are meaningful contract/integration checks with scripted models, not a live Gemma assessment and not evidence that a generated prompt will improve clinical accuracy. Earlier live sweeps establish that the new binary schema runs on the configured endpoint; this audit did not recheck endpoint availability or model reasoning quality.

The optimization dry-run passes. Epoch-shuffled minibatches support coverage, but proposal/budget settings do not guarantee that every training case is evaluated before a budget stop. Inspect the recorded `training_coverage` after the run; the configured upper bounds are not a completed-coverage claim.

## Dataset audit: structural validity versus clinical labels

All 1,000 packets pass file/packet hashes, source-membership consistency, incoming-publication masking, reserved source/publication exclusions and source-query split checks. The 166-case reserved archive passes its own hash and source-coverage checks. The earlier inherited cohort and historical run artifacts remain preserved.

Source-membership labels are not automatically reliable clinical identity labels. A screen over all 1,000 inputs found:

| Review signal | Training | Validation |
|---|---:|---:|
| Missing incoming abstract | 66 | 12 |
| No candidate-publication abstract available | 70 | 13 |
| Negative pair with highly similar publication titles (ratio ≥0.85) | 8 | 2 |
| Negative pair sharing explicit trial registration in supplied text | 1 | 0 |

The explicit registration conflict is **`query:bibliographic_report:42526` versus candidate `NCT03055338`**. Its incoming abstract explicitly describes phase 2a study NCT03055338, and the supplied candidate carries that identifier. The source dataset assigns them to different study groups. This is a strong source-label review trigger; do not assume the verifier should learn to reject them merely because the source clusters differ.

All eleven mined hard negatives also merit source-grouping review. In particular, the reciprocal Think App pairs, CHANGE, QUEST, WAIST and the Fenton economic comparison share substantial study-specific descriptions. These observations do not adjudicate the pairs; some may concern genuinely separate cohorts or primary/extension distinctions. The audit does not silently relabel them.

Combining the eleven mined negatives with the eleven automated screening cases yields **21 distinct review pairs**, because the shared-registration case belongs to both lists. The machine-readable review queue contains IDs, names, titles, pair label, mining reason, shared registrations and screening flags. High title similarity alone is not evidence of a false label, and absence of a flag does not establish correctness.

## Recommendation

Do not interpret the earlier “ready” command as an unconditional data-quality endorsement. The prompt scope, interface and feedback path now pass the offline technical checks. Review the 21 flagged pairs, decide how source grouping should map to the thesis's underlying-study definition, and explicitly correct or exclude genuinely ambiguous labels before spending a full GEPA budget. Then use a small training-only live analyst/reflection check to establish actual model behavior before the full run. No additional reserved performance evaluation is needed to perform this label-quality review.

No full optimization command is recommended anew by this audit, and no optimization was launched.

## Pointers

- [Machine-readable audit and 21-pair review queue](pairwise_gepa_preflight_2026-10-19.json)
- [Binary scorer](../src/study_matcher/pairwise_optimization.py)
- [Task runtime and rejected-output trace](../src/study_matcher/agent.py)
- [Evaluator and reflection](../src/study_matcher/comparison_optimization.py)
- [Analyst prompt, reader and bounded feedback](../src/study_matcher/comparison_feedback.py)
- [Contract and integration tests](../tests/test_pairwise_verification.py)
- [Cohort construction](pairwise_gepa_reconstructed_cohort_2026-10-19.md)
