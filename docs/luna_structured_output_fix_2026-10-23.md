# Structured-output failure diagnosis and repair — 23 October 2026

## What happened

A/B had zero execution_failure records from comparison retry exhaustion. Across all saved task phases, A had two invalid outputs and B three; those were separate citation-ownership errors. C had 36 retry-exhausted records, concentrated in two prompt versions: 31 under proposal 005 and five under proposal 003. D had 117, concentrated in proposals 003, 004, 005, 007 and 009. These are evaluation records, not unique studies.

The GPT-6 Luna reflector sometimes pasted the JSON Schema definition into replacement prompts. A/B generated no replacement prompt containing the literal schema `properties` block; C proposal 005 did, as did several D proposals. Gemma then copied schema headers such as `additionalProperties: false` and the schema `description` alongside genuine decisions. Pydantic correctly rejected these as extra fields; up to three repeated attempts exhausted the budget. This is schema/instance confusion, not evidence that the clinical decision itself was necessarily wrong.

C's other five failures involve genuine malformed evidence/citation output, including arrays of objects where strings are required and evidence claims with an empty citation list. They cannot safely be repaired by dropping fields or inventing citations.

Two additional interface issues were found: comparison retry trace collection hardcoded CandidateComparison, omitting StudyVerification tool-validation feedback; plain-text JSON failures did not receive explicit repair feedback from our normalization middleware. The text parser also surfaced nested-object errors instead of the more useful root decision error.

## Implemented fixes

- `src/study_matcher/agent.py`: remove only exact, type-matching copied root schema annotations (`additionalProperties`, `description`, `title`, `type`) before strict validation. Never drop unknown extras or alter decision/evidence values. A schema without real decision fields still fails. Applies to text JSON and a single correctly named structured-output tool call. Multiple/foreign tool calls are not normalized arbitrarily. Raw responses remain in traces.
- The same module now collects binary schema retry feedback, reports the most relevant validation error, and supplies concrete repair feedback for invalid plain-text JSON. Missing citations remain errors; no citations or clinical facts are synthesized.
- `src/study_matcher/comparison_optimization.py`: instruct the reflector not to paste JSON Schema definitions into replacement prompts; runtime supplies the schema separately.
- `src/study_matcher/comparison_feedback.py`: narrowly recognize the additional saved prohibitions involving gold/reference labels. Conditional or positive dependence on hidden artifacts is still rejected. C proposal 007 and D proposals 001/002 now pass the prompt-error gate offline; they remain unevaluated proposals, not promoted candidates.

## Offline evidence of impact

No API calls were made. `scripts/audit_saved_comparison_output_recovery.py` applies the repaired parser to the saved model attempts, choosing the first valid saved response without consulting the reference label. It then scores that response using the unchanged binary labels and citation checks. Originals are untouched.

| Arm | Original retry-exhausted records | Valid outputs recovered | Correct recovered decisions | Remaining failures |
|---|---:|---:|---:|---:|
| A | 0 | 0 | 0 | 0 |
| B | 0 | 0 | 0 | 0 |
| C | 36 | 31 | 28 | 5 |
| D | 117 | 117 | 104 | 0 |

C's other recovered decisions comprise two missed matches and one false positive. D's comprise nine missed matches and four false positives. Recovering a valid answer is not automatically recovering a correct answer.

All failures were in training optimization evaluations, not the selected winners' validation runs. Consequently, no direct correction to the already selected best scores is justified: C remains 88.0% and D 88.5% on their saved validation evaluations.

### Would the fixes improve optimization?

For C, proposal 005's saved minibatch total rises from -31 to 27, still below its parent's 28. Proposal 003's five failures remain unrecoverable. The known output repairs alone therefore do not turn C's rejected candidates into minibatch winners. Relaxing the false-positive validator also makes proposal 007 eligible, but no task outputs for its actual proposed prompt exist, so its performance is unknown.

For D, rescoring the same saved responses changes two proposals from minibatch losers into potential winners:

| Proposal | Parent total | Original candidate | Repaired candidate |
|---|---:|---:|---:|
| 004 | 30 | 29 | 31 |
| 007 | 26 | -21 | 29 |

These prompts would need replay and full validation before acceptance or promotion. Other repaired D minibatches still lose or tie: proposal 003 becomes 25 versus 26; 005 becomes 27 versus 28; 009 becomes 25 versus 25. Early acceptance would change subsequent GEPA feedback/prompts, so the saved trajectory cannot establish the eventual winner or final accuracy after the fix.

The evidence supports substantially improved output reliability, especially in D, and a plausible opportunity for better D optimization. It does not establish an improved selected validation score for C or D. Do not add recovered training successes to the 200-case validation numerator.

## Verification and artifacts

138 tests passed across `test_pairwise_verification.py`, `test_deployment_prompt_validation.py`, `test_comparison_optimization.py`, and `test_study_matcher.py`. Coverage includes native tool/text outputs, exact metadata cleanup, rejected unknown/altered metadata, absent decision values, retained citation validation, multiple/foreign tool calls, explicit retry feedback, and the existing real-GEPA wiring tests with fake models.

Machine-readable per-record recovery and minibatch counterfactuals: `docs/luna_output_recovery_audit_2026-10-23.json`.

Reproduce without any API calls:

```bash
cd /Users/kei/master_thesis && .venv/bin/python scripts/audit_saved_comparison_output_recovery.py
```

The four-arm historical results and GEPA states have not been rewritten. A future comparison should run each arm under the same repaired transport and validator if the goal is a controlled model-role comparison.
