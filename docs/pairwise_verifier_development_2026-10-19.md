# Single-candidate verifier development

**Current default, 20 October:** [v3 uses all 166 actual comparison failures in training/validation](pairwise_gepa_all_failures_v3_2026-10-20.md). The previous policy of reserving them has been superseded for new runs. Older sections below document the prior versions.

**Cohort update:** new runs now use the [failure-enriched reconstructed v2 procedure](pairwise_gepa_reconstructed_cohort_2026-10-19.md), with 166 current comparison failures reserved. The inherited v1 dataset construction below is historical; v2 is the current `prepare`/`optimize` default.

Implemented 19 October 2026. This is an architectural experiment, not a demonstrated improvement. Historical list-based configurations and frozen C4/C1 prompts remain available.

## Contract and responsibilities

The manager retrieves and inspects studies, then calls `verify_candidate_study(study_id, rationale)` for each plausible candidate. The verifier sees one incoming publication, exactly one candidate study with its available publication evidence, a neutral identity question, and any applicable full-text evidence. Full text is disabled in this experiment. The manager's rationale does not instruct the verifier to reach a particular conclusion.

The output is `StudyVerification`: `same_study` (strict boolean), `insufficient_evidence` (strict boolean), `rationale`, `supporting_evidence`, `conflicting_evidence`, and `evidence_publication_ids`. A yes requires supporting evidence and sufficient information. An explicit no with sufficient information requires conflicting evidence. An uncertain no is distinguished from evidence of a different study. Citations must refer to publications actually in the input. Technical schema validation cannot establish whether a clinical argument is correct.

The new manager seed requires checking plausible alternatives, resolving multiple yes answers, and treating tool errors and insufficient evidence appropriately. The verifier no longer ranks candidates, emits compatible-study lists, or uses the previous automatic conflict veto. This change may reduce comparative context and may increase calls/tokens when several studies need checking; both must be measured.

## MVP check before the full sweep

```sh
cd /Users/kei/master_thesis && .venv/bin/python scripts/run_pairwise_pipeline.py --config matcher.alessandro-pairwise-mvp.toml --stage evaluate --run-id alessandro-pairwise-mvp100-20261019
```

This selects the existing 100-case Alessandro MVP (80 existing-study and 20 new-study queries), its original corpus/index prefix, and the new pairwise seeds. The isolated MVP config retains the pairwise task settings. The script checks the expected case count and saves the same diagnostics and pair-call artifacts. It does not prepare the GEPA cohort from these 100 cases. The dry-run passed; the initial live attempt stopped at the network sandbox before evaluation, and automatic approval review requires explicit approval for the 100-case payload to configured services.

## Stage 1: end-to-end 2,000-study evaluation

```sh
cd /Users/kei/master_thesis && .venv/bin/python scripts/run_pairwise_pipeline.py --stage evaluate
```

This uses the existing Alessandro 2,000-query sweep, new manager/verifier seeds, eight workers, and cached embeddings only. A cache miss fails rather than invoking a paid embedding service. It records ordinary matcher predictions, traces, token usage, latency, diagnostics and metrics. Additional artifacts are `pair_verifications.jsonl`, `pair_failures.jsonl`, and `pair_summary.json`. These record actual verifier calls, including errors, grouped by source study. Repeated calls are not independent observations.

Review end-to-end missed matches, wrong-study matches, false new-study decisions, retrieval/inspection gaps, and verifier false yes/no separately. A search failure with no verifier call cannot be learned directly by the verifier. Compare against the historical 2k results with paired source-study statistics, accounting for changed manager instructions and tools. This is a development comparison on previously inspected data, not an independent generalization test.

The script prints the next command with the actual run ID. Supplying the same `--run-id` uses the existing matcher resume behavior; do not change configuration or prompts midway through a run.

## Stage 2: freeze the pair dataset

```sh
.venv/bin/python scripts/run_pairwise_pipeline.py --stage prepare --sweep-run YOUR_COMPLETED_PAIRWISE_RUN_ID
```

The builder retains the existing withheld-76 comparison cohort's source-query membership and 800 training / 200 validation split. It creates one pair per source study: 400 positive + 400 negative training pairs, and 100 + 100 validation pairs. Positives pair a query with its reference study; negatives pair it with another study. Labels come from source membership, not the analyst's opinions.

Actual recorded calls from the new sweep supply evidence packets where possible. Training selection preferentially chooses a failed eligible call; validation selection is deterministic and does not use the observed output score. If no suitable call exists, the builder uses the corresponding frozen evidence packet and explicitly labels it `frozen_packet_fallback_unobserved_pair`. It does not claim this fallback was an observed verifier failure. Preparation prints coverage and origin counts for review before optimization.

The 76 reserved source studies are excluded as queries and candidates. Study grouping, binary membership labels, query uniqueness, incoming-publication masking, class balance, packet hashes and file hashes are checked. The source study split is retained; background candidates can overlap across splits. Source membership labels can contain ambiguity and are not clinical adjudication. The 2k sweep itself includes previously reserved studies, but their examples are not selected for this GEPA cohort.

## Stage 3: GEPA on the verifier only

```sh
.venv/bin/python scripts/run_pairwise_pipeline.py --stage optimize
```

Defaults: 10,000 metric-call budget, up to 50 proposals, minibatches of 32, replay of 32 previously successful cases with zero permitted correct-case regressions, analyst enabled, and high reasoning for both analyst and reflector. Only the verifier instruction is optimized. Neither model is asked to choose between manager and comparison prompts; its task is publication–study identity verification with the binary schema. The manager seed stays fixed.

The analyst uses observed training cases for the exact parent prompt, up to four failures and two successes. It can inspect the saved evidence and execution artifacts through the existing bounded, receipt-audited reader. It distinguishes false yes, false no, insufficient evidence, schema/citation errors and missing information; it must not interpret a no as proof of different identity when information is insufficient. Existing read/call limits remain, so this is not an unrestricted read of every repository file. Analyst completion is a procedural check, not a guarantee of correct reasoning.

Reflection receives the current instruction, objective/schema/error contract, minibatch case feedback, and the analyst report when available. Case feedback includes the input evidence, output, source-derived reference, score/errors and saved artifact pointers. Validation and reserved examples are not analyst training feedback. Reflection proposes a revised verifier instruction; ordinary GEPA acceptance/validation and replay determine whether it survives. Tokens for task evaluation, analyst and reflection continue to be recorded by the existing adapters/artifacts.

Utility is unchanged in spirit: +1 for a valid correct decision, 0 for a false no, −1 for false yes, invalid output/citations or execution failure. Report valid decision accuracy, precision, recall, specificity, balanced accuracy, utility, output validity, insufficient-evidence rate, tokens and latency. Precision is undefined if there are no yes predictions. Failure outputs count against accuracy/recall/specificity rather than silently disappearing. Accuracy of pair classification is distinct from end-to-end matcher accuracy.

After selection, perform a paired seed-versus-selected verifier evaluation on frozen evidence, then rerun the complete matcher with the selected verifier. Reused selection validation remains development evidence; the final Cochrane generalization corpus remains separate.

## Source and artifact pointers

- `matcher.alessandro-pairwise.toml`: isolated experiment configuration.
- `prompts/study_matcher/pairwise/manager_seed.txt`, `verification_seed.txt`: actual pipeline seed files.
- `src/study_matcher/pairwise_contract.py`: defaults, binary objective and error contract.
- `src/study_matcher/models.py`: `StudyVerification` schema and consistency checks.
- `src/study_matcher/agent.py`: single-study tool, evidence input, structured output and citation enforcement.
- `src/study_matcher/pairwise_dataset.py`: post-sweep cohort construction, provenance and validation.
- `src/study_matcher/pairwise_optimization.py`: binary scoring and evaluator; rejects obsolete list-schema instructions.
- `src/study_matcher/comparison_optimization.py`: GEPA reflection request, acceptance, provenance and paired evaluation dispatch.
- `src/study_matcher/comparison_feedback.py`: analyst prompt, artifact reader, receipts and binary-task adaptations.
- `src/study_matcher/comparison_analyst_model.py`: reasoning settings and usage capture.
- `src/study_matcher/failure_analysis.py`: native binary traces projected internally into existing diagnostic categories; projection is never the verifier output.
- `scripts/run_pairwise_pipeline.py`: evaluation, pair preparation and optimization commands.
- `tests/test_pairwise_verification.py`: contract, runtime, analyst/reflection, dataset and optimizer checks.

Artifacts live under `.cache/study_matcher/runs/<sweep-id>` and `.cache/study_matcher/comparison_optimization/{datasets,runs,evaluations}`. No live model calls were required for implementation verification; the 2k experiment has not been run by this change.
