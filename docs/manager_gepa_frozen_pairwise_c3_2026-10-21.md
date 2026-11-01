# Manager optimization with frozen pairwise C3

Prepared 21 October 2026. This is a new manager-only experiment after the binary comparison restructuring.

## What is frozen and what changes

The pairwise manager used in the completed 2k sweeps was the unoptimized seed at `prompts/study_matcher/pairwise/manager_seed.txt`. The historical optimized manager C4 belonged to the older multi-candidate comparison interface and is not the manager used in these pairwise runs.

The comparison prompt is now preserved byte-for-byte at `prompts/study_matcher/frozen/comparison_pairwise_v3_c3.txt`, with provenance and limitations in the adjacent JSON. SHA-256: `b9851403d0c76424d968fb544cb9c6d8c117c4c0bcf73785c0019f65c106feba`. This freezes an experimental component; it does not assert that C3 is generally superior or change runtime defaults.

GEPA receives the manager and comparison prompt bundle, but its module selector returns only `manager`. Each candidate is evaluated through the complete matcher: real search, inspection, fixed-C3 verification calls, and final manager decision. It cannot revise C3 or any tool implementation. The runner verifies the frozen file against its recorded hash before starting. Existing integration tests verify that all task evaluations and the selected/resumed bundle preserve the frozen comparison text.

## Dataset

Use the exact source-query split of `alessandro-pairwise-all-comparison-failures-1k-v3`: 800 training studies and 200 selection-validation studies. The manager receives full-matcher publication queries and the full retrieval corpus, not the already-supplied single-candidate packets used in verifier optimization.

| Split | Existing-study queries | New-study queries | Total |
|---|---:|---:|---:|
| Training | 400 | 400 | 800 |
| Selection validation | 100 | 100 | 200 |

The source cohort contains all 166 historically mined comparison failures and 834 successful controls. These are previously inspected development cases. The source-study split is disjoint; both retrieval indexes retain the original sweep corpus, with runtime query masking. This preserves retrieval conditions and is not a claim that every contextual candidate publication is disjoint across splits.

The new preparation copies the sweep's original study and publication profiles exactly. It does not refresh identifiers, relabel cases, add reference targets or reconstruct simplified evidence. The expected final decision comes from the original full-matcher query, not `expected_same_study` for a selected binary pair. Manifest hashes preserve source data, split inputs, frozen verifier and starting manager. Split eligibility is audited before optimization; all intended cases must be eligible.

Configuration: `matcher.alessandro-main-pairwise-c3.toml`.

Prepared dataset: `.cache/study_matcher/prompt_optimization/datasets/alessandro-manager-frozen-pairwise-c3-1k-v1`.

## Objective and comparison

Keep the established utility unchanged:

- Correct existing assignment or correct create-new: +1.
- Missed existing study (incorrect create-new): 0.
- False match, wrong existing assignment, execution failure or invalid prompt: −1.

Track exact final accuracy, existing-study accuracy, new-study accuracy, false matches, wrong assignments, missed existing studies, execution failures, tool usage and tokens separately. A utility gain need not mean an accuracy gain.

On the fresh 2k full-matcher runs, seed comparison utility was **0.817**: (1702−32−30−6)/2000. C3 comparison utility was **0.797**: (1712−61−43−14)/2000. Thus C3's small accuracy gain came with a worse weighted full-workflow result. Manager optimization should be evaluated against the same manager seed **with C3 fixed**; it is not enough to beat the older seed-comparison system on a reused subgroup.

Full-matcher C3 already achieved 700/800 on the training-source queries and 174/200 on the validation-source queries in the completed sweep. GEPA will reevaluate its own seed in its prepared indexes; these historical counts are context, not guaranteed repeat scores or scores to inject into GEPA.

Retain the winner unchanged and compare final outcomes on the same cases with paired bootstrap intervals and exact McNemar tests. Selection-validation statistics remain exploratory. The other 1,000 sweep queries can provide an additional development check but are not a fresh independent test; preserve Cochrane for planned external generalization.

## Analyst and reflector

Both use the existing high-reasoning setup, with 16,384 maximum output tokens. GEPA proposes manager changes based on observed training cases only. The analyst receives actual trace artifacts, publication/reference evidence, search/inspection/verification events, automatic diagnoses, and code-calculated counts within its bounded interface. Reference membership is explicitly distinguished from evidence actually observed by the manager. No validation feedback is passed to the analyst or reflector.

The manager reflection context already describes the binary `StudyVerification` contract and `verify_candidate_study`, including one candidate per call, uncertainty, errors, and resolving multiple yes responses. Failure guidance states that comparison errors are fixed-component limitations; manager revisions may improve search, independent inspection, and handling of results, but cannot alter the verifier or invent unavailable evidence.

A preflight fix in `src/study_matcher/optimization_analysis.py` adds pairwise `verify_candidate_study` tool events to the analyst's comparison section. It previously filtered tool-execution events only for the old `compare_candidate_studies` name. Start/completion events and the actual binary tool output are now available together. This does not make private subagent input visible to the deployed manager: trace evidence must still be interpreted with its original actor and visibility.

Useful source pointers:

- `scripts/run_manager_frozen_pairwise_c3.py`: preparation, hashes, eligibility, cached-only indexing and launch.
- `src/study_matcher/prompt_optimization.py`: evaluator, manager-only selector, replay and result artifacts.
- `src/study_matcher/optimization_feedback.py`: objective, tool contract, failure scope and bounded evidence.
- `src/study_matcher/optimization_analysis.py`: analyst artifact interface, counts and evidence receipts.
- `src/study_matcher/optimization_strategy.py`: reflection proposal instructions and recorded hypotheses.

## Configuration and usage

Minibatch 32; regression replay 32 with zero tolerated previously-correct replay regressions; metric budget 10,000; configured iteration/proposal ceiling 50; eight workers; training-coverage requirement enabled. Replay is a bounded preservation check, not a guarantee of no regressions elsewhere.

Recorded usage includes task evaluations, analyst calls and reflection calls. Full-matcher evaluations can use far more tokens than supplied-pair evaluations because they run multiple manager/search/verification steps. No live run was launched during preparation.

Prepare or validate locally without networking:

```bash
.venv/bin/python scripts/run_manager_frozen_pairwise_c3.py --prepare-only
.venv/bin/python scripts/run_manager_frozen_pairwise_c3.py --check-only
```

Launch from the repository:

```bash
.venv/bin/python scripts/run_manager_frozen_pairwise_c3.py
```

The runner creates a timestamped run ID, builds/audits split indexes, and starts optimization. Missing embeddings cause an error rather than a paid API call. Qdrant and Gemma must be reachable for this command; it is not a local-only check. Existing runs are preserved.

Local validation: **75 tests passed** across `tests/test_matcher_optimization_analysis.py` and `tests/test_matcher_prompt_optimization.py`, including the new pairwise analyst reader test and existing real-GEPA/fake-model frozen-comparison integration test. Dataset preparation and the no-network check both succeeded. Live index eligibility and Gemma connectivity have not been checked in this preparation.
