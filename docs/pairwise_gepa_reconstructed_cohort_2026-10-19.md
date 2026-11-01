# Repeating the original failure-enrichment procedure for the binary verifier

**Pre-run audit:** [technical checks and label review](pairwise_gepa_preflight_2026-10-19.md) found feedback issues, now fixed, and 21 pairs requiring source-label review. The command below documents execution; review these labels before a full run.

Prepared 19 October 2026 from completed sweep `alessandro-pairwise-sweep2000-v1`. This replaces the inherited v1 cohort as the default for new pairwise GEPA runs. It preserves the old artifacts and does not rerun any models during preparation.

## Procedure and counts

The previous list-based experiment used all 275 original sweep failures plus 725 successful source studies, reconstructed comparison evidence, then withheld 76 comparison-labelled failures and replaced them. This experiment repeats the principles using current sweep outcomes and the single-candidate binary task:

1. Start from the current 2,000 source queries and 316 final failures.
2. Reserve all **166 current `comparison_failure` source studies** for later comparison-only evaluation. Retain the previous 76-study exclusion too. There are 30 overlapping sources, so **212 unique study sources** are excluded from optimization queries and candidate evidence.
3. Keep every remaining eligible final failure: **141 studies**. The exclusions remove 175 of the 316 failures, leaving 104 missed-existing, 24 wrong-study, 11 execution and two false-match outcomes. These historical full-matcher outcomes do not prove the reconstructed pair will fail.
4. Fill the cohort with **859 successful source studies**, for **1,000 total**. Eleven of the 141 eligible failures contain an incorrect positive verifier call and end in wrong-study assignments; include these as explicit hard-negative training pairs. Their automatic primary diagnoses are nine candidate-inspection and two search-orchestration failures, so they are outside the reserved comparison-primary group. They are not additional cases and are not successful manager recoveries.
5. Reconstruct fixed evidence from the same archived publication/study profiles and saved retrieval audits. Insert the reference study for a positive pair even when retrieval missed it. Use a retrieved distractor for a negative pair; for the eleven training hard negatives use the incorrectly accepted candidate. All available linked publication metadata is supplied, excluding the incoming and reserved publications. No full text is invented.
6. Use one pair per source study and a deterministic **800 training / 200 selection-validation** split, balanced by binary pair label. Hard negatives are training-only. The remaining failures are stratified across splits; the rest are successful controls.

| Split | Positive pairs | Negative pairs | Historical full-matcher failures | Historical full-matcher successes |
|---|---:|---:|---:|---:|
| Training | 400 | 400 | 115 | 685 |
| Selection validation | 100 | 100 | 26 | 174 |
| Total | 500 | 500 | **141** | **859** |

Training negatives comprise **389 highest-ranked eligible distractors + 11 observed falsely accepted candidates**. All 500 positive pairs supply the source reference study. The 11 hard-negative queries themselves have an existing reference study, but their chosen candidate is a different study; consequently the source-query mix is 511 existing-study / 489 new-study queries while the **pair labels** remain 500 positive / 500 negative. This is a documented adaptation for the binary task, not a change in reference membership.

Unlike inherited v1, there are no fallback-versus-observed input categories here: **all 1,000 optimization packets are reconstructed**. An observed error chooses each hard-negative candidate, but the model has not yet been evaluated on the newly reconstructed and aliased packet. We do not copy its historical outcome as a fresh seed score. GEPA's initial validation will establish that score.

## Reserved comparison benchmark

`reserved.jsonl` contains **166 source-study cases: 140 positive pairs and 26 negative pairs**. Each uses a saved actual verifier input from the current sweep, selected by the recorded failure type and event order: the latest false-support call for a false-support diagnosis, or latest false-no call for reference rejection. If no relevant failing call existed the builder would flag its selected outcome through provenance; the completed archive can be inspected for this.

This intentionally selects historical failures. It measures whether a frozen optimized prompt repairs known failed tasks; it is not an unbiased accuracy estimate, a new clinical adjudication, or an end-to-end matcher test. Historical inputs are retained without inserting missing target candidates. IDs are replaced by neutral packet-local handles. No reserved example is passed to the training analyst or reflection writer.

The earlier 76-study benchmark remains preserved separately. Thirty of its source studies occur in this new reserved set; the new benchmark is not independent of it. The current benchmark should be evaluated after prompt selection, not used to choose optimizer proposals. Any later prompt changes informed by its results make it development feedback rather than a held-out check.

## Integrity and limitations

Loading validates frozen file/packet hashes, binary source-membership consistency, one source/query per pair, source disjointness, class balance, incoming-publication masking, and exclusions. Alias maps are checked for excluded source and publication IDs. The reserved file has its own hash and coverage checks and may not overlap optimization query sources. Benchmark labels, mining outcomes and source diagnostics are provenance, outside task input.

The source membership labels are not adjudicated clinical identity or explanation labels. Review flags screen for missing abstracts, shared/highly similar identifiers/titles and incomplete evidence. The builder flags **212 training and 52 validation packets** for review; a flag is not proof of a bad label. Do not automatically discard or relabel them. Candidate evidence may be shared across splits: this is query-study disjoint, not corpus disjoint.

The new split differs from earlier GEPA versions. The data have already informed development and were selected partly because of observed failures. Scores are suitable for development comparison, not an independent generalization claim. Known comparison-stage failures are deliberately withheld, so this does not train on all 309 false-no or 52 false-yes calls from the sweep. The eleven eligible hard-negative training sources are those remaining after the exclusions; reserving comparison errors necessarily limits their training representation.

Keeping an execution failure as a source query does not reproduce a timeout as a clinical error: its reconstructed evidence may be straightforward. Likewise, inserting targets removes search failures by design. Component improvements must be checked again through the full matcher.

## GEPA setup and command

The existing binary task, schema, scoring and analyst/reflection adaptations remain in effect. Only the verifier prompt changes; the manager seed stays fixed. Analyst and writer use high reasoning, with 16,384 output-token caps; analyst evidence reads are training-only and bounded to ten calls/150,000 requested characters. Minibatch size is 32, replay size 32 with zero allowed previously-correct regressions, up to 50 proposals and a 10,000 metric-call budget. The initial validation set contains 200 fixed pairs. Token usage for task, analyst and reflection calls is retained.

```sh
cd /Users/kei/master_thesis && .venv/bin/python scripts/run_pairwise_pipeline.py --stage optimize --run-id alessandro-pairwise-reconstructed-v2-gepa
```

The default dataset is now `alessandro-pairwise-hard-1k-withheld-v2`. This command starts a new optimization run. Do not assume it supports interruption/resumption like the matcher sweep; existing output directories are refused. No GEPA run was launched during this preparation.

Preparation is reproducible into a new directory:

```sh
.venv/bin/python scripts/run_pairwise_pipeline.py --stage prepare --sweep-run alessandro-pairwise-sweep2000-v1 --dataset /tmp/pairwise-reconstructed-review
```

Run `--stage optimize --dry-run` to validate the active cohort and display settings without model calls.

After selection: evaluate seed versus selected on the frozen validation pairs, evaluate the frozen prompts on the reserved historical benchmark without optimizing against its results, and rerun the 2,000-query full matcher with the selected verifier. Use paired source-study statistics and report utility, valid accuracy, precision/recall/specificity, failures, tokens and latency. Final generalization still belongs to the separate Cochrane dataset.

## Source and artifact pointers

- [Reconstruction and selection implementation](../src/study_matcher/pairwise_reconstruction.py)
- [Dataset loader and integrity checks](../src/study_matcher/pairwise_dataset.py)
- [Binary scoring](../src/study_matcher/pairwise_optimization.py)
- [Seed prompt](../prompts/study_matcher/pairwise/verification_seed.txt)
- [Analyst instructions and evidence reader](../src/study_matcher/comparison_feedback.py)
- [GEPA reflection, acceptance, token records and evaluation](../src/study_matcher/comparison_optimization.py)
- [Pipeline entry point](../scripts/run_pairwise_pipeline.py)
- [Reconstruction tests](../tests/test_pairwise_reconstruction.py)
- [Prepared manifest](../.cache/study_matcher/comparison_optimization/datasets/alessandro-pairwise-hard-1k-withheld-v2/manifest.json)
- [Reserved 166-case archive](../.cache/study_matcher/comparison_optimization/datasets/alessandro-pairwise-hard-1k-withheld-v2/reserved.jsonl)

The inherited `alessandro-pairwise-1k-v1` dataset remains available via explicit `--dataset`; new defaults select the reconstructed v2 cohort. Its 106 selected observed training errors must not be compared directly with v2's 115 historical full-matcher failures: those refer to different tasks, inputs and source cohorts.
