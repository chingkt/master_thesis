# GEPA v3: all 166 actual comparison failures enter development

Prepared 20 October 2026 following the user's instruction to include all current comparison-stage failures in training and validation. This supersedes the v2 reservation policy for the new experiment. The previous datasets, prompts, completed runs and benchmark files remain unchanged.

## What changed

The completed 2k sweep has 166 final failures automatically classified as comparison-primary. The previously prepared reserved archive contains one actual failed verifier call per source study: 140 false no and 26 false yes decisions. **All 166 now enter the development cohort.** They are not excluded or held out in v3.

The cohort contains **1,000 actual recorded verifier inputs**: those 166 failures plus 834 correctly answered verifier calls from successful full-matcher queries. Positive controls use an actual correct yes on the source study; negative controls use an actual correct no on successful new-study queries. The first correct eligible call is used per control query. Control selection and failure splitting are deterministic. There is one query/source study per packet.

| Split | Positive pairs | Negative pairs | Historical false no | Historical false yes | Historical correct controls |
|---|---:|---:|---:|---:|---:|
| Training | 400 | 400 | 112 | 21 | 667 |
| Selection validation | 100 | 100 | 28 | 5 | 167 |
| Total | 500 | 500 | **140** | **26** | **834** |

Thus training contains 133 mined failures and validation 33, rather than zero comparison-primary failures as in v2. The validation saved historical outcomes were correct in 167/200 cases (83.5%); historical utility is (167−5)/200 = 0.810. **This is not a fresh seed evaluation or a prediction that GEPA must reproduce that score.** Neutral ID aliases, model variability and rerunning can change outcomes. GEPA will run the seed on all 200 selection-validation packets at startup.

Every selected original input is checked against its exact sweep trace event, including event sequence and absent model-input compaction. No target is inserted, no distractor replaced and no abstract refreshed. IDs are replaced by the same neutral packet-local aliases used previously. All 166 failure packet hashes match the frozen v2 archive. All 1,000 have exact trace receipts.

## Reservation and label policy

All current 166 failures are development data now. Thirty overlap the old reserved-76 query sources, and four failed packets use other old reserved studies as candidates. To fulfil the instruction to use every current failure without changing its evidence, **the old 76-source exclusion is retired for this experiment**, rather than silently dropping or editing any of the 166 inputs. The old 76/166 archives cannot be claimed as independent reserved tests for this new optimized prompt. Cochrane remains the separate eventual generalization corpus.

Source labels and previously documented clinical identity/grouping conflicts remain unchanged, as the user chose. Historical failure labels identify what to mine; they are not supplied as clinical facts in the task input. The analyst and reflector see fresh training evaluation feedback for the current parent prompt, not an unrestricted dump of `mining_records.jsonl`. They do not receive selection-validation case feedback for prompt revision.

Selection-validation is deliberately mined from known historical failures and successful controls. It is previously inspected development evidence, not a representative population or pristine generalization test. Source query IDs are disjoint across splits; background candidates can overlap, and duplicate/split source clusters can undermine actual clinical-study disjointness. Retain the known-label review separately when interpreting accuracy.

## Execution

The script's new default dataset is:

`.cache/study_matcher/comparison_optimization/datasets/alessandro-pairwise-all-comparison-failures-1k-v3`

Run:

```sh
cd /Users/kei/master_thesis && .venv/bin/python scripts/run_pairwise_pipeline.py --stage optimize --run-id alessandro-pairwise-all-failures-v3-gepa
```

This starts from the **original binary verifier seed**, not the previously selected C3. It optimizes only the comparison prompt. Analyst and reflection retain high reasoning, 32-case minibatches, replay 32, up to 50 proposals/iterations and a 10,000 metric-call budget. No embeddings or search service calls are needed for fixed-packet optimization. No optimization was launched during preparation.

The run is a new version with a new dataset and run ID. Do not resume an old v2 optimization directory into this cohort. To reproduce v3 into a separate directory, use `--stage prepare --sweep-run alessandro-pairwise-sweep2000-v1 --dataset NEW_DIRECTORY`. Old v2 can still be loaded explicitly with `--dataset` for comparisons, but is no longer the prepare/optimize default.

## Checks

**52 relevant tests passed**, including the new actual-call cohort builder, exact frozen-failure input retention, full required-case inclusion, successful-control selection, group-disjoint balanced splits, auxiliary mining-record integrity, rejection of compacted evidence, binary runtime and real GEPA wiring with scripted models. The optimize dry-run passed. No live model calls were made.

## Sources and artifacts

- [Actual-call builder](../src/study_matcher/pairwise_failure_training.py)
- [Loader and integrity checks](../src/study_matcher/pairwise_dataset.py)
- [Builder tests](../tests/test_pairwise_failure_training.py)
- [CLI stages](../scripts/run_pairwise_pipeline.py)
- [Frozen v3 manifest](../.cache/study_matcher/comparison_optimization/datasets/alessandro-pairwise-all-comparison-failures-1k-v3/manifest.json)
- [Historical mining receipts and outputs](../.cache/study_matcher/comparison_optimization/datasets/alessandro-pairwise-all-comparison-failures-1k-v3/mining_records.jsonl)
- [Previous v2 optimization results](pairwise_gepa_reconstructed_v2_results_2026-10-20.md)
- [Known source-label review](pairwise_label_review_2026-10-19.md)
