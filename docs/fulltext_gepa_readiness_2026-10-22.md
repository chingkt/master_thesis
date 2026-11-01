# Full-text GEPA readiness: original and binary setups

Prepared and checked 22 October 2026. No GEPA inference/training run was launched. Local PDF preparation, authenticated model-list checks and Qdrant connectivity checks completed; there were no new model-inference, embedding or paid-provider calls.

## Decision

**Both isolated comparison-prompt optimization stages are ready with Gemma task/analyst/reflection.** Optimize comparison first, then select/freeze its new prompt and run the corresponding main-agent stage. The code for that second stage is prepared and tested, but its production dataset/run should be created only after selecting the new comparison prompt.

The historical commands were not ready for this experiment: their configs disabled full text, their comparison packets had no saved excerpts, and their main-agent profiles had no PDF links. Merely toggling a flag would not enrich a fixed-evidence task. New versions preserve historical datasets/results and avoid that failure.

## New data and what it measures

Each setup retains its own historical **800 training / 200 selection-validation** split, labels, candidate sets, masked incoming publication and study exclusions. There was no new failure mining and no new independent test set. The two setups use different historical cohorts/tasks; comparing their raw validation accuracies is not a controlled head-to-head architecture experiment.

| Setup | Training cases with snippets | Validation cases with snippets | Total |
|---|---:|---:|---:|
| Original list-based comparison | 785/800 | 199/200 | 984/1,000 |
| Binary one-candidate comparison | 701/800 | 170/200 | 871/1,000 |

Every visible publication was checked with the same label-independent identity-evidence question using the existing native PDF reader (maximum 100 pages, three excerpts, 1,200 characters per excerpt). Across **4,404 unique publications**, 3,384 returned evidence, 870 returned no matching text, and 150 were unavailable (149 missing PDF links, one parser failure). These results are cached in `.cache/study_matcher/fulltext_optimization/v1/excerpts.jsonl`. No OCR was performed; missing evidence remains explicit.

This is a **standardized fixed-evidence snapshot**, not a replay of which PDFs the main agent would choose dynamically. The comparison task has no PDF tools; it receives prepared excerpts. This conditional comparison improvement must subsequently be checked in the full matcher, where the main agent chooses what to read. It does not by itself establish end-to-end improvement or Cochrane generalization.

Packets keep visible aliases such as `P1` and `S1`. PDF result publication IDs are remapped to those aliases. Filesystem paths, hashes and original report IDs from the file manifest remain outside model inputs. The source publication text still contains legitimate clinical identifiers, authors and titles. Labels and source-study mappings are not used to choose excerpt questions or snippets.

Datasets:

- Original: `.cache/study_matcher/comparison_optimization/datasets/alessandro-comparison-1k-withheld76-v2-fulltext-v1/`.
- Binary: `.cache/study_matcher/comparison_optimization/datasets/alessandro-pairwise-all-comparison-failures-1k-v3-fulltext-v1/`.

The binary cohort retains all 166 previously mined comparison failures. Historical failure labels are selection provenance, not newly observed outcomes under full text. The original withheld-study policy is retained; the binary formerly reserved failures are already development cases, as before.

## Models and optimizer settings

| Setting | Both comparison stages |
|---|---|
| Task model | Configured `google/gemma-4-26B-A4B-it`, OpenAI-compatible transport |
| Task reasoning | `none`, as in the historical task evaluations |
| Analyst | Same Gemma endpoint/model, reasoning `high` |
| Reflector | Same Gemma endpoint/model, reasoning `high` |
| Analyst/reflector output allowance | 16,384 tokens each call, including reasoning |
| Analysis enabled | Yes |
| Training minibatch | 32 |
| Regression replay | 32; reject recorded regressions |
| Maximum proposals | 50 |
| Metric-evaluation budget | 10,000 per run; **not a token or dollar budget** |
| Evaluation workers | 8 |
| Analyst evidence budget | Up to 20 calls, 300,000 read characters, 24,000 characters/page |

The larger analyst read/call ceilings accommodate larger evidence packets; they are not a requirement to use every call. The analyst remains limited to observed training cases and saved evidence. Full-text packets vary substantially in size: original median/p95/max input bytes are 72,089 / 227,468 / 434,124; binary 11,815 / 48,622 / 223,465. Byte counts are not Gemma token counts, and a small live training-only check can still be useful before committing to a long run. Offline tests do not establish analyst quality on the new evidence.

New configs:

- `matcher.alessandro-original-fulltext-gepa.toml`.
- `matcher.alessandro-binary-fulltext-gepa.toml`.

Both require a Gemma task model, direct compatible transport, full text enabled and the optimizer model matching the task model. The launcher checks these conditions before running. Analyst/reflection factories were checked to resolve to `CompatibleAnalystLM`, rather than a paid-provider client. The authenticated Gemma model-list returned HTTP 200 and advertised the configured model; Qdrant was reachable. No paid four-arm experiment settings or spending limits were changed.

## Fixes and validation

- Added `src/study_matcher/fulltext_optimization.py` for nonmutating, alias-safe excerpt enrichment and versioned dataset preparation.
- Added `scripts/prepare_fulltext_gepa.py` for offline extraction/caching, config preparation and ready-input checks.
- Fixed `bounded_feedback` in `src/study_matcher/comparison_feedback.py`: PDF excerpts now reach reflection feedback for the **original list interface too**, rather than only the binary interface. Explicit truncation markers and full analyst artifact access remain available.
- Preserved current full-text-aware task, analyst and reflection contracts. Actual packet hashes are regenerated and checked by both dataset loaders.
- Added explicit compatible-LM role provenance (model, endpoint, reasoning, output limit and transport) and included the full-text contract/extractor/preparer hashes in optimizer provenance.
- Added optional embedding-client injection through `run_prompt_optimization` into each evaluator store. The new main-agent launcher uses a blocking client during both indexing and evaluation, so missing vectors cannot silently trigger paid embedding calls.
- Metadata-only legacy test fixtures explicitly disable full text, preserving their original unwrapped-prompt assumptions. Full-text behavior has separate tests.

**94 focused tests passed**, covering real GEPA loops with fake models, analyst/reflection wiring, both output interfaces, replay, split/label preservation, alias safety, excerpt forwarding into reflection, selected-prompt pinning, offline main-agent preparation and blocked embedding fallback. A subsequent preparer-provenance change passed its targeted main-agent preparation check. These tests do not make a claim about new live optimization quality.

## Run commands

Revalidate locally without model calls:

```sh
cd /Users/kei/master_thesis
.venv/bin/python scripts/prepare_fulltext_gepa.py --check-only
```

Run both **comparison-prompt** GEPA stages sequentially, with unique timestamped run IDs:

```sh
cd /Users/kei/master_thesis
bash scripts/run_fulltext_gepa.sh both
```

Use `original` or `binary` instead of `both` to run only one setup. Sequential execution avoids competing for the same Gemma server. The shell launcher stops if a stage fails and preserves its artifacts. Rerunning it creates fresh run IDs; it is not a checkpoint-resume command. Existing runs are never overwritten.

Run results appear under `.cache/study_matcher/comparison_optimization/runs/<run-id>/`. Select/review `best_prompt.txt` with `optimization_summary.json`, `report.md`, `proposal_decisions.jsonl`, proposal histories and analyst reports. A selected prompt is a development-validation winner, not an independent-test result.

## Main-agent stage after comparison selection

The new `scripts/run_fulltext_main_gepa.py` accepts `--setup original|binary` and the selected new comparison prompt. It creates a new version of that setup's historical main-agent dataset, attaches mapped local PDFs to both split profile sets, preserves exact queries/study profiles and verifies 800/200 disjoint source-study counts. New retrieval namespaces prevent overwriting historical split collections. Existing embeddings are reused; both indexing and task-time fallback are blocked from paid embedding calls.

For example, after setting `SELECTED_BEST_PROMPT_PATH` to the actual selected file path (replace the placeholder, do not run it literally):

```sh
.venv/bin/python scripts/run_fulltext_main_gepa.py \
  --setup binary --comparison-prompt SELECTED_BEST_PROMPT_PATH --prepare-only
```

After inspecting the prepared version, replace `--prepare-only` with `--run-id NEW_MAIN_AGENT_RUN_ID` to execute main-agent GEPA. Use `--setup original` for the list-based setup. The selected comparison prompt is fixed during this stage; its hash, source inputs, preparer and PDF mapping are pinned. Current seed/context changes cannot silently resume historical GEPA runs.

Then perform a paired full-matcher evaluation on the same 2,000 development studies for seed versus optimized prompts within each setup, with full text consistently enabled. A fresh common cohort is needed for a controlled architecture comparison; Cochrane remains the later generalization experiment. No main-agent, 2,000-case or Cochrane run was started here.

## Usage evidence and audit artifacts

Task token usage is recorded in `metric_evaluations.jsonl`. Reflection calls retain usage and exact inputs/outputs in `proposals/*.json` under `reflection_model_usage`. Analyst reports retain aggregate and per-call usage in `analysis/*.json` (`result.model_usage`, `result.per_call_model_usage`). Main-agent optimization additionally writes its established `cost_estimate.json` breakdown. Reasoning tokens are part of output tokens and must not be added twice.

The standalone comparison pipeline retains per-call receipts rather than one unified task/analyst/reflection invoice summary; totals can be aggregated from those artifacts after each run. Gemma usage is a token baseline for future paid-model experiments, not a paid-model cost estimate.

Prepared readiness: `.cache/study_matcher/fulltext_optimization/v1/readiness.json`. [Checked snapshot](fulltext_gepa_readiness_2026-10-22.json). Source manifests, packet hashes, fixed question and extraction-code hashes are recorded in each new dataset. Original frozen prompts, historical data and completed results remain intact.
