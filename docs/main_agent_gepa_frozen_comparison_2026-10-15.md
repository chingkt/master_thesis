# Main-agent optimization with frozen comparison C1

## Frozen component

`prompts/study_matcher/frozen/comparison_v4_c1.txt` is an exact copy of the v4 selected comparison prompt. Its adjacent JSON records source run, proposal 005/C1, hash and selection-set status. SHA-256: `cd2148fe45b98b9e7d4a71ccc8f3e082b1d9d1af972337bff4f400174b5d5a7a`. Freezing fixes an experimental component; it does not establish independent validation.

The main `optimize-prompt` CLI now accepts `--comparison-prompt PATH` with manager-only optimization and comparison enabled. The optimizer retains a two-prompt candidate so hashes, caches, saved artifacts and later evaluation include the frozen comparison prompt. Its component selector only proposes manager changes. Using the frozen option with comparison disabled or with joint optimization is rejected. The writer sees the fixed comparison prompt as context.

## Model setup versus analysis protocol

Previously, the main optimizer ignored the new reflection/analyst effort settings and used an 8,192-token analyst allowance. It now uses the same model factories as comparison optimization. With `matcher.alessandro-hard-gepa.toml`, analyst and reflection both request high reasoning and 16,384 output tokens through the direct Gemma SDK transport. Task-model reasoning is unchanged. New provenance includes the separate settings; proposal artifacts include writer usage receipts.

The analysis protocols remain different:

- Main agent: `optimization_analysis.ArtifactFailureAnalyst`, with training-artifact reads for retrieval/search, inspection, comparison and final decisions, visibility-scoped evidence and membership-claim checks.
- Standalone comparison: `comparison_feedback.TaskEvidenceAnalyst`, simplified per-case assessments, v5 automatic evidence reads and coverage checks for fixed candidate packets.

The comparison analyst's v5 interface improvements were not silently ported to the main analyst. Equal reasoning settings do not imply equal analyst reliability. A small main-agent analyst check is appropriate before a long run.

## Verification and remaining preparation

38 targeted tests passed, including a real GEPA engine test with fake models that verifies every executed comparison uses the frozen text, every generated proposal targets manager, and saved best artifacts retain the frozen comparison prompt.

No live main-agent run was launched. The current main-agent optimization manifest and index summary do not match the active config hash. Prepare a separate main-agent dataset/index and verify split membership and reserved-study exclusions before launching. The standalone comparison packets cannot substitute for an end-to-end retrieval index. Reuse persistent embeddings during indexing; new unembedded publications may still require embedding calls. Do not overwrite historical run artifacts or merely edit manifest hashes to bypass validation.

Source pointers: `prompt_optimization.py` (`run_prompt_optimization`, `_manager_only_selector`), `comparison_analyst_model.py` (model factories), `optimization_strategy.py` (writer receipts), `cli.py` (frozen comparison option), `tests/test_matcher_prompt_optimization.py` (`test_real_gepa_manager_preserves_frozen_comparison`).

## Small analyst check and token accounting

Run `scripts/check_manager_analyst.py` from the project virtual environment. Dry-run preparation verified six saved training traces from the selected v8 manager version: four failures spanning diagnostic categories where available, plus two successes. Queries must also belong to the comparison dataset's training split, avoiding reserved query examples. It uses the historical main-agent corpus, prompts and tool contract, including the fact that comparison was disabled in those traces. This is an analyst interface/usage check, not a fresh execution with frozen C1. No task, reflection-writer or embedding calls occur. Limit: ten analyst calls, high reasoning, 16,384 output tokens per call.

Each invocation creates `.cache/study_matcher/development_checks/manager-analyst-<timestamp>/` with selected records, copied full traces, provenance, analyst transcript/report, summary and `token_usage.json`. The usage artifact includes input/output totals, reasoning tokens (already included in output), provider-reported cached input, cache-report availability and individual call usage/latency. Parseable completion does not establish factual analysis quality.

Main optimization cost summaries now also retain analyst and writer reasoning/cache counters; analyst reports retain per-call usage, and task usage continues to be recorded separately. For later pricing, apply uncached input, cached input and output rates to the corresponding counts. Do not add reasoning tokens to output again. Missing cache counts are unknown. Failed requests without returned usage cannot have exact consumption reconstructed. Gemma tokenization, output length and reasoning consumption can differ from a future paid model, so these counts support approximate budgeting rather than an exact future invoice. No paid-provider prices are assumed here.

Verification: 75 targeted tests passed for the initial accounting update; a subsequent cached-token assertion and final dry run verify the additional cache bookkeeping and complete trace reader.

```sh
cd /Users/kei/master_thesis && .venv/bin/python scripts/check_manager_analyst.py
```

### First live check: transport-format failure, fixed

`manager-analyst-20261015T192542641278Z` returned unavailable after ten requests. Every request received HTTP 400 before a model response. The main analyst supplies a list of chat messages; the newly shared direct transport incorrectly nested that list as the content of one user message. Comparison-only callers supplied text, so previous tests missed this integration boundary. The twelve recorded artifacts were locally prepared automatic evidence, not evidence of successful model inspection. No provider token usage was returned; the old zero counters are not a valid cost measurement.

The transport now accepts text or a list of text chat messages, preserving message roles. HTTP failures are recorded with absent usage, and the main analyst stops immediately on permanent request/authentication errors instead of consuming its full analysis call cap. The check's usage artifact distinguishes calls with and without reported usage. Regression tests exercise the actual main-analyst/direct-transport boundary and a non-retryable HTTP 400. Historical failed artifacts remain unchanged. Rerun the same command to create a fresh check directory.

### Recheck completed: 15 October 2026

Run: `.cache/study_matcher/development_checks/manager-analyst-20261015T192823752032Z`.

The transport fix worked. The analyst produced a valid report in four calls (cap ten), with three findings: two marked prompt-actionable and one non-actionable retrieval limitation. One call returned no final answer; a later report required repair because its actionable findings cited mixed full-trace receipts rather than manager-visible evidence. The final report corrected citations and publication membership claims.

Provider-reported usage: 102,261 input tokens; 13,729 output tokens, including 11,087 reasoning tokens; 115,990 total. All four responses supplied usage. No cached-token metadata was reported, so zero cached counters mean unknown caching, not demonstrated zero cache use. No task, writer or embedding calls occurred. These are analyst-only costs for this six-case check; do not extrapolate to a full run without accounting for varying evidence size, calls and proposal counts.

Evidence inspection: three additional full-trace first pages, each 16,000 characters, were read. Their complete sections were 140,444, 122,768 and 238,146 characters respectively; none was fully paginated. Complete compact manager-visible evidence had been supplied automatically for five of six cases. Status complete therefore means a valid report, not exhaustive reading of all six cases.

Review:

- Query 14597: the target was disclosed but not inspected; only one distinct candidate was inspected before create_new. This supports a candidate-inspection failure. The proposed minimum-candidate rule remains a hypothesis: merely inspecting three arbitrary candidates does not guarantee inspection of the relevant candidate. The initial report incorrectly said no inspection occurred; the final repaired report correctly said one.
- Query 16508: both reference and selected candidate were inspected. The analyst calls the match superficial and recommends dosage/phase/demographic verification, but the manager's recorded rationale already discusses six genetic markers, a 28-day phase III trial, doses and participant count. This case was previously flagged for potentially ambiguous pharmacogenomic source grouping. The diagnosis does not demonstrate that additional verification would resolve the discrepancy. Treat as uncertain, despite its high confidence and procedural actionable flag.
- Query 10985: the target was not disclosed and the saved audit marks it outside configured tool reach. The non-actionable retrieval finding is broadly consistent with that limitation. Target absence does not itself explain or justify selecting an incorrect alternative.

Conclusion: technical readiness and usage logging passed. Analyst diagnosis quality remains mixed. The check does not evaluate frozen C1 or demonstrate improved matcher performance. Preserve its artifacts and scrutinize uncertain findings before treating them as prompt-improvement evidence.

## Real-run preparation — 16 October 2026

Dedicated config: `matcher.alessandro-main-frozen-c1.toml`. Dedicated dataset: `alessandro-main-frozen-c1-1k-v1`. Prepared from the original sweep profiles using the exact queries and split of `alessandro-comparison-1k-withheld76-v2`: 800 training (400/400) and 200 validation (100/100). All 76 reserved studies and 94 associated publications were removed from the retrieval corpus; 1,924 corpus studies remain. Original profiles retain query-source membership for labels and indexed query vectors. The existing retrieval filters and candidate-payload builder mask the incoming publication at runtime; physically deleting all query publications from source membership would invalidate the benchmark.

Local cache audit: 22,350 publication/vector lookups, zero misses. The run wrapper passes a cache-only embedding client to indexing and retrieval audits, so missing vectors stop preparation rather than issuing paid embedding calls. Historical optimization datasets and indexes are preserved under their original names.

Command: `.venv/bin/python scripts/run_manager_frozen_c1.py`.

The wrapper verifies frozen C1, configuration and exact query splits, builds dedicated train/validation indexes, and requires all 800/200 cases to remain eligible before starting GEPA. It starts from the built-in comparison-aware manager prompt; only that manager is optimized. Both analyst and writer use high reasoning. Up to 50 proposals, 10,000 metric calls, 32-case minibatches and 32-case replay with zero permitted regressions. Full text remains disabled. Run IDs are timestamped. Token accounting is in `cost_estimate.json`, proposal usage receipts and analyst reports. The cache-only client covers preparation; indexed query vectors supply run-time semantic retrieval.

Offline readiness passed using `--check-only`; the full live index/optimization pipeline was not launched during preparation. Run-time audits can still stop the command if Qdrant is unavailable or benchmark eligibility differs after filtering. No independent generalization claim is implied: these are reused development splits.

## Checkpoint recovery — 16 October 2026

After stopping the original command with Ctrl+C, run:

```sh
.venv/bin/python scripts/run_manager_frozen_c1.py --resume-from alessandro-main-frozen-c1-both-high-20261016-080528
```

The wrapper creates a new timestamped continuation directory, copies the checkpoint/artifacts and reuses the existing index. It refuses to proceed while another instance of the wrapper is alive. Dataset, seed/config, engine settings, GEPA version and task/analysis source hashes are checked; only resume-related optimizer/strategy source edits are permitted. The original directory stays intact.

The checkpoint observed during preparation contained seed validation and the first completed proposal cycle, with 328 engine-accounted metric calls. Work after the checkpoint is repeated as needed. Metric evaluations and disk fitness cache entries newer than the checkpoint are excluded from learning; evaluations remain in `interrupted_evaluations.jsonl` for cost/audit. Historical proposal and analyst artifacts remain, proposal numbering continues above their maximum, replay fixes/successes are restored from committed decisions, and provider-reported writer/analyst usage is carried forward. Task totals also include archived interrupted evaluations. Requests interrupted before usage was returned may have unreported spending.

Tests cover copy/rollback preservation, cache exclusion, proposal/replay/usage restoration, and an actual GEPA engine reload with fake models preserving the frozen comparison. Core prompt-optimization regression tests passed. No live continuation was launched during preparation.
