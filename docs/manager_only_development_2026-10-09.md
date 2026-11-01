# Identifier repair and manager-only study matching

This experiment follows the [GEPA bottleneck audit](gepa_optimization_bottleneck_audit_2026-10-08.md). It tests metadata repair separately from removing the comparison subagent. It does not change utility weights or prescribe a preferred search route.

## Implemented behavior

- Registration-ID extraction includes the author field, where Alessandro stores many registry identifiers. Newly prepared optimization datasets refresh these fields even when built from an older saved sweep. Embedding text and hashes remain unchanged.
- `get_candidate_study` returns all available linked publication metadata, including complete stored abstracts, with no publication-count limit. It includes study names, identifiers, characteristics, and available review context. The incoming publication is excluded. Missing publication records are reported explicitly; unavailable metadata is not invented.
- `agent.comparison_enabled = false` removes the comparison tool. A persistent manager-only instruction makes the manager responsible for inspecting and comparing plausible candidates, including several candidates when several are plausible. It distinguishes evidence of shared study identity from mere compatibility. This instruction is applied to both the seed and GEPA candidates.
- Coverage checks and failure classification recognize direct manager comparison. They do not call absence of the disabled subagent a failure. This changes cause labels, so compare end-to-end outcomes and recovery of a fixed baseline failure cohort rather than claiming success from disappearance of the `comparison_failure` category.
- When the comparison tool is enabled, the manager's identity question is now included in its input.
- GEPA training feedback includes route-specific requested depths, reachable target routes that were not called, and routes stopped before the target. Each proposal receives a short summary of its current training minibatch's observed behavior. These diagnostics do not reward extra calls and contain no validation examples.
- A compact structured map retains all available comparison dimension judgments under normal packet budgets, independently of long narrative excerpts. Extremely oversized packets still mark truncation explicitly. Full comparison inputs are included in the bounded evidence, and complete matcher traces are persisted separately for every optimization evaluation, including validation. Validation traces are not reflection inputs.
- `optimize-prompt --seed-prompt PATH` supports continuing from a saved manager prompt. Provenance records the actual seed hash, architecture mode, runtime source hashes, and prepared publication/study profile hashes.

The semantic search interface remains publication-based. The identifier bug concerned normalization into the exact-ID index, not a need for arbitrary semantic query strings. All search tools retain `rationale`, `top_k`, and `page`.

## Configuration and unchanged inputs

The new configuration is [matcher.alessandro-manager-only.toml](../matcher.alessandro-manager-only.toml). Existing configurations and historical run artifacts are retained.

The dataset namespace is `alessandro-hard-mix-1k-manager-direct-v5`. It contains the same 800 training and 200 optimization-validation queries as the earlier hard cohort, and the same 4,564-publication search corpus. Exactly 499 publication profiles gain normalized IDs. Every embedding text and hash is identical to the earlier dataset.

Settings: manager-only optimization, full text disabled, eight-case reflection minibatches, up to 100 proposals, replay of 16 earlier training cases with zero allowed new correctness regressions, and a 26,000-call ceiling. The larger proposal cap allows one pass through 800 cases at eight cases per batch. If all 100 proposals reach replay and full validation, those evaluations use approximately `200 + 100 × (2×8 + 2×16 + 200) = 25,000` metric calls, excluding additional skipped-perfect-batch evaluations. The ceiling is not a target or a token count; it may stop a run before the proposal cap. This longer GEPA run should follow review of the diagnostic experiment; it is not the diagnostic itself.

## Repeated diagnostic

Run ID: `identifier-manager-direct-check-v2`.

The panel contains 20 training studies: five prior replay vetoes, nine queries whose reference study becomes reachable by repaired identifier lookup, and six previously successful controls. It has 16 existing-study and four new-study queries. Selection uses training data only.

Three arms use the same frozen C8 manager text:

1. Original identifier profiles, comparison subagent enabled.
2. Repaired identifier profiles, comparison subagent enabled.
3. Repaired identifier profiles, manager-only comparison instruction appended.

Each arm is evaluated three times per study: 180 matcher calls. Arms are interleaved; cached semantic/aspect vectors are shared read-only. New embedding requests are prohibited. Complete case traces and actual manager prompts are saved. Existing case files support resumption; changed plans or runtime code require a new run ID.

The first contrast tests identifier repair within the updated runtime; it is not a comparison against the historical v3 execution. The second contrast tests the manager-only architecture plus the necessary instruction change. It cannot separate the effect of removing the subagent from that instruction change.

These are selected stress cases, not a representative accuracy estimate. Three observations of a study are repeated measurements, not three independent studies. Four new-study cases are insufficient to establish an acceptable deployment false-match rate.

To run a fresh check, choose an unused run ID. Resume an existing ID only with the same saved plan and runtime source hashes.

```bash
.venv/bin/python -m study_matcher.development_check \
  --run-id identifier-manager-direct-check-next \
  --seed-prompt .cache/study_matcher/prompt_optimization/runs/alessandro-hard-mix-1k-evidence-v3/best_prompt.txt \
  --execute
```

See the saved [plan](../.cache/study_matcher/development_checks/identifier-manager-direct-check-v2/plan.json), [results](../.cache/study_matcher/development_checks/identifier-manager-direct-check-v2/summary.json), and [paired study-level analysis](../.cache/study_matcher/development_checks/identifier-manager-direct-check-v2/paired_summary.json).

## Completed repeated-check results

All 180 planned evaluations completed and were saved. Each row represents 20 studies with three repeated evaluations, not 60 independent studies.

| Condition | Correct /60 | Mean utility | Missed existing | Wrong study | Execution failures | Mean latency | Model tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original identifiers, comparison subagent | 28 | 0.2333 | 18 | 14 | 0 | 25.90 s | 6,114,478 |
| Repaired identifiers, comparison subagent | 47 | 0.6500 | 5 | 8 | 0 | 25.19 s | 4,112,346 |
| Repaired identifiers, manager only | 42 | 0.5333 | 8 | 9 | 1 | 11.22 s | 4,054,153 |

All twelve evaluations of the four new-study cases were correct in each arm; the table's wrong-study assignments concern existing-study cases. This tiny negative cohort cannot establish deployment false-match safety.

Identifier repair improved the deliberately selected identifier-gain group from **3/27 to 21/27 correct** with the subagent enabled. The manager-only arm reached 20/27. Previous-success controls were 18/18 correct in both dual-agent arms and 17/18 in manager-only mode. Replay-veto cases were 7/15, 8/15, and 5/15 correct respectively.

Unchanged prompt/profile pairs still varied across repetitions: five studies in the original arm, two after identifier repair with the subagent, and three in manager-only mode. This supports keeping replay while studying repeatability; it does not justify changing the zero-regression threshold automatically.

The manager-only arm made **zero subagent calls**, inspected at least two distinct studies in **26/60 evaluations**, and averaged 1.63 distinct explicitly inspected studies. Some cases have a strong single candidate, so inspecting several is conditional on ambiguity, not a blanket quota. Its median latency was 8.61 seconds, versus 24.92 seconds for repaired dual-agent matching.

Two identifier-gain studies remained wrong in every repeat under both repaired architectures. Report 44445 was marked contradictory by the subagent, while direct matching also chose incorrectly. Report 42526's target was not inspected in either architecture. These automatic diagnoses demonstrate that making the target retrievable does not by itself settle comparison or inspection failures.

### Paired uncertainty, with study as the unit

Average the three observations within each study first, then resample the twenty paired studies 20,000 times (seed 20261009):

| Contrast | Accuracy difference | Exploratory 95% interval | Utility difference | Exploratory 95% interval |
|---|---:|---:|---:|---:|
| Identifier repair, subagent retained | +31.67 points | +13.33 to +51.67 points | +0.4167 | +0.1667 to +0.7000 |
| Manager only versus repaired dual-agent | −8.33 points | −15.00 to −3.33 points | −0.1167 | −0.2167 to −0.0333 |

These describe this deliberately selected development panel. They are not generalization intervals or a representative estimate of Alessandro performance. The panel was chosen partly because identifier repair changes its retrieval, so the repair gain must not be projected onto the entire dataset. No McNemar test was performed on the sixty correlated calls.

### Invalid-ID recovery follow-up

The manager-only execution failure was report 43155, repeat 3. The model repeatedly requested `study:02dd4be9c62a42d5bbeca5`, omitting two characters from the disclosed ID `study:02dd4be9c62a42e2d5bbeca5`. Repeating the rejected request exhausted the 24-step budget. This was not a Gemma outage or a need for deeper search.

The detail tool now rejects the bad ID with an instruction to copy it exactly and suggests up to three similar IDs from the already-disclosed set. It never silently selects a fuzzy match or exposes an undisclosed study. A deterministic test checks this behavior.

Three separate live follow-ups each reproduced one rejected shortened ID, used the new suggestion, and then matched correctly in five steps: **3/3 successful recoveries**. They are stored in [the follow-up summary](../.cache/study_matcher/development_checks/identifier-manager-direct-check-v2/id_recovery_followup/summary.json), with their own source hash and full traces. They do not replace the original failure or alter the table above.

### Decision

Use the identifier repair in subsequent development. Keep manager-only mode available for the requested GEPA experiment, but do not promote it as the better architecture on these results. The repaired dual-agent system remains the stronger observed control. The next comparison should use a broader, separately specified Alessandro cohort with more new-study cases, and preserve the original failure cohorts when reporting recovery.

The manager-only GEPA dataset is prepared and indexed; the full GEPA optimization below has **not** been launched. Its run ID remains unused. This work completed the code changes, preparation, repeated diagnostic, and targeted recovery check—183 live matcher evaluations in total.

## Preparation verification

Both new collections are prepared and audited. Each contains 4,564 publications and 22,820 vectors. Each reused 22,820 cached vectors and embedded zero new vectors. All 800 training and 200 validation queries are eligible. Prepared/indexed configuration hashes agree.

| Target reachability | Original training /400 | Repaired training /400 | Original validation /100 | Repaired validation /100 |
|---|---:|---:|---:|---:|
| Exact-ID route | 15 | 63 | 6 | 15 |
| Any route within depth 50 | 377 | 379 | 99 | 100 |

Most new exact-ID hits provide an easier route to evidence that another route could already retrieve. This is why reachability improvement must be followed by an end-to-end decision check.

All **111** relevant matcher, optimizer, failure-analysis, and statistical-comparison tests passed, including new checks for author-ID lookup without embedding changes, complete multi-publication candidate details, manager-only tool availability, direct-mode failure categories, structured reflection dimensions, saved-seed continuation, persisted full traces, and invalid-ID recovery.

## GEPA command after diagnostic review

```bash
.venv/bin/python matcher.py optimize-prompt \
  --config matcher.alessandro-manager-only.toml \
  --run-id alessandro-manager-direct-c8-v5 \
  --seed-prompt .cache/study_matcher/prompt_optimization/runs/alessandro-hard-mix-1k-evidence-v3/best_prompt.txt \
  --components manager \
  --budget 26000
```

This uses C8's learned search strategy as its starting point; no new semantic-first policy was added. The runtime manager-only contract explains that comparison must be performed directly. GEPA can revise the manager's search strategy. C8 is a development winner, not a proven generalization winner.

To re-enable the subagent later, use an explicitly versioned configuration with `comparison_enabled = true`, prepare/index its dataset, and compare it as a separate experiment. Keep Cochrane reserved for the later generalization evaluation.
