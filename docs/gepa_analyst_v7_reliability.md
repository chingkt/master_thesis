# Analyst interface repairs and the next controlled comparison

Implemented and verified on 10 October 2026, following the
[completed v6 run analysis](alessandro_manager_analyst_v6_analysis.md).
The historical run and its decisions remain unchanged.

## Interface repairs

- Analyst evidence accepts both `"READ_1"` and `{"read_id":"READ_1"}`. Both
  resolve to the same verified read receipt; unknown or unread citations still
  fail. Invalid objects produce useful validation errors rather than `.get()`
  errors on strings.
- The prompt writer accepts `preserve` as text or a nonempty list of text items.
  List items are joined into the hypothesis text; the candidate prompt is not
  rewritten. Normalizations are recorded in the proposal artifact.
- Missing actionable recommendations and unsupported evidence remain invalid.
  The parser does not invent content to make an incomplete report pass.
- Regression fixtures retain original responses from v6, source hashes and
  excerpted read receipts, so the tests work without the historical cache.

Offline revalidation of all saved final responses recovered **36/41 unavailable
analyst reports**. All 47 previously complete reports still passed, giving **83/88**
valid reports under the repaired parser. Five still failed substantive field or
evidence requirements. All **14** rejected prompt-writer responses were recovered;
all **88** writer responses now parse. These are format recovery results, not new
GEPA decisions or counterfactual performance estimates.

See [the complete revalidation ledger](gepa_interface_revalidation_v6.json).

## Artifact selection and reading

Each analysis now suggests up to six observed training cases for the exact parent
prompt version: up to four failures spanning different subtypes and two successful
controls, covering existing/new studies when available. Previously unexposed cases
are preferred; selection is deterministic given the proposal number and prior
exposure. Vacant slots are filled from remaining observed cases.

The analyst receives a bounded overview of each selected case automatically. These
overviews count against the reading budget, using at most one third of it. This is
explicitly recorded as **overview exposure**, not a claim of detailed review.

Short handles and named sections avoid long generated artifact paths:

```json
{"action":"read","requests":[
  {"case":"C1","section":"query"},
  {"case":"C1","section":"inspections"},
  {"case":"C5","section":"reference"}
]}
```

Available sections are `overview`, `query`, `reference`, `retrieval`, `inspections`,
`comparison`, `decision`, `events`, `reviewed_note` and `full_trace`. They resolve
to the exact latest evaluation or its training metadata. `comparison` contains
recorded subagent evidence when present; it can be empty in manager-only mode.
Pagination and literal search remain available. Legacy artifact/pointer access
and the full catalog remain available for other cases and older evaluations.

Reports distinguish automatically provided overviews from model-requested reads
and detailed sections. A section can still be paginated/truncated, and providing
it does not prove the model interpreted it correctly. No fixed matcher search
order, utility weights, replay gate or matching prompt was changed by this repair.

## Verification

All **140** relevant tests passed, including real GEPA engine integration with
fake models, saved-response regression fixtures, version/split isolation,
malformed citations, case rotation, named sections and read/call budgets.

Two live Gemma checks used a diagnostic selection of 40 previously evaluated
training cases under v6's best prompt. Both produced valid reports:

| Check | LLM calls | Findings | Requested detailed cases | Interface errors |
|---|---:|---:|---:|---:|
| 1 | 3 | 2 | 4 | 0 |
| 2 | 2 | 2 | 4 | 0 |

The checks received disjoint six-case shortlists. Both had existing/new successful
controls in their provided overviews; the model requested deeper sections for
failures, not those controls. This remains a limitation to monitor. Its detailed
reads used named full-trace/decision/comparison sections. Zero artifact lookup or
parser errors occurred. The two checks used 98,083 input and 1,686 output tokens
in total, with zero reported Gemma cost. No new matcher or embedding calls occurred.

Saved [first report](../.cache/study_matcher/development_checks/artifact-analyst-v7-reliability/failure_analysis/001/report.json)
and [second report](../.cache/study_matcher/development_checks/artifact-analyst-v7-reliability/failure_analysis/002/report.json)
include read coverage and usage; their transcripts preserve every request and
response. Two successful checks demonstrate working interfaces, not a guaranteed
completion rate or evidence that optimization will improve.

## Prepared analyst-on/off comparison

Both arms start from **v6's selected C1 manager prompt**, use the same existing
800/200 split, fixed prepared index, eight-case minibatches, 16-case zero-regression
replay, 100-iteration cap, 26,000 metric-call ceiling and eight workers. Both use
the repaired writer/parser code. The only configured experimental difference is
whether the separate analyst is enabled. Full text and the comparison subagent
remain disabled. The seed, data and source hashes are recorded in the
[comparison plan](gepa_analyst_v7_comparison_plan.json).

The existing configuration and prepared input hashes were verified unchanged.
No preparation/indexing command is needed. These two full runs have **not** been
launched. Run them sequentially to avoid competing for the same Gemma server.

First, analyst off:

```bash
.venv/bin/python matcher.py optimize-prompt \
  --config matcher.alessandro-manager-only.toml \
  --run-id alessandro-manager-c1-analyst-off-v7 \
  --seed-prompt .cache/study_matcher/prompt_optimization/runs/alessandro-manager-direct-c8-analyst-v6/best_prompt.txt \
  --components manager \
  --no-analyze-failures \
  --budget 26000
```

Then, analyst on:

```bash
.venv/bin/python matcher.py optimize-prompt \
  --config matcher.alessandro-manager-only.toml \
  --run-id alessandro-manager-c1-analyst-on-v7 \
  --seed-prompt .cache/study_matcher/prompt_optimization/runs/alessandro-manager-direct-c8-analyst-v6/best_prompt.txt \
  --components manager \
  --analyze-failures \
  --budget 26000
```

Compare accuracy/utility trajectories, repaired cases and regressions, writer and
analyst validity, real artifact coverage, replay acceptance, and actual matcher
calls/tokens/runtime. Equal ceilings do not guarantee identical consumed budgets
or stochastic executions. A single pair is exploratory; later repetitions should
counterbalance run order. The shared optimization-validation set selects winners
and cannot provide independent confirmation. Before promotion, evaluate the fixed
winners on the same separately specified Alessandro cohort not used for these
optimization decisions, with the reviewed version-difference artifact and paired
statistical comparison. Keep Cochrane reserved for final generalization testing.
