# Separate artifact analysis before GEPA proposals

Current implementation update: [v8 evidence grounding, proposal checks and replay](gepa_v8_improvements.md).


For the current interface, verification results and matched analyst-on/off commands,
see [the 10 October reliability update](gepa_analyst_v7_reliability.md). It supersedes
the initial file-selection protocol below with rotating case shortlists, initial
overviews, named sections, and normalization of equivalent citation formats.

Enable with `optimize-prompt --analyze-failures`. This adds a separate LLM analysis
stage before each prompt-writing call. It uses the configured reflection model
(currently Gemma), with its own calls and token accounting. Existing runs and the
default workflow remain unchanged unless enabled.

## Flow

1. Evaluate the selected parent prompt on its training minibatch as usual.
2. Snapshot **all training evaluations recorded so far for that exact parent
   prompt version**, including replay evaluations. This is broader than the
   current minibatch; it is not a fresh evaluation of the whole training set.
3. Python computes outcome, failure-category, subtype, uncalled-route and
   insufficient-depth counts. Use the latest recorded evaluation of each query
   for these counts. Record repeated evaluations and variable scores separately.
4. The analyst reads relevant artifacts using a read-only JSON protocol. It can
   choose files, page through long content, and search a file for a literal string.
5. The analyst returns evidence-backed failure hypotheses, possible changes,
   successful behavior to preserve, and uncertainties. Python verifies that
   citations refer to actual case-artifact reads and calculates the unique
   supporting case count for each finding. Each reference resolves to an artifact,
   JSON section, character range and content hash. This checks provenance, not
   whether the explanation is causally correct.
6. GEPA's separate prompt-writing call receives the report alongside the usual
   minibatch evidence. Minibatch scoring, regression replay, utility and
   optimization-validation selection continue unchanged.

The counts are observations, not optimization rewards. Reachable-but-uncalled
routes and insufficient depth can overlap; do not sum route counts into a total
failure count. The observed cohort is adaptively selected training data, not a
representative accuracy estimate. Cases mentioned in an LLM finding are the
supporting cases it inspected, not an exhaustive prevalence estimate.

## Available artifacts

The analyst has a catalog of named artifacts, rather than unrestricted access to
the project filesystem:

- Each observed training query, its reference study and full stored companion
  publication metadata, including abstracts.
- Index and route-level retrieval audits, automatic failure diagnosis and
  optional reviewed training notes.
- Every recorded evaluation of these cases under the selected parent version,
  including full manager traces, search attempts/results, inspections,
  comparison inputs/outputs when enabled, final decisions, errors and tool usage.
- A code-extracted overview of each evaluation, so long abstracts and repeated
  metadata do not hide the decision, coverage observations and tool sequence.
- The full publication and study profiles of the training retrieval corpus.
- The active prompts, tool contracts and scoring objective.
- A case index and deterministic counts, including successful cases.

The stage does not expose the mixed-split metric log, GEPA state, validation/test
query labels or traces, arbitrary Markdown reports, environment files, or shell
access. Corpus metadata is the training matcher's searchable evidence; validation
outcomes are not evidence for reflection. If a separate reviewed report should be
included later, first map its case-specific claims to eligible training cases.

Files are available in full through pagination and section-level JSON pointers,
but the analyst has a bounded
reading budget. **Access does not mean every file is read.** The report records
which artifacts were actually inspected and acknowledges this limitation.

## Configuration and failure behavior

Optional settings under `[prompt_optimization]`:

```toml
failure_analysis_enabled = false      # CLI --analyze-failures enables it
failure_analysis_max_calls = 6        # includes the final report call
failure_analysis_max_read_chars = 100000
failure_analysis_page_chars = 16000
```

At most four artifact requests are accepted in one response. Reading and final
report generation share the call limit. The final call must produce a report.
The prompt writer remains a separate call. Analyst calls do not consume GEPA's
matcher metric-evaluation budget; they add LLM latency and token usage, recorded
under `failure_analysis_model` in `cost_estimate.json`.
Per-analysis usage is also saved in each report, so completed analyses remain
auditable if a later part of the optimizer run is interrupted.

Malformed reports, unsupported citations, and service errors are recorded. The
analyst can correct errors within its remaining calls. If no valid report is
produced, its status is `unavailable`; the usual GEPA feedback still works and no
LLM findings are invented. An empty findings list explicitly provides no new
failure hypotheses.

Each proposal saves:

```text
failure_analysis/001/snapshot.json   # parent version, cohort, counts, catalog
failure_analysis/001/transcript.json # prompt, responses, reads, hashes, errors
failure_analysis/001/report.json     # validated findings and coverage limits
proposals/001.json                  # exact GEPA reflection input; report link
```

The CLI flag can be used with the already prepared dataset without changing its
configuration hash or rebuilding its embedding index. To keep the experiment
distinct, use a new run ID:

```bash
.venv/bin/python matcher.py optimize-prompt \
  --config matcher.alessandro-manager-only.toml \
  --run-id alessandro-manager-direct-c8-analyst-v6 \
  --seed-prompt .cache/study_matcher/prompt_optimization/runs/alessandro-hard-mix-1k-evidence-v3/best_prompt.txt \
  --components manager \
  --analyze-failures \
  --budget 26000
```

This full optimization is not launched by implementation or smoke tests. To assess
whether the analyst improves optimization, compare runs with and without the flag
using the same prepared split, seed prompt and metric budget; also report the
additional analyst tokens and runtime. Reserve an independent final evaluation
for generalization claims.

## Verification on 9 October 2026

All **123** relevant matcher, optimizer, analysis, failure-classification and
statistical-comparison tests passed. They include a real GEPA engine with fake
models to verify report injection, separate usage accounting and unchanged
metric-call accounting, plus artifact access, split/version isolation,
pagination, JSON-section reads, repeated-measurement counting, citation
validation and failure fallbacks.

A live Gemma smoke check used copies of the earlier manager-only diagnostic's
**60 saved evaluations of 20 training studies**. It made no new matcher or
embedding calls. The final check completed with **six analyst LLM calls**, reading
five artifacts (one catalog and four evaluation artifacts), and produced two
findings supported by references to three inspected cases. The fourth inspected
evaluation was a successful case. Read volume was 78,859 characters; cumulative
model usage was 88,303 input and 2,364 output tokens. Input usage includes the
conversation context resent across calls, not just unique file content.

The [saved report](../.cache/study_matcher/development_checks/artifact-analyst-smoke-v4/failure_analysis/001/report.json),
[transcript](../.cache/study_matcher/development_checks/artifact-analyst-smoke-v4/failure_analysis/001/transcript.json),
and [source provenance](../.cache/study_matcher/development_checks/artifact-analyst-smoke-v4/smoke_provenance.json)
are retained. Three earlier smoke attempts were rejected for malformed or
unsupported reports and remain recorded separately. The final implementation
uses conversation messages, code-extracted overviews and read-ID citations to
avoid relying on the model to copy JSON quotations exactly.

Completion demonstrates a working analysis/proposal interface, not improvement
in matcher accuracy. In particular, the smoke report suggests stronger inspection
rules from a small number of cases; those may be too broad. Its confidence is
model-reported, not statistical confidence. GEPA should treat such recommendations
as experimental hypotheses, check them against case evidence, and retain the
existing utility and replay tests. No prompt change or full GEPA run was launched
by this smoke check.
