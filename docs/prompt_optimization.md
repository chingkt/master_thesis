# Prompt optimization on Alessandro

For comparison-first optimization on fixed evidence, see the
[standalone study-comparison GEPA guide](comparison_only_gepa.md). It has a separate
dataset and scorer; it does not optimize the whole search-and-decision workflow.

For the current implementation of numerical feedback, case evidence, the optional
artifact analyst, and replay, see [What GEPA receives during prompt optimization](gepa_feedback_flow.md).
That guide distinguishes current v8 behavior from the historical experiments below.

For the new manager/comparison experiment with replay, see
[Alternating manager and comparison optimization](#alternating-manager-and-comparison-optimization).
The original manager-only workflow below remains supported.

For the later cohort that mixes the 2,000-study seed sweep's 275 failures
with 725 successes, see [the hard-case GEPA guide](alessandro_hard_gepa.md).

The development corpus is Alessandro. `matcher.alessandro.toml` selects 1,000
studies for GEPA: 800 training and 200 validation. The existing 100-study
Alessandro MVP sample is excluded from both splits, so this experiment uses
1,100 distinct Alessandro studies altogether. The later Cochrane MeSH run is a
generalization evaluation, not GEPA training or validation. Historical
Cochrane GEPA runs are exploratory and should not be reported as Alessandro
optimization results.

## Data flow

1. `optimize-prepare` loads Alessandro, excludes the Alessandro MVP study IDs,
   and draws a deterministic, proportionally stratified training set. Validation
   contains 100 multi-publication (`match_existing`) and 100 singleton
   (`create_new`) studies. It writes distinct study IDs, one query per study,
   publication profiles, and source hashes. In multi-publication cases, the
   query publication is hidden from search.
2. `optimize-index` makes separate Qdrant collections for training and
   validation. It uses the persistent embedding cache, so already embedded
   publications are reused. The command audits index integrity and retrieval,
   then marks valid examples eligible. Valid targets beyond the first search
   page remain eligible because retrieval is part of the matcher task. If
   validation eligibility differs by decision class, excess cases are held
   in reserve to maintain a balanced validation score.
3. `optimize-prompt` runs GEPA `optimize_anything` with the existing manager
   prompt as seed. The matcher, tools, retrieval configuration, and decision
   schema stay fixed. GEPA scores exact decisions (`1`), missed existing
   studies (`0`), and other errors (`-1`). Its Gemma reflection model receives
   case-aliased failure evidence, including publication excerpts, comparison
   results, retrieval rank, tool use, and inspection/comparison coverage.
   Each proposal includes a separately saved hypothesis. Candidate prompts are judged on the
   validation split. The 8,000 metric-call budget is a ceiling, not the
   expected number of model requests. The 25 proposed iterations with
   32-case minibatches permit coverage of all 800 training cases; the
   `require_full_train_coverage` setting checks observed coverage before
   recording a successful optimization result.
4. The run writes the seed and best prompts, candidate lineage, evaluation
   records, provenance, hashes, token totals, and estimated cost. It does not
   automatically run the separate MVP sample. Use `optimize-evaluate` for a
   paired seed/best comparison after the optimized prompt is frozen. Because
   the MVP has informed prior agent development, describe it as an internal
   development check, not a pristine final test.

## Commands

```bash
.venv/bin/pip install -r requirements-optimizer.txt
.venv/bin/python matcher.py optimize-prepare --config matcher.alessandro.toml
.venv/bin/python matcher.py optimize-index --config matcher.alessandro.toml
.venv/bin/python matcher.py optimize-prompt --config matcher.alessandro.toml \
  --run-id alessandro-manager-1k-v1 --budget 8000
.venv/bin/python matcher.py optimize-evaluate --config matcher.alessandro.toml \
  --optimization-run alessandro-manager-1k-v1 --prompt seed \
  --run-id alessandro-manager-1k-seed-mvp
.venv/bin/python matcher.py optimize-evaluate --config matcher.alessandro.toml \
  --optimization-run alessandro-manager-1k-v1 --prompt best \
  --run-id alessandro-manager-1k-best-mvp
```

Preparation is offline. Indexing needs Qdrant and calls OpenAI embeddings only
for inputs absent from the persistent cache. Optimization needs Qdrant, the
Gemma matcher endpoint, and `GEPA_REFLECTION_MODEL`. The configured reflection
model uses the same Gemma server; it does not require a separate paid OpenAI
reflection model. Change the cohort `name` and run ID for a new experiment.
Changing `optimization_studies` changes the sample size; the 20% validation
fraction and 50% existing-study validation fraction scale with it. Increase
the metric-call budget and candidate-proposal count for larger cohorts.

The later full 32,403-study Cochrane MeSH application requires its own index
and batch run. Its larger candidate pool changes retrieval difficulty. Reserve
a study-disjoint Cochrane evaluation set not previously examined during agent
development, and assess both decision classes, uncertainty, latency, and cost
after freezing the architecture and prompt.

## Evidence-driven proposals and optional regression replay

The current optimizer supplies the reflector with the actual tool interface,
enabled routes, pagination rules, manager/comparison limits, full-text setting,
and exact `+1/0/-1` utility. Search tools derive their query from the incoming
publication: their `rationale` parameter does not change the query. Comparison
loads candidate details itself and counts as inspection. The reflector is told
to make one coherent behavioral change, use feasible stopping conditions, and
preserve successful behavior.

Each reflection call returns a structured hypothesis and the complete prompt.
Only the prompt is used by the matcher. Malformed reflection output is logged
and replaced by the unchanged parent; unchanged prompts cannot pass acceptance.
Dataset identifiers and reflection aliases remain forbidden in candidate prompts.

Training feedback includes expected/actual decisions, bounded query and reference
companion excerpts, comparison evidence, search attempts, and inspected candidates.
Identifiers use consistent aliases within each case. Reference companion evidence
is explicitly marked as training feedback; it is never added to matcher inputs.
Large sections are shortened with truncation markers. Validation gets outcome
summaries only. Automatic failure scope separates manager, comparison, retrieval,
execution, data/reference and unknown failures; this is not manual adjudication.
Scoring and labels remain unchanged. Comparison-prompt optimization is a separate
experiment described below; it was not part of the completed manager-only v3 run.

These optional `[prompt_optimization]` keys have the following defaults:

```toml
feedback_mode = "evidence"       # "summary" provides the previous brief feedback
feedback_max_chars = 12000       # maximum evidence excerpt characters per case
regression_replay_size = 0       # off for the first feedback/context experiment
regression_max_regressions = 0
# reviewed_feedback_path = "reviews/optimizer-training.jsonl"
```

The defaults apply without editing the existing config or rebuilding its prepared
data/index. For a subsequent replay experiment, use `regression_replay_size = 16`.
Explicit config edits change the config hash: rerun `optimize-prepare` and
`optimize-index` for that config, preserving the same sample seed and sizes. Existing
publication embeddings are served from the persistent cache. Preserve old run
directories and use a fresh run ID. The current command refuses resume/overwrite
of a nonempty run directory.

Replay runs only after strict improvement on the proposal's 32-case minibatch.
It selects up to the configured number of earlier training cases, reserving
roughly half for prior accepted fixes and half for earlier successes, filling
unused slots from either group. The current minibatch is excluded. Parent and
proposal are freshly evaluated on the same replay cases. Acceptance requires
nondecreasing replay utility and no more than `regression_max_regressions`
correct-to-wrong changes. Earlier fixes still wrong are also reported, including
those already lost by the selected parent. An empty initial pool adds no calls.
This is a development check, not an independent test of generalization.

Replay uses up to `2 × regression_replay_size` additional matcher evaluations per
promising proposal. These are added to GEPA's metric-call count and the same budget;
the gate reserves room for full validation and rejects a proposal if there is not
enough remaining budget. It makes no embedding calls. The 25-proposal limit,
32-case minibatch, 800/200 split, Gemma reflection model and scorer are unchanged.

Review notes are optional JSONL, one eligible **training** query per row:

```json
{"query_id":"<eligible train query_id>","review_status":"reviewed","label_status":"confirmed","analysis":"Explain why the observed decision was wrong or right.","evidence":"Relevant evidence and its source."}
```

Allowed label statuses are `confirmed`, `uncertain`, and `disputed`. Notes never
override labels or scores. The reflector is instructed not to derive a general
rule from an uncertain/disputed label. Duplicate, unreviewed, unknown or non-training
query IDs cause an error. Convert only reviewed training-case findings from manual
reports into this artifact; do not attach reports containing validation or test
analysis. The run snapshots and hashes the input notes for reproducibility.

New artifacts in each optimization run:

| Artifact | Purpose |
|---|---|
| `reflection_context.json` | Actual tool contract, limits, objective and feedback version |
| `proposal_hypotheses.jsonl` | Intended failure fix, expected effect, preserved behavior and regression risk; parent/child hashes |
| `proposals/NNN.json` and `.txt` | Exact reflection request/response and candidate prompt, including rejected proposals |
| `proposal_decisions.jsonl` | Paired minibatch scores, fixed/broken case IDs, acceptance reason and optional replay details |
| `metric_evaluations.jsonl` | Persisted reflection feedback, automatic failure scope and evaluation phase |
| `optimization_summary.json` | Exact/balanced accuracy, class metrics, failure counts and replay call count |
| `provenance_manifest.json` | Settings, note hash and optimizer source hashes |

For attribution, first compare corrected runs using the same cohort and budget.
To isolate richer case evidence specifically, vary only `feedback_mode` between
`summary` and `evidence`; both use the same new tool context and proposal protocol.
Then assess replay in a separate experiment. Final statistical comparisons use
the existing paired comparison workflow after prompts are frozen. Do not compare
the old cache-contaminated validation scores to new scores as evidence of a gain.

## Alternating manager and comparison optimization

The next experiment keeps the `+1/0/−1` utility, 800/200 hard-mix cohort,
32-case minibatches, 25-proposal limit, eight workers, fixed tools and existing
indexes. It starts from the original manager and comparison seeds, rather than
silently adopting C8. No aggregate failure summary is added to reflection.

```bash
.venv/bin/python matcher.py optimize-prompt \
  --config matcher.alessandro-hard-gepa.toml \
  --run-id alessandro-hard-mix-1k-dual-replay-v4 \
  --components manager comparison \
  --regression-replay-size 16 \
  --budget 8000
```

These are recorded run-time options: no config file change, preparation,
re-indexing or new embedding calls are needed. Run from the repository root.
Qdrant and the configured Gemma endpoint must be available as for previous runs.
Use a fresh run ID; existing run directories cannot be resumed or overwritten.

GEPA receives a dictionary with `manager` and `comparison` prompt components
and uses its built-in `round_robin` selector. It revises one component per
proposal and evaluates the complete matcher with that prompt pair. The other
component stays fixed during the proposal. GEPA tracks rotation per selected
parent candidate, so switching branches or skipping perfect minibatches can
prevent a strictly alternating global log. No custom component scheduler is used.

Reflection receives the current component, its partner prompt, the existing
training minibatch evidence and the component's actual contract. The comparison
subagent has no search tools and must retain its structured evidence output;
it does not make the manager's terminal decision. Both components receive the
same end-to-end utility signal, not separate weighted objectives.

Promising proposals replay up to 16 earlier training examples (approximately
half earlier fixes and half successes), excluding the current minibatch.
Both complete prompt pairs are freshly evaluated. Acceptance requires
nondecreasing replay utility and zero new correct-to-wrong transitions under
the configured `regression_max_regressions = 0` default. Early iterations can
have a smaller or empty pool. This protects a sample of earlier behavior, not
every previous success, and still admits model variability. Replay and subsequent
validation share the 8,000-call budget; with all 25 proposals passing, the nominal
ceiling is 200 + 25 × (64 + 32 + 200) = 7,600 evaluations before cache savings.

The saved `seed_prompts.json` and `best_prompts.json` each contain **both**
prompts. The compatibility files `seed_prompt.txt`/`best_prompt.txt` contain
only the manager; `seed_comparison_prompt.txt`/`best_comparison_prompt.txt`
contain the corresponding comparison component. Each evaluation records a
whole-candidate hash and separate component hashes. Proposal hypotheses name
the changed component, and proposal JSON files save the full proposed pair.
GEPA's budget count and actual evaluator-record count can differ when its
adapter reuses cached training evaluations; the summary reports both.

After completion, `optimize-evaluate --prompt seed` and `--prompt best` load
the saved pair, validate recorded component hashes, and run both components:

```bash
.venv/bin/python matcher.py optimize-evaluate \
  --config matcher.alessandro-hard-gepa.toml \
  --optimization-run alessandro-hard-mix-1k-dual-replay-v4 \
  --prompt seed --run-id alessandro-dual-replay-v4-mvp-seed
.venv/bin/python matcher.py optimize-evaluate \
  --config matcher.alessandro-hard-gepa.toml \
  --optimization-run alessandro-hard-mix-1k-dual-replay-v4 \
  --prompt best --run-id alessandro-dual-replay-v4-mvp-best
```

Legacy manager-only artifacts remain readable. A dual run with a missing
prompt-pair artifact fails rather than reverting to the default comparison
prompt. Ordinary matcher defaults are unchanged. Record a reviewed version
summary and use `compare-runs` for the later paired statistical comparison.
This experiment changes both the optimized components and replay acceptance;
it measures their combined effect, not their separate causal contributions.

## Manager-only experiment (9 October 2026)

`agent.comparison_enabled = false` removes the comparison subagent and adds a
manager instruction to inspect and compare plausible candidate studies directly.
Use `--components manager` in this mode. `--seed-prompt PATH` starts GEPA from a
saved manager prompt; the effective seed and architecture mode are recorded.

The prepared configuration, live diagnostic results, and next GEPA command are
in [the manager-only development report](manager_only_development_2026-10-09.md).
Identifier normalization now includes author-field registry IDs without changing
embedding inputs. Training reflection includes observed route/depth gaps and
minibatch counts; utility is unchanged. Full evaluation traces are saved separately
from bounded reflection evidence, and validation traces are never sent to reflection.

## Separate failure-analysis stage

`optimize-prompt --analyze-failures` adds a separate LLM analyst with read-only,
paginated access to full training traces, retrieval audits, metadata and reviewed
notes. It supplies a cited report to GEPA before each proposal, with deterministic
counts for the selected parent version. See [configuration, limits and the run
command](gepa_artifact_failure_analysis.md). The flag works with the existing
prepared dataset; analyst calls and tokens are accounted separately.
