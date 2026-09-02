# Agentic Publication-to-Study Matcher

## Objective

Given one incoming PubMed publication, return the existing Cochrane study to
which it belongs or suggest creating a new study. The primary evaluation uses
the MeSH evaluation corpus and emphasizes studies with more than one linked
publication. The system is independent of Meerkat and Medidex, although it uses
the useful retrieval pattern of storing publication vectors and grouping their
nearest neighbours by study.

## Evaluation Design

For every multi-publication study, one PubMed publication becomes the incoming
query. The publication with the latest known year is selected; PMID provides a
deterministic tie-breaker. During that query, the selected publication is
excluded from retrieval and candidate details. The study's other PubMed and WHO
publications remain searchable. This simulates receiving a publication that is
not yet linked while preventing the vector store from returning the publication
itself.

Singleton PubMed studies supply the new-study cases. Once their only publication
is excluded, no representation of their study remains searchable. The complete
benchmark design uses all multi-publication studies and a category/year-matched
singleton sample for balanced headline metrics, with all singleton studies as a
secondary analysis.

Wrong-study assignments count as one false positive and one false negative.
Reports include exact-study precision, recall and F1, new-study metrics,
candidate recall at 1, 5, 10 and 20, mean reciprocal rank, latency, steps, tool
calls, token usage, and stratification by category, year, study multiplicity,
WHO evidence, and PDF evidence.

## Architecture

The matcher is a standalone Python package. LangChain supplies a common model
interface so the manager and specialist agents can use OpenAI, Anthropic,
Gemini, Bedrock, Hugging Face, OpenRouter, or another supported provider. The
provider and model are runtime configuration; neither is fixed by the code.

The manager initially receives only the incoming publication record and tool
descriptions. It may search for candidates, inspect candidate publications,
invoke specialist agents, or return a structured decision immediately. It owns
the final decision and may autonomously stop at any point. A configurable
LangGraph recursion limit prevents an infinite tool loop, and exhausted runs are
reported as failures rather than silently treated as new studies.

Specialist capabilities planned for the complete system are:

- grouped hybrid candidate retrieval using dense embeddings, lexical search,
  and normalized exact identifiers;
- AI-based, structured comparison of population, intervention, comparator,
  outcomes, design, sample size, authorship and dates;
- deterministic checks that sufficient evidence was collected before a
  `create_new` decision;
- targeted search over verified local full text;
- contradiction-focused decision verification.

Each capability can be removed from the manager's tool set for an ablation. The
report distinguishes tool availability from actual calls because the manager
decides autonomously whether a tool is needed.

### Planned evidence-tool extension

The next matcher iteration keeps the manager as the only planning agent and
extends the evidence available to it through five narrowly scoped tools:

1. `search_candidate_studies` performs hybrid retrieval. Dense retrieval means
   cosine-similarity search over publication embedding vectors and supports
   semantically similar wording. A lexical BM25 or sparse-vector retrieval leg
   preserves exact biomedical terms such as drug names, trial acronyms and
   author names. A deterministic identifier leg normalizes and looks up DOI,
   trial-registration number, protocol identifier and canonical URL variants.
   Results from the three legs are fused and grouped by study, while retaining
   each leg's rank and evidence contribution for audit and ablation.
2. `get_candidate_study` returns complete profiles only for studies disclosed
   by candidate search. This preserves the existing candidate-access boundary.
3. `compare_candidate_studies` invokes an AI evidence verifier. It classifies
   every available comparison dimension as supporting, conflicting or unknown
   and cites the source fields or publication IDs behind the judgment. Code may
   normalize dates, identifiers and numeric sample sizes first, but the model
   interprets whether population, intervention, comparator, outcomes, design,
   recruitment period and other clinical descriptions are compatible. It must
   not collapse missing information into disagreement or force a match.
4. `check_evidence_coverage` is deterministic. Before accepting a `create_new`
   decision, it reports whether candidate search was performed at adequate
   depth, whether identifier and lexical retrieval ran, which disclosed
   candidates were inspected and compared, whether contradictory evidence is
   unresolved, and which evidence routes were unavailable. The manager may
   continue gathering evidence after this check, but the final trace records
   any uncovered requirement.
5. `read_full_text_evidence` searches locally verified PDFs for a focused
   question. It returns short excerpts with publication ID, page number,
   extraction method and file hash rather than adding an entire PDF to the
   manager context. Full text is optional evidence: its absence cannot count as
   evidence against a match.

Identifier resolution is deterministic but is part of hybrid search rather
than a separate agent-facing tool. Formatting variants such as a DOI URL and a
bare DOI resolve to one normalized key. A key associated with exactly one study
is returned as unique exact evidence; a key associated with multiple studies is
marked ambiguous and cannot establish a match by itself. This makes exact
retrieval inexpensive and reproducible while leaving clinical interpretation
to the model.

The AI evidence verifier is the only additional specialist required by this
iteration; it evolves the existing candidate-comparison subagent rather than
adding an overlapping agent. A separate planner is deferred because the manager
already selects and sequences tools. Explanations are rendered after the final
decision from structured evidence, reason codes and provenance and therefore do
not require a decision-making agent. A full-text analyst, table/figure parser,
and independent final-decision auditor remain optional later ablations.

The final architecture does not include Reflexion, an Action Reflector, or a
reflection ablation. Reflexion and GEPA differ operationally, but both use
model-generated feedback from evaluated behavior to improve later behavior.
For a focused thesis experiment, GEPA is the sole prompt-improvement method.
GEPA runs only on the development splits, produces a versioned optimized prompt,
and the selected prompt is then frozen before held-out evaluation. The runtime
matcher has no reflector model, episodic reflection memory, or access to
evaluation labels.

Year, language, location, trial status and publication type are normally soft
ranking or comparison evidence rather than hard filters. Publications from one
study can appear in different years or languages, report different sites, or
describe status at different points in time. Hard filtering is reserved for
constraints whose incompatibility is defined and tested explicitly.

## Vector Store

The implemented MVP stores one dense embedding point per publication in Qdrant.
The payload contains only stable lookup fields: publication ID and type, study
ID, year, and the hash of the text that was embedded. Full publication and
study profiles remain in deterministic local JSONL files.

The planned hybrid extension keeps one logical point per publication and adds a
sparse lexical representation alongside the dense vector. Normalized exact
identifiers are stored in indexed payload fields or a deterministic local
inverted index. The collection name and manifest include the dense model,
sparse model or tokenizer, fusion configuration, and identifier-normalization
schema so that retrieval changes cannot silently reuse an incompatible index.

Search excludes the incoming publication ID and groups nearest publication
points by study ID. WHO TrialSearch records are candidate evidence but are never
queries. Their embedding text is parsed from public/scientific titles,
conditions, interventions, outcomes, design, population, target sample size,
and countries. PubMed embedding text contains title and abstract. Study IDs,
benchmark labels, category-selection labels, and Cochrane deduplication evidence
are never embedded or shown to the agent.

OpenAI `text-embedding-3-small` is the first embedding provider. The matcher
keeps the standard LangChain embedding interface and creates a separate Qdrant
collection for each provider, model, dimension and profile-schema combination.
A local scientific-document model such as SPECTER2 can later be evaluated as an
embedding ablation.

## Decision Contract

The validated response is either:

```json
{
  "decision": "match_existing",
  "matched_study_id": "study:abc",
  "new_study_suggestion": null,
  "evidence_publication_ids": ["pmid:123"],
  "reason_codes": ["semantic_similarity", "compatible_population"]
}
```

or `create_new`, where `matched_study_id` is null and
`new_study_suggestion` contains a concise label and seed publication ID. A
matched study and cited evidence publications must have been revealed through
the input or a prior tool call. The response deliberately omits a numeric
confidence value because an uncalibrated model-generated score is difficult to
interpret and would not provide a reproducible measure of decision reliability.
Decision quality is instead assessed from the cited evidence, reason codes, and
benchmark metrics.

## System-Prompt Optimization

System prompts will be optimized with GEPA's direct
`optimize_anything` API. DSPy is not part of the matcher runtime or optimization
path. LangChain, Qdrant, the manager tool loop, the comparison subagent, and the
structured decision contract remain unchanged. GEPA treats the system prompt as
the text candidate being optimized and calls an evaluator that runs the existing
LangChain matcher on one labeled benchmark query. Dataset preparation and saved
trace analysis are offline, but an optimization run is networked when either the
matcher or reflection model is provided through a hosted API.

The first optimization target is the manager prompt while the comparison prompt
is held fixed. This isolates whether changes improve retrieval depth, candidate
inspection, and final decision behavior. A later ablation may optimize a
two-component candidate containing both `manager_prompt` and
`comparison_prompt`. The optimized prompts are exported as ordinary text and
loaded by the same provider-configurable matcher used for the baseline.

The evaluator returns a scalar score plus actionable diagnostic information from
the saved query trace. Feedback distinguishes at least these failure modes:

- the correct study was outside the maximum retrievable candidate set;
- the correct study was retrieved but not inspected;
- the correct study was inspected but rejected by the comparison subagent;
- the comparison evidence supported the correct study but the manager returned
  another decision;
- the manager selected the wrong existing study;
- the run cited unavailable evidence, exceeded its step limit, or failed schema
  validation;
- the benchmark association appears questionable because the searchable
  companion evidence is semantically inconsistent with the query.

The primary score rewards the exact existing-study assignment or correct
new-study decision. Wrong-study assignment receives the strongest penalty.
Secondary feedback reports evidence validity, retrieval rank, candidate
inspection, comparison outcome, tool calls, latency, and token usage. Cost and
tool efficiency remain secondary objectives: they must not improve by reducing
exact-match performance.

Prompt optimization must not use the 100-query MVP test set as both training data
and reported evaluation data. Optimization and validation studies are sampled
from additional MeSH-corpus studies, with disjoint study-level splits and fixed
seeds. The existing 100-query benchmark remains an untouched test set. Dataset
construction also audits whether a withheld publication leaves meaningful
searchable evidence. Impossible or questionable associations are reported
separately and cannot teach the optimizer to make unsupported matches.

Each optimization run stores:

- seed and best prompts with SHA-256 hashes;
- train, validation, and test study/query IDs;
- GEPA engine, reflection-model, budget, parallelism, cache, and random-seed
  configuration;
- every candidate score and trace-derived feedback record;
- optimization and task-model token usage and estimated cost;
- baseline and optimized metrics on the same untouched test set.

Initial runs use a small metric-call budget and low parallelism to validate the
evaluator. Full optimization begins only after baseline reproducibility,
failure-classification tests, cache behavior, and cost reporting are verified.

## Failure Analysis

Failure categories are derived deterministically from benchmark labels and the
observable execution trace. They are not inferred from a model-generated
confidence value or hidden chain-of-thought. Each incorrect query receives one
outcome, one primary cause, and zero or more secondary diagnostic tags. The
primary cause is the earliest trace stage at which the correct outcome became
unavailable or was discarded.

The outcome classes are:

| Expected outcome | Observed outcome | Outcome class |
|---|---|---|
| Existing study | Correct study | Correct |
| Existing study | `create_new` | Missed existing study |
| Existing study | Different study | Wrong-study assignment |
| New study | `create_new` | Correct |
| New study | Existing study | False match |
| Any | No valid response | Execution failure |

A wrong-study assignment contributes both one false positive and one false
negative to the exact-study metrics. Outcome classes describe what was wrong;
the primary causes below describe where it went wrong.

Primary causes are assigned in this order:

1. **Benchmark or data failure.** Withholding leaves no companion publication,
   the expected study or its remaining publications are absent from the index,
   required profile content is empty or malformed, or manual review finds the
   benchmark association questionable. Such cases are reported separately and
   excluded from prompt-optimization examples.
2. **Retrieval failure.** A deterministic retrieval audit cannot return the
   expected study at the configured audit depth, or its rank exceeds the
   maximum depth exposed by the search tool. The subtypes are
   `target_not_retrieved` and `target_outside_tool_limit`.
3. **Search orchestration failure.** The expected study is retrievable, but the
   manager does not search, requests fewer results than the target's attainable
   rank, or repeats searches without proceeding to useful candidate inspection.
   The middle case is `insufficient_search_depth`.
4. **Candidate inspection failure.** The expected study appears in disclosed
   search results but is not inspected, or it is inspected but omitted from the
   comparison request when comparison is needed.
5. **Comparison failure.** The expected study is supplied to the comparison
   subagent, but the subagent rejects it, labels it contradictory, or prefers an
   incorrect candidate despite adequate evidence.
6. **Final decision failure.** Structured comparison evidence supports the
   expected study but the manager returns `create_new` or another study, or the
   comparison rejects the candidates but the manager forces a match.
7. **Execution failure.** The run reaches its step limit, encounters a model or
   tool error, returns an invalid schema, cites undisclosed evidence, or remains
   incomplete after interruption.

For an existing-study error, classification checks benchmark validity and index
presence first, then the expected study's independent retrieval rank, disclosure
to the manager, inspection, inclusion in comparison, comparison result, and
final decision in that order. For a false match on a new-study query, the
subtypes are `premature_false_match` when no candidate was inspected,
`insufficient_verification` when a candidate was not compared,
`comparison_false_support` when the specialist supported the distractor, and
`manager_overrode_contradiction` when the manager ignored contrary specialist
evidence.

Secondary tags preserve useful context without changing the primary cause. They
include the expected-study rank, requested search depth, number and type of
remaining companion publications, WHO-only evidence, sparse title or abstract,
conflicting population or intervention, shared authorship without stronger
evidence, exact registration-ID evidence, invalid evidence references, and step
limit or provider errors.

Every run must preserve enough machine-readable information to reproduce this
classification without another LLM call:

- the expected decision and expected study ID in a ground-truth file kept hidden
  from the agent;
- the query publication ID and the IDs of searchable companion publications;
- an index-membership audit for the expected study and each companion
  publication;
- per-query independent retrieval results through the configured maximum audit
  depth, including study ID, rank, similarity score, and contributing
  publication IDs;
- every manager search request and its requested depth, ordered results disclosed
  to the manager, and query-publication exclusion status;
- every inspected study ID and the exact candidate profile returned;
- every comparison request and its structured compatible, contradictory, best
  candidate, and evidence fields;
- the final structured decision, evidence IDs, and reason codes;
- schema, tool, provider, timeout, interruption, and step-limit failures;
- prompt, model, embedding, collection, configuration, source-data, and trace
  schema hashes.

Run completion writes these audits automatically. The standalone `diagnose`
command can create or refresh them for an archived run without an embedding or
LLM request because it queries Qdrant with the publication's stored vector. It
generates `index_audit.jsonl`, `retrieval_audit.jsonl`,
`diagnostic_cases.jsonl`, `failure_cases.jsonl`, `failure_summary.json`,
`failure_summary.csv`, `manual_adjudication_template.jsonl`, and a hash manifest.
`manual_adjudication.jsonl` is initialized once and never overwritten, keeping
reviewer decisions separate from reproducible generated output.

Automatic labels are followed by manual review of every failure in the MVP.
Reviewers inspect the query, the expected study's remaining publications,
retrieved candidates, and recorded evidence. Questionable benchmark associations
remain a separate category instead of being forced into an agent-failure class.
For larger experiments, a fixed stratified audit sample and reviewer agreement
are reported. GEPA receives the primary cause and relevant trace facts as
diagnostic feedback, but benchmark/data failures and impossible retrieval cases
do not become prompt-optimization examples.

## Reproducibility

Every sample, Qdrant collection and run records source hashes, configuration,
model identifiers, profile schema, selected study and query IDs, prompts, local
tool traces, token usage, outputs, and failures. Credentials remain in the
ignored `.env`. LangSmith tracing is not required; canonical JSONL traces are
stored locally and runs can resume after interruption.

## MVP

The first implementation validates the architecture on 100 deterministic studies:

- 80 studies with more than one publication;
- 20 singleton studies;
- seed `study-matcher-mvp-v1`;
- approximate stratification by MeSH category, query year, and WHO evidence.

The MVP implements offline sample preparation, structured WHO parsing, OpenAI
embeddings, one Qdrant point per publication, self-excluding grouped retrieval,
a LangChain manager, and one stateless candidate-comparison subagent. The manager
has tools to search studies, fetch only previously discovered candidates, and
invoke the comparison specialist. The maximum is 12 graph steps.

Independent benchmark queries are evaluated concurrently using the configured
`agent.evaluation_workers`. Model and retrieval work runs in worker threads, but
predictions and traces are committed by the main thread in deterministic query
order. Resume therefore remains safe after interruption. GEPA metric evaluations
use the separate `prompt_optimization.max_workers` setting.

```bash
docker compose -f docker-compose.matcher.yml up -d
.venv/bin/python matcher.py verify --config matcher.toml
.venv/bin/python matcher.py prepare --config matcher.toml
.venv/bin/python matcher.py index --config matcher.toml
.venv/bin/python matcher.py run --config matcher.toml --sample mvp
.venv/bin/python matcher.py evaluate --config matcher.toml --run latest
.venv/bin/python matcher.py diagnose --config matcher.toml --run latest \
  --audit-depth 100
.venv/bin/python matcher.py visualize --config matcher.toml --run latest
.venv/bin/python estimate_matcher_cost.py --config matcher.toml --run latest
.venv/bin/python matcher.py trace --config matcher.toml --run latest \
  --query-id query:pmid:31503147
```

### Direct GEPA prompt optimization

The manager system prompt is the only optimized component in the first
experiment. The comparison-subagent prompt, tools, response schema, embedding
model, and retrieval configuration remain fixed. The original 100-study MVP
sample is an untouched test set. Optimization uses an additional deterministic,
study-disjoint sample with 120 training studies and 30 validation studies. Each
split is drawn jointly from the full eligible study pool; multi-publication and
singleton studies are neither sampled nor optimized separately. A single
proportional stratification includes expected decision type alongside MeSH
category, query-year range, and WHO availability so that the smaller validation
split still represents both matching outcomes without imposing fixed quotas.

```bash
.venv/bin/pip install -r requirements-optimizer.txt

.venv/bin/python matcher.py optimize-prepare --config matcher.toml
.venv/bin/python matcher.py optimize-index --config matcher.toml
.venv/bin/python matcher.py optimize-prompt --config matcher.toml \
  --run-id manager-prompt-v1 --budget 300
.venv/bin/python matcher.py optimize-evaluate --config matcher.toml \
  --optimization-run manager-prompt-v1
```

`optimize-prepare` is offline. `optimize-index` calls the configured embedding
API. `optimize-prompt` calls both the task model and the GEPA reflection model;
it is therefore not an offline operation. `optimize-evaluate` is an explicit,
separate held-out test run and is never invoked automatically by GEPA.

Each optimization run stores the seed and best prompts, every GEPA candidate and
its lineage, validation scores, de-identified reflective feedback, full local
per-query diagnoses, input hashes, package versions, token totals, and an
estimated task-model cost under `.cache/study_matcher/prompt_optimization/runs/`.
Candidate prompts containing sampled identifiers, confidence-output requests,
or excessive text are rejected. The reflection feedback discloses failure type,
retrieval rank, inspection/comparison coverage, and tool counts, but not study,
publication, or registry identifiers.

The default live run evaluates at most 300 matcher cases and proposes at most
eight new prompts. Reflection skips cases on which the current prompt is already
perfect, concentrating proposals on observed failures. Every accepted proposal
is still evaluated against the complete validation split.

`evaluate` always writes `cost_estimate.json` beside the run metrics. The
standalone estimator recalculates the same report without rerunning retrieval
or the agents. Pricing is configured in `matcher.toml`, including its effective
date and source URLs, so changing provider or model requires an explicit rate
update instead of silently applying an incompatible price.

The public `evaluate` command also generates a metrics dashboard and three
deterministically selected case-study SVGs: a correct existing-study match, an
existing-study miss, and a correct new-study decision. Each case figure combines
the observable action sequence with short query, candidate-study, and source-study
publication summaries. `visualize` regenerates the figures from saved artifacts
without making embedding or LLM requests.

### Provenance and auditability

Every new run writes `provenance_manifest.json` before its first model call.
The manifest preserves exact manager and comparison prompts and hashes, model
and embedding configuration, Qdrant collection, dependency versions, Git state,
and SHA-256 hashes of matcher source and sample inputs. Resume is rejected when
the configuration or matcher source differs from the manifest.

Each query trace contains an ordered event ledger with the publication presented
to the manager, every tool's arguments and result, candidate details disclosed to
the manager, structured comparison-subagent evidence, observable model tool-call
metadata and token usage, and the final structured decision. Ground truth remains
separate and is never supplied to the manager. The trace deliberately does not
claim to record hidden chain-of-thought; reproducible audit evidence consists of
observable actions, retrieved records, structured rationale, evidence publication
IDs, and reason codes.

Preparation is entirely offline. Indexing requires `OPENAI_API_KEY`; agent runs
also require `MATCHER_LLM_PROVIDER` and `MATCHER_LLM_MODEL`. Automated tests use
fake embeddings, an in-memory Qdrant client, and deterministic fake model
responses, so they never make model-provider requests.
