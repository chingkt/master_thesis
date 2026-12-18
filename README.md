# Reproducible Cochrane Pipeline

## Publication-to-study linkage benchmark

[Study mapping CSV](thesis/benchmark/study_mapping.csv) · [Evaluation protocol and validation](thesis/benchmark/README.md) · [Cochrane HTML parser](src/cochrane_pipeline/cochrane_parser.py)

The benchmark contains 32,403 queries drawn from 72,545 studies. Use the mapping to reconstruct the reference assignments after hiding each incoming publication. The parser is needed only for building a corpus from saved review pages.

[Evaluation implementation](thesis/benchmark/IMPLEMENTATION.md) · [Thesis PDF](latex/build/main.pdf)

## Pipeline

This repository builds study-publication datasets from Cochrane review HTML. It keeps only included studies, deduplicates PubMed publications and studies, enriches publication metadata, augments eligible studies with WHO TrialSearch pages, and then selects MeSH categories. OpenAlex and downloaded-PDF coverage are computed independently of dataset membership.

WHO TrialSearch HTML records are publications throughout the schemas, links, statistics, and evaluation rules. Their `publication_type` distinguishes them from PubMed articles.

The standalone agentic publication-to-study matcher is documented in
[`docs/study_matcher_plan.md`](docs/study_matcher_plan.md). Its MVP uses a
deterministic 100-study sample from the final MeSH evaluation corpus, Qdrant for
publication embeddings, and a provider-configurable LangChain manager agent.
Each publication point contains a general vector and independently searchable
participants, intervention, condition, and outcome vectors. These searches can
be enabled or removed separately for ablation experiments.

For dataset lineage, agent interfaces and GEPA debugging, start with the
[visual system map](docs/diagrams/gepa/index.html) and its
[reading guide](docs/diagrams/gepa/README.md). Six diagrams are available in
Mermaid, PlantUML and editable draw.io formats, with actual saved analyst and
reflector input/output examples.

The current manager and comparison subagent use the chair-hosted Gemma model
through LangChain's OpenAI-compatible Chat Completions transport. Set
`GEMMA_API_KEY`, `GEMMA_BASE_URL`, `MATCHER_LLM_PROVIDER=openai_compatible`, and
`MATCHER_LLM_MODEL` in the ignored `.env`. The matcher routes embedding requests through OpenRouter. Set `OPENROUTER_API_KEY` when generating vectors.
The configured `reasoning_effort` is forwarded to both the OpenAI-compatible
Gemma transport and the native OpenAI transport, allowing model comparisons to
use the same reasoning mode.
Each matcher query has its own LangGraph message state: tool results remain in
that query's conversation, while no memory is persisted across benchmark queries.
Gemma's server advertises a 262,144-token context window. Both matcher configs
disable context compaction (`agent.context_compaction_enabled = false`), preserving
full manager history and comparison inputs. The optional compaction policy can
be re-enabled for smaller endpoints and is recorded in run provenance.
A provider failure is recorded against its query rather than aborting the
remaining concurrent evaluation.

The same matcher can evaluate the separately supplied Alessandro study-report
dataset through a source adapter. Preparation is offline and writes both the
full normalized corpus and a deterministic 80/20 benchmark using the same
profile, query-withholding, trace, and metric contracts as the Cochrane MVP:

```bash
.venv/bin/python matcher.py verify --config matcher.alessandro.toml
.venv/bin/python matcher.py prepare --config matcher.alessandro.toml
.venv/bin/python matcher.py index --config matcher.alessandro.toml
.venv/bin/python matcher.py run --config matcher.alessandro.toml \
  --sample alessandro-mvp
.venv/bin/python matcher.py evaluate --config matcher.alessandro.toml --run latest
```

The adapter excludes every study touched by a report assigned to more than one
study. Repeated occurrences of one report within the same study are deduplicated.
These choices preserve the matcher's one-publication-to-one-study benchmark
contract; all exclusions remain available in deterministic audit files.

The manager prompt can be optimized directly with GEPA on Alessandro while
keeping the tools, comparison subagent, and response schema fixed. The
Alessandro configuration selects 1,000 studies (800 training, 200 validation)
apart from its existing 100-study MVP sample. Validation balances
existing-study and new-study cases so a
prompt that always says `create_new` cannot win on class prevalence alone. The
sample size is controlled by `optimization_studies` in
`matcher.alessandro.toml`. Install
the optional optimizer dependencies and configure
`GEPA_REFLECTION_MODEL` in the ignored `.env` before the live optimization
command:

```bash
.venv/bin/pip install -r requirements-optimizer.txt
.venv/bin/python matcher.py optimize-prepare --config matcher.alessandro.toml
.venv/bin/python matcher.py optimize-index --config matcher.alessandro.toml
.venv/bin/python matcher.py optimize-prompt --config matcher.alessandro.toml \
  --run-id alessandro-manager-1k-v1 --budget 8000
.venv/bin/python matcher.py optimize-evaluate --config matcher.alessandro.toml \
  --optimization-run latest --prompt seed
.venv/bin/python matcher.py optimize-evaluate --config matcher.alessandro.toml \
  --optimization-run latest --prompt best
```

Preparation is offline. Indexing uses the embedding API, and optimization
uses both the configured matcher model and the GEPA reflection model. The final
two evaluation commands compare the seed and winning prompts on the same MVP
test queries and write metrics, visualizations, provenance, token usage, and
cost estimates. See [the optimization workflow](docs/prompt_optimization.md)
for the split design, scaling, interpretation, and full-corpus limitations.
For the separate 2,000-study Alessandro seed sweep used to mine harder cases,
see [the seed-sweep guide](docs/alessandro_seed_sweep.md).

## Quick Start

Python 3.12 is required.

For a new Mac, see [macOS setup and migration checks](docs/macos_setup.md).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
```

Replay the local snapshot without network access:

```bash
.venv/bin/python main.py snapshot import-legacy --config pipeline.toml
.venv/bin/python main.py run --config pipeline.toml --mode snapshot
.venv/bin/python main.py verify --config pipeline.toml --mode snapshot
```

Run live collection after setting `NCBI_EMAIL` (or `EMAIL`) and `OPENALEX_API_KEY` in the environment or the untracked `.env` file:

```bash
.venv/bin/python main.py run --config pipeline.toml --mode live
```

Resume from a stage only after all earlier checkpoints verify in their recorded mode:

```bash
.venv/bin/python main.py run --config pipeline.toml --mode snapshot --from pdf-verify --resume
```

Initialize and populate the configurable public PDF store:

```bash
.venv/bin/python main.py pdf init --config pipeline.toml
.venv/bin/python main.py pdf plan --config pipeline.toml
.venv/bin/python main.py pdf download --config pipeline.toml --resume
.venv/bin/python main.py pdf verify --config pipeline.toml --full
```

The downloader first makes a normal public request. A `403` is retried once with
the standards-based `Range: bytes=0-` transport and compression disabled. Every
response, including a ranged response, must still pass complete hash, size,
header, EOF, encryption, parser, and page-count validation.

Failed public URLs can be retried independently through the installed Google
Chrome browser while the main downloader is running. This worker reads a snapshot
of the current failures and writes only under `browser_recovery/` in the configured
PDF store, avoiding the active downloader's files and checkpoints.

```bash
# Inspect eligible failures without opening Chrome.
.venv/bin/python recover_failed_pdfs_browser.py --config pipeline.toml --plan

# Start with a small unattended run.
.venv/bin/python recover_failed_pdfs_browser.py \
  --config pipeline.toml --limit 20 --resume

# Retry one publisher host only.
.venv/bin/python recover_failed_pdfs_browser.py \
  --config pipeline.toml --host bmj.com --resume
```

Recovery is headless and unattended by default. Challenge pages are recorded and
skipped without human interaction, and each PMID runs under a hard watchdog so a
stalled browser response cannot stop the sweep. The standalone worker does not
merge recovered files into the main publication manifest; the later pipeline stage
will validate and merge them.

Regenerate final exports and statistics from verified upstream checkpoints:

```bash
.venv/bin/python main.py stats --config pipeline.toml
.venv/bin/python main.py visualize --config pipeline.toml
```

[Evaluation implementation](thesis/benchmark/IMPLEMENTATION.md) · [Thesis PDF](latex/build/main.pdf)

## Pipeline

```mermaid
flowchart TD
  A[Parse Cochrane HTML] --> B[Keep included studies]
  B --> C[Normalize PMIDs and deduplicate publications]
  C --> D[Conservative cross-review study clustering]
  D --> E[Enrich metadata and compute PDF availability]
  E --> F[Build full retrieval corpus]
  F --> G[Strict one-to-one WHO TrialSearch augmentation]
  G --> H[Select MeSH categories and year]
  H --> I[Final retrieval and evaluation exports]
  E -. optional coverage branch .-> K[Download and verify public PDFs]
```

The final stage writes a count-aware Mermaid diagram, two final-comparison
SVGs, seven stage reports, an end-to-end overview, and conceptual diagrams for
the data model, study deduplication, and MeSH selection under
`.cache/reproducible_pipeline/07_final/visualizations/`.

### Current Snapshot Results

| Scope | Studies | Publications | Study-publication links | Publications linked to >1 study | Studies with >1 publication |
|---|---:|---:|---:|---:|---:|
| Full retrieval corpus | 72,545 | 100,893 | 100,893 | 0 | 15,066 |
| MeSH evaluation corpus | 32,403 | 49,871 | 49,871 | 0 | 7,771 |

A link is one distinct `(study_id, publication_id)` relationship. The
entire full retrieval corpus requires each retained publication to have exactly
one such study.

Stage 04 enriches 93,506 one-to-one PubMed publications: 88,288 have an
abstract, 93,425 have a title, and 93,497 have at least one of those fields.
Only the nine records with neither title nor abstract are excluded from the
full retrieval corpus. The 9,374 locally verified PDFs and OpenAlex routes are coverage
annotations and do not control membership.

The full retrieval corpus initially contains 9,651 study--registration-ID
associations across 8,709 studies and 9,424 IDs. The strict bidirectional
association filter retains 7,693 eligible one-to-one pairs and audits 1,958
excluded associations. The
local snapshot contains 7,692 HTML responses for the eligible IDs: 7,396
populated trial records are accepted as WHO publications, 296 empty or invalid
responses are rejected, and one prior terminal response has no stored HTML.

### Stages

| ID | Name | Main behavior |
|---|---|---|
| `01-parse` | Parse | One deterministic JSON document per Cochrane review |
| `02-included` | Included only | Removes excluded studies and preserves the source study index |
| `03-normalize` | Normalize and deduplicate | Strict PMIDs, global publication deduplication, conservative study clusters, then removal of PMIDs linked to multiple studies |
| `04-pdf-verify` | Metadata and PDF audit | Enriches every normalized publication, computes text eligibility, and annotates OpenAlex/PDF coverage |
| `04b-pdf-download` | Optional local PDF corpus | Downloads public routes to the configured store, verifies complete files, and records relative paths and hashes |
| `05-who` | WHO augmentation | Requires a unique study--registration-ID association before lookup, reuses or fetches one page per eligible ID, and accepts only populated matching records |
| `06-select` | Corpus selection | Builds the WHO-augmented full retrieval corpus and multi-label MeSH evaluation corpus |
| `07-export` | Export and report | Stable dataset views, legacy views, CSV, Markdown, and SVG reports |

Stage aliases accepted by `--from`, `--to`, and `--force-stage` are `parse`, `included`, `normalize`, `pdf-availability` (or the compatibility alias `pdf-verify`), `pdf-download`, `select`, `who`, and `export`.

## Methodology

Only rows explicitly marked `included_in_review = true` enter downstream processing. PubMed records require a digit-only PMID; leading zeros are removed, PMID zero is invalid, publications are deduplicated globally, and duplicate study-publication links are collapsed.

Study entities remain immutable provenance rows. Cross-review clusters use complete PMID sets from before PDF filtering. Two entities can merge when they share a PMID and have Jaccard overlap at least `0.5`, or when they share a PMID and have compatible normalized study names. PMID-based component merges additionally require that every cross-component entity pair has this evidence, preventing a broad aggregate row from transitively bridging unrelated studies. Two entities from the same review are never automatically placed in one component. Every accepted and blocked edge is exported for audit.

The publication-to-study rule is applied at the earliest stage at which the
necessary study identities exist. Stage 03 removes every PMID linked to more
than one PMID-based study. Before WHO lookup, Stage 05 also requires a unique
registration association in both directions: a study must have exactly one
candidate registration ID, and that ID must occur in exactly one deduplicated
study. Associations failing either condition are retained in an audit file but
cannot create WHO publications or merge studies. The underlying study and its
PubMed publications remain in the corpus.

Stage 04 fetches or replays PubMed metadata for every normalized publication. A
PubMed publication is eligible for embedding when its normalized title or
abstract is non-empty. The OpenAlex `has_pdf_available` signal is recomputed
from component fields rather than trusted as a stored aggregate, but it is only
an annotation. Downloaded files, public endpoints, and API-key routes are
reported as independent coverage subsets.

Stage 04 reports the old PDF populations as `candidate_pool` and
`confirmed_no_key_pdf_subset` for audit compatibility. Stage 04b does not alter
canonical dataset membership and can be replayed even when the configured
external PDF store is unavailable.

The selected categories are multi-label MeSH tree prefixes `F03`, `C04`, `C14`, and `C01`. For each PubMed publication, all assigned descriptor UIs from PubMed are resolved through MeSH descriptor metadata to all associated tree numbers; a descriptor does not have to be marked as a major topic. A category matches when a tree number equals its configured prefix or is a descendant such as `C04.588` under `C04`. A study receives the union of the categories matched by its selected publications. Publications after 2026 are excluded from the MeSH evaluation corpus but can remain in the full retrieval corpus. Stage 06 verifies the upstream one-to-one invariant but does not introduce another relationship filter.

WHO candidates are extracted recursively from every text field in full-corpus study entities using registry-specific patterns. Context is required for ambiguous formats, and unmatched registration traces are retained. Only candidate associations passing the strict one-study/one-ID rule are looked up. A WHO page is a publication only when its dedicated TrialSearch record ID matches the requested ID, it has a public or scientific title, and at least four record fields are populated. This rejects empty ASP.NET response shells that mention the ID only in form or navigation markup. Rejected HTML is retained separately for audit but never becomes a publication. WHO publications augment studies already admitted through eligible PubMed text; a WHO page cannot admit a study by itself.

For evaluation selection, an embeddable PubMed publication must match a configured MeSH category and satisfy the maximum-year rule. That trigger selects its study, after which all embeddable PubMed publications linked to the study and its verified WHO publication, when present, are retained. `has_multiple_publications` and the summary fields `studies_with_one_publication` and `studies_with_more_than_one_publication` preserve the multi-publication distinction without using it as an inclusion filter.

## Outputs

The default output root is `.cache/reproducible_pipeline`. Canonical final files are under `07_final/`:

| File | Unit | Key fields |
|---|---|---|
| `study_entities.jsonl` | Review-specific study entity | `study_entity_id`, source review, names, complete PMID publication IDs, registration IDs |
| `study_clusters.jsonl` | Deduplicated study | `study_id`, entity members, candidate/view publication counts, category IDs, eligibility |
| `publications.jsonl` | Unique publication | `publication_id`, `publication_type`, PMID or registration ID, provenance |
| `publication_files.jsonl` | Locally verified PDF | Store ID, relative path, SHA-256, size, page count, source, and transport |
| `study_publication_links.jsonl` | Unique link | `study_id`, `publication_id`, `scopes` |
| `vector_dataset.jsonl` | Full-corpus study | At least one text-embeddable PubMed publication, augmented by linked WHO publications |
| `selected_evaluation_dataset.jsonl` | MeSH-corpus study | Selected by an eligible MeSH/year PubMed trigger, retaining only publications with a one-to-one study mapping |
| `vector_dataset_without_openalex.jsonl` | Compatibility alias | Byte-identical alias of `vector_dataset.jsonl`; OpenAlex routes do not define membership |
| `selected_evaluation_dataset_without_openalex.jsonl` | Compatibility alias | Byte-identical alias of `selected_evaluation_dataset.jsonl` |
| `vector_dataset_with_openalex.jsonl` | Compatibility alias | Byte-identical alias of `vector_dataset.jsonl` |
| `selected_evaluation_dataset_with_openalex.jsonl` | Compatibility alias | Byte-identical alias of `selected_evaluation_dataset.jsonl` |

Publication IDs are stable namespace keys:

- `pmid:<PMID>` with `publication_type = "pubmed_article"`
- `who_trialsearch:<registration_id>` with `publication_type = "who_trial_registration"`

Reports include `run_summary.json`, `pipeline_funnel.csv`,
`category_statistics.csv`, `report.md`, `pipeline_diagram.md`, the deterministic
final comparison SVGs, `visualizations/01_parse.svg` through
`07_final_datasets.svg`, `pipeline_overview.svg`, `data_model.svg`,
`03_study_deduplication_logic.svg`, and `06_mesh_selection_logic.svg`.
Legacy-compatible nested JSON is under `07_final/legacy/`.

## Checkpoints

Each completed stage has an atomic manifest under `.cache/reproducible_pipeline/manifests/`. It records the configuration hash, pipeline code hash, Git revision, Python and dependency versions, input and output SHA-256 hashes, request metadata, statistics, warnings, and completion status.

`--resume` reuses a stage only when its mode, configuration, code, runtime versions, inputs, and outputs still match. Failed or partial stages are rerun. `verify` also checks final referential integrity, uniqueness, publication namespaces, type counts, link counts, and eligibility flags.

Snapshot mode makes no external requests. Canonical JSON and JSONL outputs use sorted records, sorted keys, UTF-8, and stable newline handling, so the same snapshot and code produce byte-identical canonical files.

## Snapshots

```bash
.venv/bin/python main.py snapshot create --config pipeline.toml
.venv/bin/python main.py snapshot import-legacy --config pipeline.toml
```

`import-legacy` fingerprints the configured existing collectors' caches; it does not duplicate multi-gigabyte inputs. When WHO collection has run, the manifest also includes the pipeline-managed WHO HTML and request manifest, including pages added beyond the legacy cache. Snapshot manifests are local-only and contain paths and hashes. Exact replay on another machine requires transferring every listed source with the thesis materials. Credentials are never written to snapshot or stage manifests.

## Tests

```bash
.venv/bin/pytest
```

The suite covers parsing, exclusion, PMID and link deduplication, study matching and overmerge safeguards, registration extraction and trace retention, PDF policy, WHO validation, statistics, referential integrity, interruption/resume behavior, deterministic reruns, and a complete synthetic snapshot.

The full local regression is opt-in:

```bash
RUN_FULL_PIPELINE_REGRESSION=1 .venv/bin/pytest -m full
```

It skips clearly when completed full outputs are unavailable.

## Runtime and Storage

The configured local snapshot sources currently occupy roughly 7.8 GB before generated stage outputs; the complete `.cache/` tree is about 15 GB because it also retains exploratory and intermediate caches. Keep at least 12 GB free in addition to the source snapshot for a full replay because included-review JSON, canonical JSONL, manifests, and managed WHO HTML coexist during processing.

Snapshot runtime is dominated by parsing/hashing the review cache and is typically minutes to tens of minutes on a workstation. A live run is network-bound and can take hours or longer. WHO requests honor the stricter of the global and per-host rates; at the configured 2 requests/second, a completely fresh 7,693-ID WHO collection requires at least about 65 minutes before retries and verification overhead.

## Legacy Scripts

Superseded top-level scripts are preserved in `legacy/` for provenance and as private live-collector adapters. They are not supported entry points. Use `main.py` for all reproducible runs.
