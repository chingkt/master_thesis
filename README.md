# Reproducible Cochrane Pipeline

This repository builds study-publication datasets from Cochrane review HTML. It keeps only included studies, deduplicates PubMed publications and studies, enriches publication metadata, augments eligible studies with WHO TrialSearch pages, and then selects MeSH categories. OpenAlex and downloaded-PDF coverage are computed independently of dataset membership.

WHO TrialSearch HTML records are publications throughout the schemas, links, statistics, and evaluation rules. Their `publication_type` distinguishes them from PubMed articles.

## Quick Start

Python 3.12 is required.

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

## Pipeline

```mermaid
flowchart TD
  A[Parse Cochrane HTML] --> B[Keep included studies]
  B --> C[Normalize PMIDs and deduplicate publications]
  C --> D[Conservative cross-review study clustering]
  D --> E[Enrich metadata and compute PDF availability]
  E --> F[Build vector scope]
  F --> G[WHO TrialSearch augmentation]
  G --> H[Final study deduplication]
  H --> I[Select MeSH categories and year]
  I --> J[Final vector and evaluation exports]
  E -. optional coverage branch .-> K[Download and verify public PDFs]
```

The final stage writes a count-aware Mermaid diagram, two final-comparison SVGs, seven stage reports, and an end-to-end overview under `.cache/reproducible_pipeline/07_final/visualizations/`.

### Current Snapshot Results

| Scope | Studies | Publications | Links | Studies with >1 publication |
|---|---:|---:|---:|---:|
| WHO-augmented vector scope | 75,849 | 106,124 | 110,629 | 16,997 |
| Selected-category evaluation scope | 34,480 | 53,672 | 56,734 | 8,916 |

Stage 04 enriches 96,963 normalized PubMed publications: 91,559 have an
abstract, 96,873 have a title, and 96,954 have at least one of those fields.
Only the nine records with neither title nor abstract are excluded from the
vector scope. The 9,745 locally verified PDFs and OpenAlex routes are coverage
annotations and do not control membership.

The expanded vector scope contains 9,893 registration-ID candidates. The local
snapshot contains 9,890 HTML responses: 9,170 populated trial records are
accepted as WHO publications, 720 empty response shells are rejected, and
three prior terminal responses have no stored HTML.

### Stages

| ID | Name | Main behavior |
|---|---|---|
| `01-parse` | Parse | One deterministic JSON document per Cochrane review |
| `02-included` | Included only | Removes excluded studies and preserves the source study index |
| `03-normalize` | Normalize and deduplicate | Strict PMIDs, global publication deduplication, link deduplication, registration extraction, conservative study clusters |
| `04-pdf-verify` | Metadata and PDF audit | Enriches every normalized publication, computes text eligibility, and annotates OpenAlex/PDF coverage |
| `04b-pdf-download` | Optional local PDF corpus | Downloads public routes to the configured store, verifies complete files, and records relative paths and hashes |
| `05-who` | WHO augmentation and final study deduplication | Reuses or fetches one page per normalized registration ID, retains populated records, and applies validated registration-ID merge evidence |
| `06-select` | Scope selection | Builds the WHO-finalized vector scope and multi-label selected MeSH scope |
| `07-export` | Export and report | Stable dataset views, legacy views, CSV, Markdown, and SVG reports |

Stage aliases accepted by `--from`, `--to`, and `--force-stage` are `parse`, `included`, `normalize`, `pdf-availability` (or the compatibility alias `pdf-verify`), `pdf-download`, `select`, `who`, and `export`.

## Methodology

Only rows explicitly marked `included_in_review = true` enter downstream processing. PubMed records require a digit-only PMID; leading zeros are removed, PMID zero is invalid, publications are deduplicated globally, and duplicate study-publication links are collapsed.

Study entities remain immutable provenance rows. Cross-review clusters use complete PMID sets from before PDF filtering. Two entities can merge when they share a PMID and have Jaccard overlap at least `0.5`, or when they share a PMID and have compatible normalized study names. PMID-based component merges additionally require that every cross-component entity pair has this evidence, preventing a broad aggregate row from transitively bridging unrelated trials. Two entities from the same review are never automatically placed in one component. Every accepted and blocked edge is exported for audit. Validated shared WHO registration IDs can merge the initial PMID-based clusters, but cannot split them.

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

The selected categories are multi-label MeSH tree prefixes `F03`, `C04`, `C14`, and `C01`. For each PubMed publication, all assigned descriptor UIs from PubMed are resolved through MeSH descriptor metadata to all associated tree numbers; a descriptor does not have to be marked as a major topic. A category matches when a tree number equals its configured prefix or is a descendant such as `C04.588` under `C04`. A study receives the union of the categories matched by its selected publications. Publications after 2026 are excluded from the selected evaluation but can remain in the vector corpus.

WHO candidates are extracted recursively from every text field in vector-scope study entities using registry-specific patterns. Context is required for ambiguous formats, and unmatched registration traces are retained. A WHO page is a publication only when its dedicated TrialSearch record ID matches the requested ID, it has a public or scientific title, and at least four record fields are populated. This rejects empty ASP.NET response shells that mention the ID only in form or navigation markup. Rejected HTML is retained separately for audit but never becomes a publication. WHO publications augment studies already admitted through embeddable PubMed text; a WHO page cannot admit a study by itself.

For evaluation selection, an embeddable PubMed publication must match a configured MeSH category and satisfy the maximum-year rule. That trigger selects its study, after which all embeddable PubMed publications linked to the study and all validated linked WHO publications are retained. `has_multiple_publications` and the summary fields `studies_with_one_publication` and `studies_with_more_than_one_publication` preserve the multi-publication distinction without using it as an inclusion filter.

## Outputs

The default output root is `.cache/reproducible_pipeline`. Canonical final files are under `07_final/`:

| File | Unit | Key fields |
|---|---|---|
| `study_entities.jsonl` | Review-specific study entity | `study_entity_id`, source review, names, complete PMID publication IDs, registration IDs |
| `study_clusters.jsonl` | Deduplicated study | `study_id`, entity members, candidate/view publication counts, category IDs, eligibility |
| `publications.jsonl` | Unique publication | `publication_id`, `publication_type`, PMID or registration ID, provenance |
| `publication_files.jsonl` | Locally verified PDF | Store ID, relative path, SHA-256, size, page count, source, and transport |
| `study_publication_links.jsonl` | Unique link | `study_id`, `publication_id`, `scopes` |
| `vector_dataset.jsonl` | Vector-store study | At least one text-embeddable PubMed publication, augmented by linked WHO publications |
| `selected_evaluation_dataset.jsonl` | Evaluation study | Selected by an eligible MeSH/year PubMed trigger, augmented by all linked embeddable and WHO publications |
| `vector_dataset_without_openalex.jsonl` | Compatibility alias | Byte-identical alias of `vector_dataset.jsonl`; OpenAlex routes do not define membership |
| `selected_evaluation_dataset_without_openalex.jsonl` | Compatibility alias | Byte-identical alias of `selected_evaluation_dataset.jsonl` |
| `vector_dataset_with_openalex.jsonl` | Compatibility alias | Byte-identical alias of `vector_dataset.jsonl` |
| `selected_evaluation_dataset_with_openalex.jsonl` | Compatibility alias | Byte-identical alias of `selected_evaluation_dataset.jsonl` |

Publication IDs are stable namespace keys:

- `pmid:<PMID>` with `publication_type = "pubmed_article"`
- `who_trialsearch:<registration_id>` with `publication_type = "who_trial_registration"`

Reports include `run_summary.json`, `pipeline_funnel.csv`, `category_statistics.csv`, `report.md`, `pipeline_diagram.md`, the deterministic final comparison SVGs, and `visualizations/01_parse.svg` through `07_final_datasets.svg` plus `pipeline_overview.svg`. Legacy-compatible nested JSON is under `07_final/legacy/`.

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

Snapshot runtime is dominated by parsing/hashing the review cache and is typically minutes to tens of minutes on a workstation. A live run is network-bound and can take hours or longer. WHO requests honor the stricter of the global and per-host rates; at the configured 2 requests/second, a completely fresh 9,893-ID WHO collection requires at least about 83 minutes before retries and validation overhead.

## Legacy Scripts

Superseded top-level scripts are preserved in `legacy/` for provenance and as private live-collector adapters. They are not supported entry points. Use `main.py` for all reproducible runs.
