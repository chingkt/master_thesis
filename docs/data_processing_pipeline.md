# Cochrane Data Processing Pipeline

This document describes the consolidated `main.py` pipeline. Machine-readable
statistics are generated under `.cache/reproducible_pipeline/`. WHO
augmentation and the last study-deduplication pass occur before category
selection, so every downstream count uses one stable set of study IDs.

```mermaid
flowchart TD
    A["Parsed Cochrane<br/>409,433 study rows<br/>528,502 publication records"]
    B["Included only<br/>162,636 study rows<br/>214,840 publication records"]
    C["PMID and study deduplication<br/>75,992 studies<br/>96,963 publications"]
    D["Metadata enrichment<br/>96,954 text-embeddable publications"]
    E["Embeddable PubMed vector<br/>75,983 studies<br/>96,954 publications"]
    P["Optional PDF branch<br/>9,745 locally verified files"]
    W["WHO augmentation and final study deduplication<br/>75,849 studies<br/>106,124 publications"]
    F["Selected MeSH evaluation<br/>34,480 studies<br/>53,672 publications"]
    G["Final exports<br/>stable study IDs"]

    A --> B --> C --> D --> E
    D -. "coverage audit only" .-> P
    E --> W
    W --> F --> G
```

## Completed Funnel

| Stage | Study entities | Deduplicated studies | Unique publications | Links | One publication | More than one |
|---|---:|---:|---:|---:|---:|---:|
| Parsed Cochrane | 409,433 | 409,433 | 528,502 | - | 324,831 | 51,238 |
| Included only | 162,636 | 162,636 | 214,840 | - | 96,653 | 32,636 |
| PMID and study deduplication | 85,717 | 75,992 | 96,963 | 101,414 | 64,904 | 11,088 |
| Embeddable PubMed vector | 85,708 | 75,983 | 96,954 | 101,405 | 64,895 | 11,088 |
| WHO-augmented vector | 85,708 | 75,849 | 106,124 | 110,629 | 58,852 | 16,997 |
| Selected evaluation | 39,067 | 34,480 | 53,672 | 56,734 | 25,564 | 8,916 |

The selected publication total is larger than the number of publications that
directly match a category. An eligible category/year publication selects its
study, then every text-embeddable PubMed publication linked to that study is
retained.

## Embedding Eligibility

Stage 04 fetches or replays abstracts, MeSH metadata, publication years, and
OpenAlex metadata for all normalized PMID publications. A PubMed publication is
eligible for embedding when its normalized title or abstract is non-empty.

| Metadata result | Publications |
|---|---:|
| Normalized PubMed publications | 96,963 |
| Non-empty title | 96,873 |
| Non-empty abstract | 91,559 |
| Non-empty title or abstract | 96,954 |
| Neither title nor abstract | 9 |

PDF availability is not an inclusion criterion. Stage 04 still computes the
legacy OpenAlex availability signal, strict public endpoints, and API-key route
coverage. Stage 04b verifies local files and writes hashes and relative paths.
These are useful for full-text experiments but do not change vector or
evaluation membership.

## Selected Categories

Category selection is implemented in stage `06-select`, after WHO augmentation
and final study deduplication. PubMed MeSH descriptor
UIs are resolved through descriptor metadata to MeSH tree numbers. Major-topic
status is not required. A tree number matches when it equals a configured prefix
or is a descendant of that prefix.

| Category | Prefix |
|---|---|
| Mental disorders | `F03` |
| Cancer / neoplasms | `C04` |
| Cardiovascular diseases | `C14` |
| Infections | `C01` |

The categories are multi-label and therefore overlap. Trigger publications must
also have a publication year no later than 2026. Studies with one publication
remain in the evaluation; the multi-publication count is reported separately.

## WHO Augmentation

Trial registration IDs are extracted from included study provenance. A WHO page
is accepted as a publication only when its dedicated TrialSearch record ID
matches the requested ID, a public or scientific title is present, and at least
four record fields are populated. This rejects empty response shells that carry
the requested ID only in form or navigation markup. Rejected HTML is retained
separately for audit. Accepted pages are deduplicated by registration ID and
linked to every associated study cluster.

WHO cannot admit a study by itself. It augments studies already admitted through
text-embeddable PubMed publications. The expanded vector scope has 9,893
registration-ID candidates. Of 9,890 locally stored HTML responses, 9,170 are
useful trial records and 720 are empty response shells; three prior terminal
responses have no stored HTML.

## Final Outputs

Stage 07 writes one vector dataset and one selected
evaluation dataset. The historical `with_openalex` and `without_openalex`
filenames remain byte-identical aliases for compatibility; they no longer
represent different membership rules.

The final reports include downloaded-PDF coverage, OpenAlex API-key route
coverage, WHO publications, publication types, links, and one-publication versus
multi-publication study counts without using any of those coverage fields as
filters.
