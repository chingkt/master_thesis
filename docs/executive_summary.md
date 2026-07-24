# Executive Summary

The vector store and selected evaluation dataset are based on
text availability, matching the embedding workflow: a PubMed publication is
eligible when it has a non-empty normalized title or abstract. PDF availability
is measured separately and does not determine membership.

## Embeddable PubMed Scope

| Scope | Deduplicated studies | PubMed publications | Links | One publication | More than one publication |
|---|---:|---:|---:|---:|---:|
| Before WHO augmentation | 75,983 | 96,954 | 101,405 | 64,895 | 11,088 |

The vector scope excludes only nine of 96,963 normalized PMID publications
because those nine have neither title nor abstract. There are 91,559
publications with abstracts and 96,873 with titles.

After WHO augmentation and final study deduplication, the selected evaluation
does not require multiple publications. It selects a study when at least one
embeddable PubMed publication matches one of the MeSH prefixes `F03`, `C04`,
`C14`, or `C01` and has a publication year no later than 2026. All other
embeddable PubMed publications and validated WHO publications linked to that
selected study are then retained.

## PDF Coverage

The local store contains 9,745 structurally verified PDF files. Stage 04 also
retains the 25,214-publication legacy OpenAlex availability subset, the
10,006-publication strict public-endpoint subset, and OpenAlex API-key route
annotations. These numbers describe optional full-text coverage, not dataset
eligibility. A missing PDF neither removes a publication from the vector store
nor removes its study from evaluation.

## WHO Status

WHO TrialSearch HTML pages are publications. They are deduplicated by normalized
registration ID and can increase a qualifying study's publication count. They
cannot make a study eligible without an embeddable PubMed publication.

Expanding WHO lookup from the former PDF-backed population to the complete
text-embeddable vector scope produces 9,893 registration-ID candidates. The
local snapshot contains 9,890 HTML responses. Structural record validation
accepts 9,170 WHO publications and rejects 720 empty response shells; three
prior terminal responses have no stored HTML.

## Final Datasets

| Dataset | Studies | PubMed publications | WHO publications | All publications | Links | More than one publication |
|---|---:|---:|---:|---:|---:|---:|
| Vector store | 75,849 | 96,954 | 9,170 | 106,124 | 110,629 | 16,997 |
| Selected evaluation | 34,480 | 49,387 | 4,285 | 53,672 | 56,734 | 8,916 |

## Reproducibility Consequences

- Stage 04 enriches every normalized publication and computes embedding
  eligibility before any PDF coverage is used.
- Stage 04b is an optional, independently verifiable full-text acquisition
  branch.
- Stage 05 augments the embeddable PubMed vector with validated WHO
  publications and performs the final study-deduplication pass.
- Stage 06 selects the multi-label MeSH/year evaluation scope using the stable
  WHO-finalized study IDs.
- Stage 07 exports one dataset per scope. Historical OpenAlex-policy
  filenames are byte-identical compatibility aliases.
- Reports retain downloaded-PDF and API-route counts as coverage columns.

Excluded Cochrane studies remain excluded. Adding them to the vector store would
mix evidence explicitly rejected by review authors into retrieval and evaluation
semantics, while also greatly increasing processing cost.
