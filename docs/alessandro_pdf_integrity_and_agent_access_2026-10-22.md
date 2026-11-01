# Alessandro PDF correspondence and agent full-text access

Checked and updated 22 October 2026. This is an offline storage/content screen and instruction update. No live model, embedding or OCR calls were made during this work. Previous runs, frozen prompts, original publication records and PDF files remain unchanged.

## Store and file integrity

Local store: `.cache/pdf_stores/alessandro_pdfs/`. All **30,166 filenames** match report IDs in the Alessandro source. The current directory inventory matches the frozen local mapping. Full SHA-256 rechecks found **zero mismatches**; there were no unexpected missing files or I/O failures. No report ID has conflicting normalized titles in the source records.

The source has **31,054 unique reports**: 30,161 valid-header PDFs, five excluded invalid-header files, and 888 reports without files. All 30,161 valid-header files completed bounded first-two-page native-text extraction without command failure or timeout. This is not a whole-document page/completeness audit.

The five excluded files were examined more closely:

| Report | Finding |
|---|---|
| 922, 4022 | HTML saved with a `.pdf` extension |
| 29047, 29057 | PDF data includes HTTP-style chunk framing; the existing reader returns `pdf_parse_error` |
| 35925 | ZIP container containing an RTF manuscript, not a PDF |

They are not linked as usable PDFs. None was deleted or silently repaired. The existing frozen mapping remains unchanged; its `available` state means a valid initial header and recorded fingerprint, not manual verification of the article.

## Does each document correspond to its publication?

The audit compared source titles against native text extracted from the first two pages. It covers **every source report**, with the following conservative screening outcomes:

| Screen outcome | Reports |
|---|---:|
| Title/text support | 18,856 |
| Too little native text to assess | 5,118 |
| Identity review needed | 6,187 |
| Invalid file, excluded | 5 |
| No file | 888 |

Title support requires at least four distinct nontrivial title tokens and at least 80% token coverage in the bounded text. Matching is Unicode-normalized and includes Chinese character bigrams. This is an automated screening signal, **not a certificate of article identity**. References, multiple abstracts on a page, OCR errors and translations can affect it. The 6,187 review cases are not confirmed mismatches, and the 5,118 low-text cases are not all adjudicated as requiring OCR. No global OCR estimate is claimed.

Two flagged cases were rendered and visually reviewed:

- **184**: the expected pipotiazine title and author appear in the lower half of the first page, below an unrelated abstract. The file supports the source association despite the automated flag.
- **633**: the first page is a Spanish translation. The Part II heading concerns ventricular enlargement, clinical relationships and treatment results, and the listed authors match the source. This supports the association; an English-only title screen cannot resolve this case by itself.

The audit therefore establishes file integrity, exact report-ID associations and substantial content support. **It cannot certify every article association without further review of the unresolved files.** Automatic remapping or deletion based on these title scores would be inappropriate. No source grouping labels or reference outcomes were changed.

Artifacts: `.cache/study_matcher/development_checks/pdf-identity-20261022/` contains `context.json`, `records.jsonl` (one result per source report), `summary.json`, and `manual_review.json`. The records include bounded text excerpts and source titles for review. [Summary snapshot](alessandro_pdf_integrity_and_identity_2026-10-22.json). Reproducible local audit: `scripts/audit_alessandro_pdf_identity.py`; rerunning unchanged inputs resumes/reuses the completed records. Frozen audit inputs and script hash are checked.

## Agent instructions and interfaces

The earlier pilot successfully accessed PDFs, but usually fetched successful excerpts after the last verification. The new guidance addresses that sequencing without changing matching labels, scoring weights or search-route priorities.

Shared instructions: `src/study_matcher/full_text_contract.py`.

The main agent is now explicitly told:

- Some publications have mapped PDFs; the link is availability metadata, not article content or proof of identity.
- Use `read_full_text_evidence` for a focused unresolved identity question on visible publication IDs.
- Gather useful excerpts before verification, or reverify the affected candidate after materially new evidence. Preserve budget for that step and avoid unchanged repeated questions.
- Missing PDFs, nonmatching text, scans and extraction failures are unknown evidence, not contradictions. The tool performs native extraction, not OCR.

`agent_publication(..., full_text_enabled=True)` supplies a structured `full_text_access` hint for the incoming publication and candidate publications, including whether a PDF link exists. When the tool is disabled, it does not falsely advertise runtime PDF access. `local_pdf` remains an association/fingerprint, not article text.

The comparison task is explicitly told to consider `targeted_full_text_evidence`, cite its visible source IDs and understand that these are partial, page-referenced excerpts. It cannot open a local path, search independently, perform OCR or infer unread content. The tool automatically supplies already-collected excerpts only for the query and the selected candidate's publications.

Descriptions for `read_full_text_evidence` and `verify_candidate_study` explain sequencing and the difference between collected excerpts and unread PDFs. These are instructions, not a forced policy gate: a model can still ignore guidance, so subsequent evaluation must inspect actual behavior.

## Seeds, frozen prompts and provenance

Updated active seed files:

- `prompts/study_matcher/pairwise/manager_seed.txt`.
- `prompts/study_matcher/pairwise/verification_seed.txt`.
- `prompts/study_matcher/comparison_seed.txt`.

The binary seed constants in `src/study_matcher/pairwise_contract.py` use the same shared instructions. Custom/full-text-enabled main and comparison prompts also receive the relevant runtime guidance idempotently, so using a frozen base prompt does not omit the evidence interface contract.

Frozen experimental files, including comparison **v3 C3**, are not edited. For future full-text-enabled execution its effective system prompt includes the supplied-excerpt contract. That is a new execution version, not the exact historical C3-only condition. `src/study_matcher/runner.py` now records the effective prompt text/hash consistently; comparison-start trace events record the actual effective comparison prompt and hash. Trace schema version is **3.7**. Existing runs are not overwritten and cannot silently resume under changed provenance.

Historical GEPA preparation pins seed hashes; datasets prepared under an older seed may now refuse validation/resumption, correctly requiring a new prepared version rather than relabeling old results.

## GEPA analyst and reflection

- `src/study_matcher/optimization_feedback.py`: the main-task tool contract describes on/off availability, native extraction, visible IDs, excerpt forwarding and sequencing.
- `src/study_matcher/optimization_analysis.py`: the main-task analyst is told to inspect recorded PDF calls and subsequent verification, and distinguish access/extraction problems from clinical disagreement. It retains training-artifact scope; paths do not grant filesystem access.
- `src/study_matcher/comparison_feedback.py`: the fixed-evidence analyst is told to inspect supplied excerpts and acknowledge missing/partial text.
- `src/study_matcher/comparison_optimization.py`: reflection is told what the excerpt field means and that the fixed-evidence task cannot open PDFs, run OCR or invent search tools.

Old fixed-evidence optimization packets remain unchanged. Merely enabling full text does not populate them. A new evidence-enriched optimization cohort must be constructed from observed inputs if optimization is repeated.

## Integrity enforcement at read time

`src/study_matcher/evidence.py` previously checked file existence and size. It now also checks a supplied SHA-256 before extracting evidence. Verified digests are cached by absolute path, size, modification time and change time, so unchanged files avoid repeated hashing and modified files are checked again. A same-size replacement is rejected as `pdf_hash_mismatch`; read-time failures are unavailable evidence. This verifies association with the fingerprint, not bibliographic identity.

## Validation and next evaluation

Two focused test batches passed: **129** runtime/dataset/contract tests, then **51** comparison/statistical/experiment tests (four tests overlap between batches). Tests include same-size file replacement, full-text guidance on custom prompts, idempotency, recorded effective prompts, visible-identity restrictions, and an end-to-end scripted read→verify call proving snippets reach the binary verifier. No remote model was required.

A new pilot plan is prepared at `.cache/study_matcher/fulltext_evaluations/alessandro-fulltext-100-v2/`. Its local eight-file tool check returned six evidence successes and two no-matching-text responses. This v2 has **not** run model evaluations. Both off/on arms use the same new main seed and the same C3 base plus supplied-excerpt contract; the off arm also receives the contract explicitly to keep effective comparison instructions identical. Only tool availability and its runtime availability hints differ.

Local preparation command:

```sh
.venv/bin/python scripts/evaluate_alessandro_fulltext.py --count 100 --experiment-id alessandro-fulltext-100-v2
```

The same command with `--run` executes/resumes the new paired evaluation. It must use v2 or a new ID; the completed v1 pilot remains the historical control. Paid embedding calls are blocked. No 2,000-case sweep or new GEPA optimization was launched in this task.
