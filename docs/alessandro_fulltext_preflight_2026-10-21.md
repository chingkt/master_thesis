# Alessandro PDFs: external-drive preflight

Read-only audit, 21 October 2026. No external-drive files, source data, prepared profiles, frozen datasets, prompts or runtime configuration were modified. No model or embedding calls were made.

## Discovery and filename coverage

PDF store: `/Volumes/master_thesis/alessandro_pdf_store`.

The directory contains **30,166 PDFs**, named `<report_id>.pdf`. All 30,166 basenames match unique report IDs in the current Alessandro JSON. That source contains **20,848 studies and 31,054 unique report IDs**, leaving **888 report IDs without a corresponding PDF filename**. This is an ID/filename association, not full verification of every PDF's identity, content or completeness.

| Scope | PDF filename present | Total |
|---|---:|---:|
| 2k sweep publication profiles | 4,413 | 4,564 |
| 2k incoming query publications | 1,941 | 2,000 |
| Pilot training query publications | 192 | 200 |
| Pilot validation query publications | 192 | 200 |
| Pilot training cases with at least one candidate PDF | 198 | 200 |
| Pilot validation cases with at least one candidate PDF | 198 | 200 |
| Pilot training cases with PDFs on both sides | 190 | 200 |
| Pilot validation cases with PDFs on both sides | 190 | 200 |

Every pilot case has a query PDF or at least one candidate PDF. Candidate coverage means at least one linked candidate publication has a PDF, not that every candidate publication has one. File availability does not establish useful extractable evidence.

All **4,564 existing sweep publication profiles still have empty `local_pdf` fields**. The PDFs are therefore not usable by the current prepared sample until mappings are added to a new profile version.

## Sample extraction and actual tool checks

Selected one training case per historical label/outcome stratum: positive correct, positive missed match, negative correct and negative false support. Tested the query PDF and first available candidate PDF for each, eight PDFs total. No new validation evidence was used for this sample selection.

For each tested file: checked its PDF header, recorded byte size and SHA-256, parsed its page count, inspected native text from its first three pages, and invoked the existing `read_full_text_evidence` function with an in-memory linked profile and PDF-store path. Six calls returned `evidence_found`; two returned `no_matching_text`.

| Report ID | Role | Pages | Tool status |
|---|---|---:|---|
| 1007 | query | 5 | evidence_found |
| 20594 | candidate | 3 | evidence_found |
| 10627 | query | 6 | evidence_found |
| 7625 | candidate | 2 | evidence_found |
| 10550 | query | 4 | no_matching_text |
| 8619 | candidate | 1 | evidence_found |
| 1154 | query | 8 | evidence_found |
| 402 | candidate | 7 | no_matching_text |

The zero/near-zero-text files were rendered and visually inspected. `10550.pdf` has a scanned bilingual Chinese/English article with only short boilerplate extractable natively. The inspected first page of `402.pdf` is a rotated scan with no native text. The file has **seven pages**, as recorded by the parser and tool; the earlier prose and JSON visual-check note incorrectly said one page. That note does not establish article incompleteness. The corresponding titles are visible on the rendered first pages. OCR is required before the current text-search approach can use their scanned content.

This eight-file sample does **not** estimate OCR prevalence in the 30,166-file store. The six successful tool calls show working technical extraction/search, not proof that the returned snippets suffice for correct study matching. A simple title-token check is only a diagnostic: multilingual/layout differences can lower it without proving a wrong mapping.

## Integration implications

1. Build a separate publication-to-PDF manifest using the exact report-ID mapping, with size/hash/parser/text-quality provenance. Do not silently modify frozen run inputs.
2. Audit extraction quality more broadly and support OCR (including non-English and rotated scans) or explicitly report `no_extractable_text`/`ocr_required`. The current native reader cannot distinguish an image-only document from genuinely absent query terms via its `no_matching_text` status alone.
3. Decide an integrity policy: the existing resolver checks existence and recorded size, but does not recompute a stored SHA-256 every time. Do not call unverified files cryptographically verified merely because a hash field exists.
4. Use new versioned full-text sample/configuration files, with the same study/query split. Keep filenames/free-text evidence from exposing hidden study grouping labels; report IDs already visible in the task are different from hidden source-study membership.
5. Run a small full-matcher comparison with identical prompts and full text off/on before another optimization. The main agent collects excerpts; the standalone verifier cannot open PDFs or call this tool itself.
6. Rebuild a new fixed-evidence optimization cohort from recorded full-text-enriched verifier inputs if the tool helps. All 400 current paid-pilot packets have empty `targeted_full_text_evidence`; changing the configuration flag alone cannot change those saved packets.

The PDFs remove much of the former `no_local_pdf` limitation, but they do not justify replaying all historical optimizations immediately. Preserve the no-full-text experiments as controls. The next decision should follow a working linkage/extraction audit and small paired evaluation.

[Machine-readable audit](alessandro_fulltext_preflight_2026-10-21.json) contains file hashes, exact source paths, title diagnostics and the actual sampled evidence-tool outputs. Source implementations: `src/study_matcher/evidence.py`, `src/study_matcher/agent.py`, `src/study_matcher/alessandro.py`. Historical reason for disabling: `docs/alessandro_seed_sweep.md` (363 calls, all `no_local_pdf`).
