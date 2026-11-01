# Alessandro PDF mapping v1

Created 21 October 2026. This separates PDF availability from text quality and leaves historical experiment inputs unchanged.

## Current build status

**Update:** The local-copy mapping `alessandro-local-pdfs-v1` is now complete. See [local PDF evaluation preparation](alessandro_local_fulltext_evaluation_2026-10-21.md). The external-root interruption below is retained as history; it was not overwritten.

### Historical external-drive build

**Implementation complete; mapping build interrupted by external-drive read failures.** The initial inventory contained 30,166 report-ID filenames out of 31,054 source publications (888 absent). Before interruption, the journal recorded 21,041 valid-header, fully hashed PDFs, four invalid-header files, 737 missing reports and 382 read errors. These are partial-build counts, not final corpus results. The directory subsequently returned an empty listing, including outside the sandbox; the retry refused to freeze that snapshot. No completed `manifest.json`, frozen mapping or profile overlay exists yet. Historical experiment inputs remain unchanged. A subsequent retry after reconnection and a mount-settling wait also failed: direct header reads of `1007.pdf`, `34400.pdf` and `34644.pdf` returned **Errno 5: Input/output error**, including outside the sandbox. This is a file-read failure as well as an empty-listing problem; the cause has not been diagnosed.

Reconnect/check the drive, then resume from the existing journal with fewer concurrent reads:

```sh
cd /Users/kei/master_thesis
.venv/bin/python scripts/build_alessandro_pdf_mapping.py --workers 1
```

Unchanged completed records are reused; failed/unprocessed records are checked again. If the source dataset or observation audit changes before resumption, use a new version instead. [Readiness snapshot](alessandro_pdf_mapping_v1_readiness_2026-10-21.json) records the interrupted build. Ten mapping/full-text checks pass.

## What is versioned

The mapping associates each unique report ID from `.cache/alessandro_data/studies_dataset.json` with the exact filename `<report_id>.pdf` under `/Volumes/master_thesis/alessandro_pdf_store`. Its publication key is `bibliographic_report:<report_id>`. It does not use hidden source-study labels or fuzzy title matching.

On successful completion, artifacts live in `.cache/study_matcher/pdf_mappings/alessandro-pdfs-v1/`:

- `publication_pdfs.jsonl`: one record per source report, including explicit missing/invalid states, relative filename, byte size, SHA-256, and text-quality status.
- `manifest.json`: source dataset hash, PDF root, mapping version, summary, creation time and artifact hashes.
- `freeze.json`: manifest checksum. Completed versions cannot be rebuilt in place.
- `unmatched_files.json`: PDF filenames without a source report-ID match.
- `build_context.json` and `build_progress.jsonl`: resumable build provenance; completed experiment consumers use the frozen manifest and mapping.

PDFs stay on the external drive; no copies, OCR, model calls or embeddings are created. Hashing reads every associated PDF once. The build checks for PDF headers and stable file statistics, then verifies that the source and inventory did not change during the build. Disconnection/read errors prevent completion; rerunning the build can reuse unchanged records from its unfinished journal.

These checks establish a reproducible filename association and file fingerprint. They do not adjudicate every article's identity, completeness or PDF parser compatibility. A checksum snapshot also does not prevent external files from changing later. The existing full-text resolver checks size/existence but does not rehash every read.

## OCR decision

A corpus-wide OCR audit is **deferred**. It is unnecessary for building this mapping. Most files retain `text_quality.status=unknown`; availability does not imply successful text extraction.

Prior observations from the eight-file preflight are carried forward only when their PDF hashes match: six files yielded native-text evidence and two (`402.pdf`, `10550.pdf`) need OCR for the observed scanned content. This sample cannot estimate OCR prevalence. The historical audit JSON's visual-check prose incorrectly called 402 a one-page file; its actual recorded page count is seven. The corrected preflight Markdown explains this; the original JSON is retained as the hashed provenance input.

If the next full-text evaluation shows missing usable text is an important limitation, audit/OCR can be introduced as a separate versioned processing step. Without OCR, scanned evidence remains unavailable to the native-text tool and should not be interpreted as evidence against a match.

## Commands

After the build finishes, validate the frozen local mapping artifacts, without reading/re-hashing PDFs or requiring the drive:

```sh
cd /Users/kei/master_thesis
.venv/bin/python scripts/build_alessandro_pdf_mapping.py --check-only
```

Build a future version after adding/changing PDFs:

```sh
.venv/bin/python scripts/build_alessandro_pdf_mapping.py --version alessandro-pdfs-v2
```

After the build finishes, write a separate PDF-linked profile overlay from an existing sample:

```sh
.venv/bin/python scripts/build_alessandro_pdf_mapping.py \
  --profiles .cache/study_matcher/samples/alessandro-seed-sweep-2k-v1/publication_profiles.jsonl \
  --profiles-output .cache/study_matcher/pdf_profile_overlays/alessandro-sweep2000-pdfs-v1
```

This overlay changes only `local_pdf`; its own manifest links the source profile hash and mapping manifest hash. It is **not a complete runnable sample** and does not change queries, studies, splits, embeddings, search indexes, prompts or full-text configuration. Existing saved comparison/GEPA inputs still contain their old evidence; toggling full text does not enrich them retrospectively.

## Implementation and checks

- `src/study_matcher/pdf_mapping.py`: builder, unfinished-build recovery, manifest validation and nonmutating profile transformation.
- `scripts/build_alessandro_pdf_mapping.py`: local build/check/overlay CLI.
- `tests/test_pdf_mapping.py`: mapping coverage, checksums, explicit missing/invalid files, frozen-artifact tamper detection, disconnected validation, profile preservation, torn journals, partial-build resume, source mismatch, unsafe IDs, symlinks and hash-bound observations.

Next experiment: prepare a new full-text sample/config with the original study/query split, then run a small paired off/on evaluation with fixed prompts. Historical no-full-text runs remain controls. There is no need to rerun all GEPA experiments before establishing whether the PDF tool improves results.
