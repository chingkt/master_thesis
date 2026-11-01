# Alessandro local PDFs and paired full-text evaluation

## Objective and current status

Resume the work interrupted by external-drive failures: establish a versioned PDF association, check the existing full-text tool, and compare the full matcher with the tool off versus on before repeating prompt optimization. Cochrane is not involved. OCR remains deferred.

**Completed 22 October 2026:** both 100-case arms finished successfully; see [pilot results](alessandro_fulltext_pilot_results_2026-10-22.md). The user explicitly approved metadata, abstracts and selected PDF excerpts for this evaluation. No paid embeddings, GEPA, analyst, reflector or OCR were used.

## Verified local inputs

PDF root: `.cache/pdf_stores/alessandro_pdfs/`, ignored by Git. PDFs occupy **14,970,634,437 bytes (14.97 GB)** across **30,166 filenames**, matching the previous filename inventory. These counts do not prove that every file was copied correctly from the drive; the old interrupted build did not hash every source file. However, **all 21,041 previously successfully hashed source PDFs match their local-copy SHA-256**, with zero mismatches. All local files have now been hashed.

Frozen mapping: `.cache/study_matcher/pdf_mappings/alessandro-local-pdfs-v1/`.

| State | Publications |
|---|---:|
| Source report IDs | 31,054 |
| Valid PDF header and SHA-256 recorded | 30,161 |
| File exists but invalid PDF header | 5 |
| No corresponding filename | 888 |
| PDF files without a source report-ID association | 0 |

Invalid-header report IDs: **922, 4022, 29047, 29057, 35925**. They retain explicit invalid status and are not attached as usable PDFs. Header checks and hashes are not a corpus-wide parser, identity, completeness or text-quality audit.

Mapping manifest SHA-256: `fcf8791baf4bc901455743c0db14919f4cbe8e560f47cf1da7c329681e5a0deb`.

Six previous native-text observations and two observed OCR needs transfer to the local copies only because individual PDF hashes match. All other valid-header files retain unknown text quality. No new OCR was performed. The interrupted external-root mapping is preserved separately rather than rewritten to point to different files.

## Reproducible evaluation sample

New sample: `.cache/study_matcher/samples/alessandro-seed-sweep-2k-pdfs-v1/`.

Original sample: `.cache/study_matcher/samples/alessandro-seed-sweep-2k-v1/`, unchanged.

- All **4,564 publication profiles** retained; **4,413** now have valid mapped PDFs.
- All **2,000 query cases** retained; **1,941** incoming publications have PDFs.
- Only the `local_pdf` field changed. Other publication fields, study profiles, query records, embedding texts and hashes remain identical.
- The original index manifest is copied unchanged as a snapshot. The evaluation reads the existing Qdrant collection; it does not rebuild/replace that collection or create new embeddings.
- The sample manifest pins original-input and mapping hashes. The preparation script refuses changed sources or changed prepared inputs.

Old fixed-evidence GEPA packets remain unchanged and do not gain excerpts automatically. If full-text access helps the full matcher, prepare new packets from the resulting verifier calls before optimizing again.

## Pilot design

**100 source studies, 50 existing-study and 50 new-study cases**, selected deterministically by hashing query IDs within each decision class. Selection does not use observed correctness, retrieval rank or PDF availability. Both arms run exactly the same query IDs against the full original retrieval corpus.

| Setting | Full text off | Full text on |
|---|---|---|
| Main-agent prompt | Binary main-agent seed | Same |
| Comparison prompt | Frozen binary v3 C3 | Same |
| Candidate interface | One study, yes/no | Same |
| Publication profiles | New PDF-linked profiles | Same |
| Search corpus/vectors | Original 2k-sweep collection | Same |
| Full-text tool exposed | No | Yes |
| Model and execution settings | Existing Gemma configuration, 8 workers | Same |

No instruction forces tool use. The experiment measures the effect of making the existing tool available under the existing prompts. If the agent never calls it, zero calls is a policy/usage observation, not evidence that PDF contents cannot help. Excerpts collected by the main agent can reach the binary verifier through its existing `targeted_full_text_evidence` input. The verifier cannot open PDFs independently.

Both arms receive the same PDF-linked profile inputs; the tool-availability flag differs. This permits the existing paired-report pipeline's identical-input-hash checks. A new off arm is run rather than comparing against an older no-PDF profile version. Stochastic execution can still cause changed decisions at temperature zero.

The pilot produces **200 main-agent case evaluations**, with additional verifier/model turns as needed. Paid embedding calls are blocked by a client that raises if fallback embedding is attempted. There is no GEPA, analyst or reflector in this experiment.

These are previously inspected Alessandro development cases. This is an exploratory ablation, not an independent generalization test; 100 cases can identify technical issues and tradeoffs but may give wide statistical intervals.

## Technical checks and outcomes to examine

The existing eight training-only preflight files were tested locally using the existing evidence tool: **six `evidence_found`, two `no_matching_text`**. These are technical extraction checks, not model decisions or corpus-wide OCR prevalence estimates.

After live completion, inspect accuracy, established weighted utility, paired 95% bootstrap intervals, exact McNemar test, fixes/regressions and outcome categories in the existing comparison report. The tool-outcome summary separates actual evidence successes, missing/unreadable PDFs and nonmatching text. Run traces and metrics record task tokens, latency and tool usage.

## Commands and artifacts

Local preparation and technical checks only:

```sh
cd /Users/kei/master_thesis
.venv/bin/python scripts/evaluate_alessandro_fulltext.py --count 100
```

After approval for PDF-excerpt transmission, run/resume the paired pilot:

```sh
cd /Users/kei/master_thesis
.venv/bin/python scripts/evaluate_alessandro_fulltext.py --count 100 --experiment-id alessandro-fulltext-100-v1 --run
```

Reuse the same command/experiment ID after an ordinary interruption; completed predictions are retained and saved run provenance must match. Interrupted failed predictions are not automatically rerun as successes. Preserve partial artifacts for diagnosis before deciding to create a new run.

After reviewing the pilot, the same script supports `--count 2000 --experiment-id alessandro-fulltext-2000-v1 --run` for a fresh complete paired sweep (4,000 main-agent case evaluations). This is not launched automatically.

Pilot artifacts: `.cache/study_matcher/fulltext_evaluations/alessandro-fulltext-100-v1/` (`plan.json`, `local_tool_checks.json`, then `version-summary.json` and `completed.json` after execution). Runs: `.cache/study_matcher/runs/alessandro-fulltext-100-v1-off/` and `...-on/`. Paired report after completion: `.cache/study_matcher/comparisons/alessandro-fulltext-100-v1/report.md`.

Configurations: `matcher.alessandro-fulltext-off.toml`, `matcher.alessandro-fulltext-on.toml`. Source: `scripts/evaluate_alessandro_fulltext.py`, `src/study_matcher/pdf_mapping.py`, `src/study_matcher/evidence.py`, `src/study_matcher/statistical_comparison.py`. Focused mapping/selection/full-text checks: **14 passed**. No old prompt, dataset or result files were rewritten.
