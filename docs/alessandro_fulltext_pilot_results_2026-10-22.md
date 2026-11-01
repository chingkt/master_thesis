# Alessandro full-text pilot: results

Completed 22 October 2026. All 200 main-agent case evaluations finished without execution failures. This is a paired development ablation, not an independent generalization test.

## Result

Making the existing PDF tool available did **not establish a full-matcher improvement** in this 100-study pilot. Accuracy changed from **84% to 83%**, with **two fixes and three regressions**. The 95% paired bootstrap interval for the difference is **−5 to +3 percentage points**; exact McNemar p = **1.0**. Established weighted utility stayed **0.750 → 0.750**, with difference interval **−0.05 to +0.06**. These intervals do not establish equivalence or rule out a meaningful effect in a larger evaluation.

| Metric | Full text off | Full text on |
|---|---:|---:|
| Correct final decisions | 84/100 | 83/100 |
| Existing-study accuracy | 40/50 (80%) | 38/50 (76%) |
| New-study accuracy | 44/50 (88%) | 45/50 (90%) |
| Weighted decision utility | 0.750 | 0.750 |
| Missed existing studies | 7 | 9 |
| False matches on new studies | 6 | 5 |
| Wrong existing-study assignments | 3 | 3 |
| Execution failures | 0 | 0 |
| Input tokens | 10,308,178 | 10,983,736 |
| Output tokens | 149,170 | 146,866 |
| Total tokens | 10,457,348 | 11,130,602 |
| Mean case latency | 51.42 s | 56.16 s |
| Median case latency | 45.58 s | 45.80 s |
| Search calls | 275 | 273 |
| Comparison-subagent calls | 178 | 156 |
| PDF-tool calls | 0 | 49 |

The two arms used **21,587,950 tokens total**. Full text increased recorded tokens by **673,254 (+6.44%)** and mean case latency by **4.75 seconds**. The paired latency difference interval is −0.38 to +11.10 seconds; the per-case token difference interval is −3,505 to +17,606 tokens. These are saved provider usage measurements, not a paid-model invoice estimate. Reasoning tokens are part of output tokens, not added again. Summed case latencies are not elapsed runtime with eight workers.

Utility retains the established rule: +1 correct final decision; 0 missed existing study; −1 false match, wrong assignment or execution failure. Accuracy and utility differences use paired study resampling stratified by expected decision; 20,000 resamples. The utility supplement is saved separately because the existing generic comparison report does not include this weighted metric.

## PDF access works, but sequencing limits verifier exposure

The agent called the full-text tool **49 times across 13 queries**:

- **29 calls returned evidence**, across nine queries.
- **20 calls returned `no_matching_text`**. This status alone does not distinguish image-only text, language/search-term mismatch or genuinely absent terms.
- There were **no unavailable/parse-error PDF-tool responses** in these calls. This supports working local access for the selected files, not parser compatibility for the entire corpus.
- Of the 13 PDF-using queries, eight were correct in both arms, three wrong in both, one a fix and one a regression.

Only **two queries**, accounting for **four verifier calls**, supplied nonempty PDF snippets to the comparison subagent. In **seven of the nine queries with successful extraction**, every successful PDF read happened **after the query's last verifier call**. The main agent could see those excerpts, but the comparison subagent did not subsequently receive them. Successful extraction therefore did not usually become an enriched verification decision.

Two both-wrong cases repeatedly fetched evidence after their last verification: incoming reports **38499** (11 successful reads, verification event 7 followed by evidence events 10–20) and **42218** (eight successful reads, verification event 8 followed by evidence events 9–16). This is a concrete orchestration pattern to inspect; the trace alone does not prove which individual excerpt would have corrected the final decision.

## Changed decisions

| Incoming report | Change | PDF use in full-text arm | Utility change |
|---|---|---|---:|
| 18868 | Missed existing study → correct match | None | +1 |
| 7340 | False match → correct new study | One successful read; snippets reached three verifier calls | +2 |
| 3394 | Correct match → missed existing study | Eight reads, all `no_matching_text` | −1 |
| 41389 | Correct match → missed existing study | None | −1 |
| 41075 | Correct match → missed existing study | None | −1 |

The repair for 7340 is consistent with a useful evidence-enriched workflow, but this single stochastic paired execution does not prove that the excerpt caused the fix. Three of the five changed cases did not use the PDF tool, so the net accuracy difference cannot be attributed solely to PDF content. Tool availability can alter planning, and repeated model executions can differ even at temperature zero.

## Interpretation and next step

The local-copy and PDF-linkage problem is resolved for the evaluated files. The remaining question concerns **when evidence is gathered and whether the verifier receives it**. This result does not justify rerunning every GEPA optimization immediately.

First review the 13 PDF-using traces, especially 7340, 3394, 38499 and 42218. Then test a small, explicit evidence-sequencing revision: gather useful full text before verification, or reverify a plausible candidate when materially new evidence arrives afterward. Avoid repeated reads that add no new evidence. Treat this as a new experimental arm; preserve the completed run and prompts.

OCR can remain deferred. If the `no_matching_text` cases are to be improved, assess the files actually involved before deciding whether broader OCR is worth implementing. The current results do not estimate corpus-wide OCR needs.

After the workflow review, the same prepared sample supports the full 2,000-case paired sweep. It has not been launched: approval and execution in this task covered the 100-case pilot. New full-text-enriched GEPA packets would need to be constructed from actual verifier inputs; old frozen packets remain unchanged.

## Reproducibility and artifacts

Both arms used the exact binary main-agent seed and frozen binary C3 comparison prompt, the same PDF-linked profiles, query IDs, study profiles, original Qdrant collection and stored vectors. Only full-text-tool availability differed. Static retrieval was identical: recall@10 **94%**, MRR **0.842** on the 50 existing-study queries. The 100 queries were selected deterministically without considering correctness or PDF availability, balanced 50 existing/50 new. All belong to the previously inspected Alessandro development sweep.

[Preparation and mapping details](alessandro_local_fulltext_evaluation_2026-10-21.md). [Machine-readable result snapshot](alessandro_fulltext_pilot_results_2026-10-22.json).

Original generated comparison: `.cache/study_matcher/comparisons/alessandro-fulltext-100-v1/report.md`, with `summary.json` and `cases.jsonl` alongside it. Supplemental usage and utility: `.cache/study_matcher/fulltext_evaluations/alessandro-fulltext-100-v1/pdf_usage_and_transitions.json` and `supplementary_analysis.json`. Actual traces, token metrics and rationales: `.cache/study_matcher/runs/alessandro-fulltext-100-v1-off/` and `...-on/`. Frozen experiment plan: `.cache/study_matcher/fulltext_evaluations/alessandro-fulltext-100-v1/plan.json`.
