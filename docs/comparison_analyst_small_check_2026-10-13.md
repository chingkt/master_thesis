# Small training-only analyst check — 13 October 2026

Source: [live check report](../.cache/study_matcher/development_checks/comparison-analyst-20261013T091139061963Z/report.md), [exact exchanges](../.cache/study_matcher/development_checks/comparison-analyst-20261013T091139061963Z/analysis/001.json), [summary/facts](../.cache/study_matcher/development_checks/comparison-analyst-20261013T091139061963Z/summary.json), [provider usage](../.cache/study_matcher/development_checks/comparison-analyst-20261013T091139061963Z/lm_usage.json).

## Result: partial diagnostic improvement, incomplete investigation

Four saved training cases were supplied: two invalid-output failures and two correct controls, all for the same selected prompt. No new task evaluations, embedding calls or reflection-writer calls occurred. The analyst finished after two of ten allowed calls, producing two non-actionable findings. Provider-reported usage was 19,172 input tokens and 742 output tokens; reported cost was zero on the configured server.

The earlier E17 case is E1 in this check (`train:query:bibliographic_report:34721`). The analyst now correctly identified that S4's assessment cited P6, which belongs to S5. It did not repeat the previous guess about invalid dimension names or schema nesting. This is evidence of improvement on this targeted regression example, not proof of general clinical-analysis improvement.

For E2 (`train:query:bibliographic_report:10504`), it recognized cross-candidate citations as the error category. However, its observation said P2/P3/P4/P5/P18 belonged to other candidates. **P2 actually belongs to S1 and is allowed** in that assessment. The concrete outside IDs in the first two assessments were P3/P4/P5/P18; the fourth assessment improperly cited P4. Thus the diagnosis category was right but its enumeration was imprecise. The inferred motive (trying to contrast studies within one assessment) remains a hypothesis, not an observed model intention.

## Why no finding reached GEPA

The model itself set both findings to `prompt_actionable: false`, with empty `suggested_change` and `change_test`. It omitted `kind`. The code did not convert a proposed actionable fix into a rejection: none was proposed. The writer filters out non-actionable findings, so these diagnoses would not produce forwarded findings in a full run. Counts/status would still be available.

Both findings claimed sufficient evidence and no uncertainty despite incomplete reads. The stricter complete-read validator currently gates actionable findings only. Its repair opportunity also runs only when an attempted actionable finding fails the evidence requirements. Consequently, an early non-actionable finish does not trigger that repair.

## Read audit

The analyst used literal searches rather than reading each small section from offset zero:

| Case / section | Unread prefix | Total section characters |
|---|---:|---:|
| E1 output | 87 | 2,134 |
| E1 diagnostics | 252 | 599 |
| E2 output | 102 | 2,228 |
| E2 diagnostics | 615 | 962 |

It read 4,867 characters in total. It did not separately request `errors`, inspect either success control beyond the initial supplied excerpts, or return preservation notes. Its four requested sections could all have fit in individual 16,000-character pages. No context-window exhaustion or read-budget exhaustion was recorded. The immediate issue was early stopping and the choice to skip prefixes, not insufficient allowed calls.

## Recommended next step

Use a small deterministic investigation checklist for this check: automatically provide complete output/error/diagnostic sections when small, require one control comparison, and require either a concrete testable change or an explicit evidence-based reason why no change is warranted. Keep partial-read and uncertainty accounting for non-actionable findings too. Do not force a model to invent a prompt change just to pass the check. Repeat on these training cases before launching another full analyst-on GEPA run.

This document is an analysis of the finished check. It does not modify the protocol or claim improved optimized prompts.

## Completed v3 recheck

After explicit approval, the same four training cases were sent to the same Gemma endpoint using protocol v3. [Recheck report](../.cache/study_matcher/development_checks/comparison-analyst-20261013T092650220483Z/report.md), [exact audit](../.cache/study_matcher/development_checks/comparison-analyst-20261013T092650220483Z/analysis/001.json), [usage](../.cache/study_matcher/development_checks/comparison-analyst-20261013T092650220483Z/lm_usage.json).

| Measure | First check (v2) | Recheck (v3) |
|---|---:|---:|
| Analyst calls | 2 | 2 |
| Actionable findings | 0 | 1 |
| Complete technical sections supplied | 0 of the 4 requested sections | 12 of 12 automatic sections |
| Success-control comparison | None | E1 failure versus E3 success |
| Input tokens, provider reported | 19,172 | 30,091 |
| Output tokens, provider reported | 742 | 1,191 |

The analyst correctly described both failures, including the exact invalid IDs in E2 without wrongly including allowed P2. It proposed explicitly prohibiting cross-candidate citations inside each dimension assessment while preserving the existing candidate-scoped citation rule. This reinforces an existing rule; usefulness must still be measured by evaluating a revised prompt, not assumed.

The first response omitted E2's case check and some control receipts. The validator requested a repair; the second response supplied both. The final report passed the investigation checklist and contained one actionable technical finding covering the two failures. All twelve small output/error/diagnostic sections were supplied completely, without needing the model to request them. The comparison with E3 established a valid-citation control, not independent validation of clinical reasoning.

The analyst still uses speculative language about why the task model made the error; those motives are hypotheses. Its proposed tests mention conflicts between candidates, whereas the actual task is query-to-candidate identity. A subsequent writer should preserve that task scope and test citation validity without assuming the clinical conflicts are correct. No writer, task evaluation, embedding or full GEPA run was performed by this recheck.

An initial sandboxed attempt failed on the connection before any completed response, and the first escalation was blocked by approval review. The completed recheck above occurred only after the user's explicit four-case approval.

## Six-case simplified-interface check (v4)

The completed [v4 report](../.cache/study_matcher/development_checks/comparison-analyst-20261013T123013945884Z/report.md) and [exact transcript](../.cache/study_matcher/development_checks/comparison-analyst-20261013T123013945884Z/analysis/001.json) were compared with the [previous six-case v3 check](../.cache/study_matcher/development_checks/comparison-analyst-20261013T093216314336Z/analysis/001.json). The complete saved six-case record lists were verified equal, not just their IDs.

| Measure | Six-case v3 | Same six cases, v4 |
|---|---:|---:|
| Analyst calls | 3 | 1 |
| Investigation checklist complete | No | Yes |
| Actionable findings | 0 | 1 |
| Input tokens (provider reported) | 67,980 | 21,313 |
| Output tokens (provider reported) | 2,977 | 806 |
| Total tokens | 70,957 | 22,119 |

Total reported tokens fell **68.8%** in this pair. The simplified format returned an assessment for all six cases in one call without a repair exchange. This is a measured single-pair improvement, not a general cost guarantee or statistical test of analyst effectiveness.

Against deterministic saved facts, the analyst correctly identified E2's empty citation lists and the three cross-candidate citation failures in E3/E4/E6. The invalid publication IDs named in those three assessments matched the recorded violations. It compared failure E3 with success E5, whose recorded assessments cited only P1/P2. Python attached the complete technical receipts; all 18 technical sections had been supplied. The model did not need to copy receipt IDs.

Its combined recommendation covers E3/E4/E6: explicitly restrict every assessment's citations to the incoming publication plus publications assigned to the assessed candidate. It proposes checking that restriction when several candidates are marked contradictory. This recommendation uses task-visible information and does not depend on analyst diagnostics. E2 was diagnosed but is not covered by this combined recommendation. The existing prompt already contains a citation-scope rule, so whether stronger wording changes behavior remains untested.

Limitations: Several uncertainty/alternative-explanation entries say `N/A`; causes attributed to model intentions are hypotheses. The successful identity decisions match source labels, but full clinical evidence was not reviewed and the analyst acknowledges excerpt truncation. This check supports improved interface reliability on technical citation errors, not broad clinical failure-analysis quality or improved comparison accuracy. No reflection writer, prompt candidate evaluation or full GEPA run was performed.

Recommended next experiment: a small training-only comparison of analyst diagnoses on false support, missed matches and reference rejection, before extrapolating this technical success to all failure classes. The v4 interface can be retained for that experiment.

## Identity-failure check: protocol v4 did not complete

[Exact analyst history](../.cache/study_matcher/development_checks/comparison-analyst-20261013T124035096516Z/analysis/001.json), [summary](../.cache/study_matcher/development_checks/comparison-analyst-20261013T124035096516Z/summary.json), [provider usage](../.cache/study_matcher/development_checks/comparison-analyst-20261013T124035096516Z/lm_usage.json).

Five new training cases: one false support, one missed match, one reference rejected and two correct controls. All fifteen small technical sections were supplied completely. The analyst nevertheless exhausted ten calls without a final usable report; zero actionable findings. Reported usage: **187,404 input tokens, 1,664 output tokens**.

### Evidence-read interface failure

The first response attempted a clinical recommendation from bounded excerpts. Complete query/relevant candidate evidence was required before forwarding; the validator correctly blocked it. The analyst then requested `section: candidate` but omitted the required `study_id` field, using `find: S4` or `find: S3` instead. That does not select a candidate section. The same malformed batch was repeated through call ten despite the error message.

The batch handler compounded the problem: it processed the first query read, then raised on the malformed candidate read, preventing subsequent requests and the first read's text response from reaching the model in that batch. Six repeated partial query receipts were recorded. They started at character 13, omitting the query prefix. No candidate evidence read succeeded. This is an interface/execution reliability failure as well as model behavior; increasing the context window or call budget is not the first remedy.

Recommended narrowly scoped read-layer fixes while retaining the simplified assessment contract: expose a per-case candidate ID list, show a correct candidate-read example with `study_id`, return concrete per-request errors and successful reads independently, and detect repeated identical invalid requests. Auto-supply short queries and relevant small candidate sections where budget permits; do not silently infer ambiguous candidate identifiers from arbitrary search strings. No implementation change was made during this results analysis.

### Problems in the attempted clinical diagnosis

The attempted recommendation was not a trustworthy clinical finding:

- E2 (`train:query:bibliographic_report:15390`) selected S4 although source reference is S1. The analyst suggested treating a protocol and a trial report as distinct entities. Publication types can belong to the same underlying study. Moreover, S4's abstract describes planned recruitment and aims, so calling it a completed-trial report was not established. The query is sparse; source label alone cannot justify a particular clinical rule.
- E4 (`train:query:bibliographic_report:13155`) rejected reference S4. The analyst called that rejection correct based on author variation, despite shared title/intervention/duration evidence and no full investigation. Author differences alone do not prove separate studies. This remains a disputed identity judgment requiring review, not a demonstrated false positive prevented.
- E5 (`train:query:bibliographic_report:14460`) missed S3. The analyst leaned on matching N=21, but full supplied metadata also shows **12 versus 16 weeks** and differing author lists. The source reference could still be right, but matching sample size does not resolve those discrepancies. Neither forced acceptance nor forced rejection is supported by this analyst attempt.

Retain v4's simpler finish schema, but fix evidence access before another identity-analysis check. Targeted technical-citation success did not transfer automatically to clinical identity analysis. This check does not establish clinical explanation accuracy or optimized-prompt improvement.

## Identity check after read-layer fixes (v5)

[Report](../.cache/study_matcher/development_checks/comparison-analyst-20261013T173545690276Z/report.md), [exact evidence/history](../.cache/study_matcher/development_checks/comparison-analyst-20261013T173545690276Z/analysis/001.json), [usage](../.cache/study_matcher/development_checks/comparison-analyst-20261013T173545690276Z/lm_usage.json).

This check used **five different cases** from the previous failed identity check, because `--exclude-prior-checks` excluded the previous five. It is evidence of successful operation on new cases, not a controlled same-case before/after comparison.

The report completed in **four calls**, with **zero request errors**, one schema/evidence-checked actionable finding and complete assessment coverage. The analyst paged candidate S4 in E1 from offset 0 through offset 16,000 to complete its 27,540-character section. Calls 1 and 3 supplied 16,000 and 11,540 new evidence characters respectively; duplicate small reads were reused. Total supplied evidence was 58,544 characters. Provider usage was **126,330 input and 2,772 output tokens**. The ten-call cap did not prevent completion.

### Interpretation of the recommendation

The analyst recommends treating follow-up phases, participant subsets and subsets of interventions as support or unknown rather than conflict unless there is fundamental incompatibility. It passed the automatic access/schema checks; that does **not** establish that the clinical mechanism is correct. This wording risks upgrading a possible relationship to positive evidence and potentially increasing false support. A safer experimental formulation would require explicit linkage before calling an extension/subset relationship support; unexplained differences can remain unknown. No candidate prompt was generated or tested in this check.

### Case audit

- **E1 / missed match / query 16425, reference S4:** the query explicitly describes 185 participants completing extensions after three six-week switch studies (71 conventional, 71 olanzapine, 43 risperidone). Candidate publications describe the earlier 270-patient switching cohorts (108/104/58). This is consistent with a completer-subset explanation, but the analyst's statement that the cohorts were identical is inaccurate. The complete candidate metadata did not contain a literal 52-week/extension mention in the audit search. Linking subsequent phases remains an evidence-based hypothesis; matching research programme alone is insufficient.
- **E2 / false support by source label / query 16508, reference S2, chosen S1:** the analyst says S1 was mostly thematic and S2 supplied pharmacogenomic evidence. However, S1 includes P4, *Applicability of a genetic signature for enhanced iloperidone efficacy in the treatment of schizophrenia*, with a six-marker analysis, PANSS-T results and NCT00254202. The query also describes the six-SNP signature and diagnostic specificity. S1 has considerably more direct evidence than the diagnosis acknowledges. S2 contains related pharmacogenomic abstracts. This is a potential source-grouping ambiguity, not proof that the source reference is wrong. Do not treat S1 as obviously clinically incorrect without reviewing the grouping. OCR-like omissions in reported doses/counts also warrant caution.
- **E5 / reference rejected / query 1817, reference S3:** incoming and candidate publications have no usable abstracts. The query title compares two drugs; candidate study metadata lists four interventions and shares two authors. A title naming two drugs does not establish exactly two trial arms, and four listed interventions do not alone prove a four-arm design. A subset explanation is plausible, not established. The analyst's assertion of a confirmed two-arm-within-four-arm relationship exceeds the available evidence.

The recommendation also claims to address E2, but relaxing phase/subset handling does not specifically address choosing among closely related pharmacogenomic study groups. The claimed supporting-case count of three is a count of cited cases, not three verified demonstrations of the same root cause. Successful controls were checked technically; their complete clinical packets were not independently adjudicated.

### Next step

Keep v5's read interface. Review these three source groupings and evidence sufficiency before using this diagnosis to prescribe broader matching rules. The technical read loop is resolved in this run; reference ambiguity and overconfident causal conclusions are the remaining concern. An automatic `prompt_actionable` flag is a procedural gate, not clinical adjudication.

## First high-reasoning identity check

[Report](../.cache/study_matcher/development_checks/comparison-analyst-20261013T175931156095Z/report.md), [exact audit](../.cache/study_matcher/development_checks/comparison-analyst-20261013T175931156095Z/analysis/001.json), [per-call server usage](../.cache/study_matcher/development_checks/comparison-analyst-20261013T175931156095Z/lm_usage.json).

Five new training cases, not the earlier default-thinking cases. The requested effort was **high**, and both server responses reported nonzero reasoning tokens. The analyst completed in **two calls**, with one repair to add the required relevant candidate IDs, no read errors, one procedural actionable finding and a success-control comparison. Complete small clinical sections were supplied automatically; the model made no additional reads.

Usage: **41,483 input tokens; 8,851 completion tokens, including 6,755 reasoning tokens** (2,096 remaining completion tokens). Total server latency about **71.9 seconds**. Do not add reasoning tokens again. This is a different cohort, so it is not a controlled test proving that high thinking reduces total usage or improves diagnoses.

### Review of the diagnoses

- **E4 / reference rejected / query 1916:** this is the strongest finding. The task put S2 in contradictory_study_ids while its dimension assessments were four support judgments and one unknown. Its final explanation explicitly said identity was unconfirmed and a follow-up relationship was possible, without identifying an actual conflict. Restricting the contradictory list to explicit conflicts addresses a demonstrated semantic inconsistency. It does not automatically establish identity: removing the incorrect contradiction while retaining null changes utility from reference rejection to missed match, not necessarily to a correct decision.
- **E1 / false support / query 16997:** the query is a generic personal-communication record (Taixiang W, 2008), with no study-specific clinical details. A candidate has identical generic bibliographic fields. This supports concern about ambiguous/nonunique metadata. The analyst's statement that it had identified the same document was stronger than the evidence: matching generic fields does not prove document identity. The masked reference association cannot be clinically reconstructed confidently from that query alone. Consider the case an evidence-sufficiency/possible metadata-collision example, not proof that all metadata matches should be rejected.
- **E2 / missed match / query 17445:** neither query nor reference companion has an abstract. They share journal/year and clozapine-related context, but the author lists overlap only on Angst J, not completely. The analyst's “matching authors” wording overstates that overlap. Null can be understandable under the visible evidence even though the source reference is S5. Missing comparator information was already marked unknown by the task, not conflict, so the recommended unknown-not-conflict instruction does not specifically resolve this case.

### Interpretation

The final recommendation is more conservative than the previous subset-as-support rule: distinguish nonunique metadata from study identity, treat omissions as unknown, and reserve contradictions for explicit incompatibility. The contradictory-list rule has a directly supported case. The broader clinical evidence threshold needs scrutiny because sparse bibliographic records can legitimately identify studies when distinctive; clinical-detail absence is not universally a reason to reject identity.

The report still claims missing/truncated full evidence for sections already supplied completely. Distinguish full available metadata from absent abstracts or source-truncated text; read completeness does not mean the underlying source is complete. Its global recommendation combines three different mechanisms, so its supporting_case_count=3 is not three adjudicated demonstrations of one causal fix. No new comparison outputs or optimized prompt were evaluated; performance improvement is unmeasured.

`lm_usage.json` contains valid provider usage. The embedded `analysis/001.json` model-usage snapshot was null because the small-check progress callback hid LM counters. The callback now exposes those counters for future checks; existing artifacts were not rewritten. This telemetry fix does not change the reported values above or analyst behavior.
