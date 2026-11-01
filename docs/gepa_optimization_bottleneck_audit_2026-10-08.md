# Why GEPA is not producing a reliable improvement

Audit date: 8 October 2026. Main run: `alessandro-hard-mix-1k-dual-replay-v4`. Historical comparisons: manager-only v3, its MVP comparison, and the 2,000-study seed sweep.

## Assessment

GEPA has produced prompt changes and local improvements, but the latest run has not demonstrated a reliable improvement in study matching. The evidence points to several interacting limits: shallow autonomous search, an identifier-normalization gap, comparison rules that trade missed matches for false matches, sparse component-specific training signal, lossy and very long reflection inputs, and replay vetoes affected by variable model outcomes. More iterations alone would not resolve these limits.

This is an artifact and code audit, with an offline identifier-retrieval counterfactual. It made no live model or embedding calls and changed no application code, prompts, scoring, search priorities, datasets, or replay settings. Findings below distinguish observed behavior from explanations requiring a controlled experiment.

## 1. What actually improved, and what did not

| Experiment | Seed accuracy → selected accuracy | Seed utility → selected utility | Interpretation |
|---|---:|---:|---|
| v3 manager only, 200 optimization-validation queries | 74.0% → 78.5% | 0.600 → 0.680 | Development improvement; selected C8 fixed 12 and broke 3 cases |
| v3 seed/C8 on separate 100-study MVP | 90% → 91% | See paired MVP report | Only 2 fixes and 1 regression; accuracy-difference interval −2 to +4 percentage points |
| v4 alternating manager/comparison with replay, same 200 optimization-validation queries | 74.5% → 76.5% | 0.615 → 0.620 | Selected C3 fixed 10 and broke 6; all 6 new regressions were false matches |

**v4 restarted from the original seed pair. It did not start from v3's C8 manager.** Thus adding comparison optimization was not a continuation of the previous best prompt. v4 also changed replay and reflection context; this is not a controlled experiment attributing the difference to multi-component optimization alone.

The v4 seed had 149 correct, 25 missed existing studies, 14 false matches, 11 wrong existing-study assignments, and one execution failure. C3 had 153 correct, 18 missed, 17 false matches, 12 wrong assignments, and no execution failures. Utility correctly exposes the trade-off: `(149−26)/200 = 0.615` versus `(153−29)/200 = 0.620`. Its weights are not a bug and should remain unchanged.

C3's descriptive paired accuracy interval is **−2 to +6 percentage points**, its utility interval **−0.065 to +0.075**, and exact McNemar p = **0.4545**. These intervals do not account for choosing the winner on these same validation cases. They are not evidence of generalization. C3 also used **21% more model tokens** than its seed.

All four v4 candidate pairs have 200 unique validation records, and their scores and component hashes match the saved results. The five recorded optimizer-source hashes still match the current files. The earlier train/validation cache-ID collision was fixed; it is not an explanation for v4's result.

The automatic failure categories show where the remaining errors concentrate:

| Primary cause | Original 2,000-study sweep | v4 seed, 200 cases | v4 C3, same 200 cases |
|---|---:|---:|---:|
| Search orchestration | 95 | 20 | 18 |
| Comparison | 76 | 12 | 15 |
| Candidate inspection | 51 | 9 | 9 |
| Final decision | 25 | 8 | 4 |
| Retrieval | 24 | 1 | 1 |
| Execution | 4 | 1 | 0 |
| Total errors | 275 | 51 | 47 |

The source sweep and development validation are different distributions; compare seed and C3 within the same 200 cases. In C3, the search category contains fifteen uncalled-route and three insufficient-depth cases; comparison contains fourteen false-support and one contradictory-target case. The primary-cause classifier assigns one label by precedence, so these counts are not independent causal experiments or guaranteed recoverable improvements. Its execution category also differs from the raw execution-outcome count when another diagnostic takes precedence.

## 2. Search behavior is a larger immediate limitation than search availability

The existing-study targets are often available, but the manager does not reach them.

| Validation behavior, 200 queries | Seed | C3 |
|---|---:|---:|
| Cases using lexical search | 194 | 193 |
| Cases using identifier search | 197 | 119 |
| Cases using general semantic search | 44 | 59 |
| Cases using any page beyond page 1 | 0 | 1 |
| Cases whose maximum requested rank was at most 5 | 200 | 197 |
| Cases using evidence-coverage check | 24 | 33 |
| Mean manager model steps | 6.415 | 6.750 |
| Highest manager step count | 15 | 15 |
| Cases reaching configured 24-step maximum | 0 | 0 |

C3's wording includes broader search, yet its behavior remains shallow. Of its 47 errors, 46 stayed within rank five. Tool descriptions and prompt intentions are not evidence that the behavior was adopted. This also explains why adding descriptions earlier did not settle the disclosure/depth problem.

Independent retrieval audits give these **oracle unions across routes**, not achievable end-to-end accuracies:

| Existing-study target within at least one route | Training, /400 | Validation, /100 |
|---|---:|---:|
| Top 5 | 334 | 88 |
| Top 10 | 348 | 90 |
| Top 20 | 365 | 92 |
| Top 50, current tool limit | 377 | 99 |
| Top 100, audit only | 391 | 99 |

This separates two problems. Many reachable cases need better route selection, depth, inspection, or verification. Another **23 training targets** are absent from all routes within the current depth limit; a prompt cannot retrieve those under the current index and tool contract. The corresponding validation count is only one, so the training split has a greater fraction of retrieval-limited cases.

The coverage tool reports deficiencies but does not block a final decision. Its depth check uses the deepest attempted route, and its comparison check requires overlap between inspected and compared candidates, not comparison of every inspected candidate. These are useful diagnostics, not completeness guarantees. This audit does not recommend enforcing every route or reinstating a semantic-first policy; search order remains the agent's decision.

## 3. A confirmed identifier-normalization gap

`build_publication_profile()` extracts registration IDs from title and abstract, excluding authors. Yet Alessandro often stores a registry identifier in the author field, for example `authors = ["NCT00158366"]`. Exact-ID retrieval consults the normalized identifier fields and does not independently parse authors.

In the 4,564-publication corpus, **499 publications** have a recognizable author-field registration ID missing from their normalized registration-ID list. This includes 44 training queries and 11 validation queries, but the larger benefit comes from making companion registry records searchable too.

An offline counterfactual added recognized author-field IDs to copied profiles, rebuilt exact identifier lookup in memory, excluded the incoming publication, and checked whether the reference study was retrieved:

| Exact-ID target reachability | Current | Including author-field IDs |
|---|---:|---:|
| Training existing-study queries | 15/400 | 63/400 |
| Validation existing-study queries | 6/100 | 15/100 |

Of the nine newly reachable validation targets, **six were C3 errors**: reports 39766, 40237, 38827, 40929, 39127, and 41075. The other three were already correct. This is a retrieval opportunity, not a prediction that all six would become correct. Exact identifiers also require ambiguity and identity checks.

No new-study query gained an exact-ID hit in this particular counterfactual. That is a dataset observation, not a general guarantee. The simulation did not modify stored profiles or indexes and required no embeddings.

Some generated prompts tell the manager to extract or use IDs from any field. However, search arguments are only `rationale`, `top_k`, and `page`; rationale does not alter the query. A prompt cannot repair this indexing gap. DOI is also unavailable in every profile, but inspection of the raw source confirms that the source itself has no DOI field: that is missing source information, not evidence of an importer dropping supplied DOIs.

## 4. Comparison optimization moved toward compatibility rather than identity

The selected comparison prompt tells the model to reconcile sample-size differences, recognize follow-ups, and prioritize research lineage when clinical dimensions and authors or identifiers align. Those are useful considerations when supported by evidence. However, related publications can describe different trials within the same research program.

The key distinction is:

- A difference has a plausible explanation: this can remove a contradiction.
- Evidence establishes that the publications describe the same underlying study: this supports a match.

Several proposals blur this distinction by treating explainable sample-size differences as positive support. Proposals also discuss pilot versus phase-II studies as possible reporting variations, although those can be separate studies. A verifier that becomes more permissive can recover follow-ups while merging genuinely distinct trials.

Observed comparison-labelled failures were **12 for the seed and 15 for C3**. C3 recovered three of the original twelve, but introduced five new comparison-labelled false matches. C1, which changed only the comparison prompt, already showed the trade-off: accuracy rose from 149 to 152 correct, while utility fell from 0.615 to 0.610.

Metadata inspection of C3 regressions illustrates different difficulties:

- Report 40903 describes a 13-patient blonanserin/olanzapine PET study with a crossover component. The chosen study contains an 18-patient transdermal-patch phase-II study. Shared drug, disease, and PET terminology are insufficient to resolve the distinct designs.
- Report 33770 describes the HospitalitY peer-support intervention, with NTR5815 stored in its author field. It was linked to another peer-support study. Related intervention themes require study-specific verification.
- Report 22386 and its selected candidate both describe 58 participants, the same two drugs, and eight weeks. This is a difficult reference-link case: the supplied study grouping says they differ, but metadata overlap alone cannot independently certify or overturn that label.
- Queries 8535, 23816, and 5210 have no abstract. Some plausible-looking links cannot be securely resolved from the available metadata.

These examples are diagnostic metadata reviews, not clinical adjudication. Automatic `comparison_false_support` means that a wrong final match was endorsed by comparison under the supplied labels; it does not prove which biomedical inference was wrong.

## 5. Comparison has architectural limits that prompt edits cannot remove

The subagent is stateless and has no tools. It receives only the candidate studies selected by the manager. It cannot repair a missing target or perform a new search.

The `compare_candidate_studies` rationale is recorded for audit but **not included in the subagent's model payload**. A manager request such as “check whether these enrollment numbers refer to a subgroup” therefore does not directly focus the verifier. The payload contains the incoming publication, selected candidates, and gathered full-text evidence.

Comparison already loads candidate details and counts as inspection. Requiring `get_candidate_study` as well may help the manager independently review evidence, but it does not give the verifier new underlying publications. Repeated inspection and unchanged comparison can add tokens without adding evidence.

The response schema and validators check structure and citation visibility, not whether a cited publication entails an asserted identity claim. The dimension evidence lists are optional. A validly formatted `support` judgment can still be medically unsupported. Full text is disabled and no corpus publication has a linked local PDF, so prompt optimization cannot manufacture missing recruitment or trial-design information.

## 6. The comparison component gets little directly relevant failure signal

All 800 training queries appeared once in the main minibatches. But alternating components means each component sees only part of that pass. Across the **12 comparison proposals**, the reflection inputs contained **384 cases**, only **27 of which were automatically classified as comparison failures**. Each comparison proposal saw between one and four such failures.

Other cases can still teach useful behavior, and automatic cause labels are imperfect. Nevertheless, a comparison update often receives mostly successes and problems caused by search, inspection, or retrieval that the comparison component cannot fix. This dilutes the component-specific signal.

The manager also changes which comparisons happen. An end-to-end gain or loss is therefore a mixture of search, candidate selection, verification, final decision, and service variability. Multi-component support does not by itself isolate the verifier's quality. A fixed-input comparison benchmark would make this measurable while retaining end-to-end utility as the final criterion.

## 7. Reflection inputs are large and lossy

Each proposal received 32 training evidence packets. Actual reflection prompts were **328,799–371,254 characters**, median **355,411**. The model usage log records **2,332,889 input tokens over 25 reflection calls**, about **93,316 per call**. This is not evidence of context overflow; the risk is reduced attention to the few decisive examples.

Across the 800 main reflection packets:

- 465 contained a string-truncation marker.
- 559 contained a list-truncation marker.
- 338 had their inspected-candidate section shortened further to fit the packet budget.
- 35 had reference-companion sections shortened and 27 had comparison sections shortened.

The generic compactor keeps the first eight items of every list. Of 813 comparison entries still retained as structured excerpts, **249 had clipped dimension-assessment lists**; 235 of those retained no `trial_identifiers` assessment. This does not prove every omitted tail contained an identifier judgment, but it exposes an order-sensitive loss of potentially decisive dimensions. Multi-candidate comparisons are particularly vulnerable because one candidate's early dimensions can fill the list.

The feedback records comparison outputs but does not copy the original comparison input. It instead supplies the last two explicit inspections and at most two reference companions. Search attempts include arguments and diagnostics, not the search-result publication excerpts.

**This is not wholesale absence of candidate evidence:** 60 of the 61 comparison-labelled failures in all main reflection packets had an explicit inspection section. The stronger supported concern is selective, lossy evidence. For example, 67 of 99 missed-match packets had their inspected-candidate sections shortened. A reflector may see the verifier's interpretation more clearly than the evidence needed to challenge it.

Increasing the minibatch further would increase this load. Representativeness of candidate evaluation and depth of reflection are different needs. GEPA's [batch-sampling guide](https://gepa-ai.github.io/gepa/guides/batch-sampling/) explicitly describes that trade-off; a smaller reflection batch is a reasonable experiment, not a guarantee. Its current documentation may differ from the installed version, 0.1.4; the behavior above was established from local artifacts and code.

## 8. Replay is preserving successes, but a single variable case can veto progress

There were 25 proposals: fourteen failed the main minibatch improvement check; eleven reached replay, of which eight were rejected and three accepted. No candidate was accepted after iteration seven. Four rejected proposals had equal or better replay utility, but failed the zero-new-correctness-regression requirement.

The replay rule is doing what was configured. However, repeated evaluations demonstrate noise:

- The unchanged seed changed correctness on **11/200** queries between v3 and v4.
- Within v4, **8 of 77 repeatedly evaluated prompt-pair/query groups** had varying scores. This is a selected subset, not an estimate of the overall noise rate.
- Report 33443 vetoed proposals 9, 10, and 15. The unchanged seed was correct twice and missed twice on this query; unchanged C3 was correct twice and missed once.

One fresh parent-success/child-failure pair therefore does not always identify a persistent prompt regression. Conversely, the rejected candidates were not fully validated, so we cannot claim replay discarded better prompts.

Replay sampled 16 earlier cases, with a small pool of early fixes recurring. It does not guarantee preservation of all historical fixes. It also compares against the currently selected parent; if that parent already fails an earlier fixed case, continued failure is not a new regression. The three accepted candidates each broke one case in their main minibatch; zero new regressions applied only to the separate replay sample.

There is another learning limitation: saved replay veto reasons and proposal history are not supplied to the next reflection call. Reflection sees the selected parent's current minibatch, not a cumulative record of why previous hypotheses were rejected. Repeated proposals about tolerating sample sizes and research lineage can recur without seeing the earlier veto evidence.

Keep replay. Before changing its threshold, repeat the recurrent veto cases with frozen prompts to distinguish stable losses from variable outcomes.

## 9. The dataset creates specific incentives and limits generalization claims

The cohort deliberately includes all 275 failures from the balanced 2,000-study sweep plus 725 successes. Training has 220 previous failures and validation 55. It is a failure-enriched development mixture, not an estimate of natural deployment prevalence. An observed 74–79% score here cannot be directly compared with the earlier easier run's approximately 94.5%.

Existing-study queries come from multi-publication studies and use the latest publication; new-study queries come from singletons. This favors protocol-to-results, follow-up, and reporting-variation challenges, which plausibly contributes to the repeated research-lineage proposals. It does not represent every way a future incoming publication can be new or already represented.

Metadata is uneven:

- 523/4,564 publications have a null or empty abstract; this count excludes placeholders such as “No abstract available.”
- 67/800 training and 19/200 validation queries have a null or empty abstract.
- Validation new-study abstracts have median length 507.5 characters, versus 1,699 for existing-study queries, counting missing as zero.
- Schizophrenia is a recorded category on 581/800 training and 151/200 validation studies. Many distinct studies therefore share disease, intervention, and outcome terminology.

Sparse metadata is a real limitation but does not explain all failures: only five of C3's 47 failing queries have a null/empty abstract. More detailed extraction and verified links matter even when abstracts exist.

Reference study IDs provide operational labels. They do not independently certify that every source grouping is clinically correct. Three earlier questionable links remain unadjudicated. The corpus also has twelve normalized titles shared across nominal studies; these include generic titles and legitimate distinct registrations, so this is a review flag, not proof of duplicates or label errors. For example, two records titled “A clinical trial of weight reduction in schizophrenia” carry different NCT identifiers in their author fields.

Train and validation queries are study-disjoint, but both search the same 2,000-study, 4,564-publication corpus. This is useful for holding retrieval difficulty constant; it means validation is not an entirely unseen metadata corpus. The 100-study MVP has only twenty new-study queries and has already informed development, so it is a limited internal check. The Cochrane MeSH corpus should remain reserved for the later generalization assessment.

## 10. More search routes do not necessarily mean independent evidence

The current index has a general vector plus four aspect vectors per publication. For Alessandro, each aspect embeds the same title and abstract with a different fixed prefix; it is not an extracted population/intervention/condition/outcome representation.

Across existing-study queries, the average top-five study-set Jaccard overlap between general semantic and each aspect route is about **0.601 in training and 0.617 in validation**. The routes are neither identical nor independent. Multiple routes can recover different targets, but several agreeing similarity searches are still retrieval evidence, not proof of trial identity.

The current corpus is only 2,000 studies. A larger corpus introduces more potential distractors and changes rank competition; this run cannot quantify how much the later 32,403-study corpus will affect recall. Measure rank/recall and matching separately at the intended scale rather than assuming the present retrieval audit transfers.

## 11. Iteration count, model choice, and observability

The run stopped at **25 proposals**, after **2,752 of 8,000 metric calls**. It did not exhaust the metric budget. Thirteen proposals changed the manager and twelve the comparison prompt. Parent selection revisited C0 nine times, C1 five, C2 four, and C3 seven: this was branching search, not 25 cumulative improvements of one prompt.

Only one comparison revision survived to full validation. More proposals could explore more alternatives, but they would still face the same feedback, tool limitations, and replay variability. A longer run is not the first corrective experiment.

The task and reflection use the same Gemma model. Shared reasoning errors and the long reflection context are plausible limitations, but this audit contains no alternative-reflector experiment and cannot attribute the plateau to model capacity. Temperature zero also did not make the observed system perfectly repeatable.

The optimizer saves scores, diagnoses, usage, and bounded training feedback, but not the complete per-evaluation provenance returned by the matcher. Validation records lack full raw comparison evidence. This limits retrospective adjudication: the exact erroneous inference is not always recoverable from the persisted optimizer artifacts. Future diagnostic runs should retain full traces separately from reflection inputs; storing validation traces does not mean feeding them into optimization. Broader runtime-code hashes and a secret-free resolved configuration would also improve reproducibility beyond the five optimizer files currently hashed.

## 12. Recommended next experiments, in order

| Priority | Experiment | What it resolves | Success criteria |
|---|---|---|---|
| 1 | Repair and test author-field identifier normalization, with frozen prompts and unchanged route choice | A demonstrated data/tool gap | Exact-ID reachability improves; paired end-to-end utility and false matches reported separately |
| 2 | Repeat a small training-only stress panel, including recurrent vetoes and stable successes, 3–5 times per frozen prompt | Stable regression versus model variability | Per-study correctness frequency and utility variance; no treating repeated calls as independent studies |
| 3 | Preserve structured comparison dimensions and representative source evidence in reflection; retain full diagnostic traces outside reflection | Whether decisive evidence is lost in compaction | Evidence-retention audit passes before comparing optimization outcomes |
| 4 | Evaluate comparison prompts on identical manager-supplied candidate sets, including hard negatives and genuine follow-ups | Intrinsic verifier quality | Fewer unsupported positive identity decisions without merely rejecting all matches; then verify end-to-end |
| 5 | Run a controlled continuation from the strongest development manager, keeping the partner fixed for attribution, then resume alternating optimization | Whether comparison optimization adds value beyond manager C8 | Paired utility, accuracy, false matches, wrong assignments, misses, and comparison-cohort recovery on independent Alessandro evaluation |
| 6 | Test smaller, component-relevant reflection batches while keeping success controls and replay | Signal density versus very long context | More distinct, evidence-grounded hypotheses and reliable gains, not just higher acceptance count |
| 7 | Increase proposal count only after the preceding bottlenecks are addressed | Whether additional search over prompts pays off | Learning curve plus cost/latency, with a prespecified independent final comparison |

For the comparison benchmark, use training cases only to build optimization feedback. Validation case reviews can diagnose the system, but feeding their facts into prompt generation would turn them into training material. Keep uncertain labels marked for adjudication; do not silently flip reference IDs to agree with the model.

Keep the current utility weights, replay, and autonomous search order. Do not add the deferred aggregate failure summary as part of this analysis. Do not add a search subagent yet: first establish whether a decomposition would improve coverage over the existing manager, because an extra subagent would inherit the same fixed queries and identifier gap.

## Evidence and reproducibility

- [Detailed v4 results and all proposal decisions](alessandro_dual_replay_v4_analysis.md)
- [v3 results and transfer check](alessandro_hard_gepa_v3_analysis.md)
- [Hard-cohort construction and historical cache correction](alessandro_hard_gepa.md)
- [Earlier disclosure and reference-link review](alessandro_disclosure_review.md)
- [Machine-readable audit measurements](gepa_optimization_bottleneck_audit_2026-10-08.json)
- [Per-case v4 evaluations](../.cache/study_matcher/prompt_optimization/runs/alessandro-hard-mix-1k-dual-replay-v4/metric_evaluations.jsonl)
- [Saved proposals and exact reflection inputs](../.cache/study_matcher/prompt_optimization/runs/alessandro-hard-mix-1k-dual-replay-v4/proposals)
- [Feedback construction](../src/study_matcher/optimization_feedback.py), [proposal/replay logic](../src/study_matcher/optimization_strategy.py), [evaluator persistence](../src/study_matcher/prompt_optimization.py)
- [Agent tools](../src/study_matcher/agent.py), [profile normalization](../src/study_matcher/dataset.py), [identifier retrieval](../src/study_matcher/retrieval.py), [aspect embeddings](../src/study_matcher/aspects.py)

The accompanying JSON records offline measurements, not a new live matcher evaluation. The identifier counterfactual tests target reachability only. Prior bootstrap numbers are descriptive selected-validation comparisons, not confirmatory tests of future performance.
