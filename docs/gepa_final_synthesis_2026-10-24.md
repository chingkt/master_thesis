# GEPA experiment closeout: results, mechanisms and limits

24 October 2026. Prompt optimization is concluded by project decision. This report synthesizes the completed experiments and audits saved prompts, tool contracts, analyst/reflection exchanges and task outputs. It does not launch another optimization, change labels, rewrite historical scores or propose extending the paid budget.

## 1. Conclusion

**GEPA produced targeted repairs and some improvements on the cases used to select prompts, but did not establish a reliable improvement in overall study matching on the broader historical evaluation.** The result is not “nothing improved.” Improvements in output reliability, selected comparison failures and analyst operation were real observations. The limitation is that they did not consistently yield a better complete system under the established utility objective.

The most strongly supported explanation is a combination of:

1. **A difficult identity decision, rather than a missing generic instruction.** Many companion reports differ in participant counts, outcomes, dates or descriptions of treatment arms. Separate trials can share those same features. Prompt changes repeatedly moved the decision toward either accepting compatible reports or rejecting discrepancies; this repaired one error type while creating the other.
2. **Evidence interpretation and evidence availability.** A model can read all available abstracts yet confuse an outcome with an intervention, transfer an identifier from one publication to another, or reject a plausible match because the link is not explicit. Other packets really lack enough information, or raise questions about the source grouping. Prompt wording cannot supply missing evidence or adjudicate an ambiguous label.
3. **Component improvements that do not compose reliably.** A verifier receives candidates chosen by the main agent. A better result on a supplied pair cannot recover a target that was never retrieved or verified. Conversely, a more permissive verifier can change the main agent's subsequent search and stopping behavior and increase final false matches.
4. **Limited and noisy optimization feedback.** Failure enrichment helped expose the right difficulties, but local minibatches, bounded evidence excerpts, a small number of deeply analyzed cases and variable task executions limited the reliability of a proposed general rule. Replay reduced some regressions, but was stricter than the aggregate utility objective and could also react to variable outputs.
5. **Better optimizer operation is not the same as a better task model.** Analyst repairs, explicit reasoning and paid models improved aspects of the optimization interface and the quality of some explanations. The model executing the matching task remained Gemma. Later failure-free interfaces still did not produce a dependable prompt advantage.

No experiment isolates all five explanations. The evidence supports this combined account, not a claim that one factor explains a known percentage of the performance ceiling.

### The decisive complete-matcher results

| Frozen change on the same 2,000 historical queries | Accuracy | Paired accuracy difference, 95% interval | Utility | Paired utility difference, 95% interval |
|---|---:|---:|---:|---:|
| Original architecture: original prompt pair → optimized main-agent C4 + comparison C1 | 86.35% → 86.50% | +0.15 pp, approximately [−0.8, +1.1] | 0.8165 → 0.8210 | +0.0045 [−0.009, +0.018] |
| Binary architecture: fixed main-agent seed, comparison seed → comparison v3 C3 | 85.10% → 85.60% | +0.50 pp [−0.6, +1.6] | 0.817 → 0.797 | **−0.020 [−0.037, −0.0035]** |

The original pair had **51 fixes and 48 regressions**; binary C3 had **70 fixes and 60 regressions**. Binary accuracy rose slightly while utility fell because false matches, wrong assignments and execution failures are more costly than missed matches. Its utility interval is entirely negative in this exploratory development comparison. It would be inaccurate to describe both architectures simply as small positive improvements.

These are matched comparisons within each architecture, not a controlled comparison of architectures. The historical sweep includes development/optimization exposure and is not an independent generalization test. Sources: [original frozen-pair evaluation](frozen_pair_historical_evaluation_2026-10-19.md), [binary full-matcher evaluation](pairwise_c3_full_matcher_results_2026-10-21.md), [utility intervals](full_matcher_utility_intervals_2026-10-21.json).

## 2. What was actually optimized and measured

There were three different model roles:

- **Task model:** executes the main agent or comparison task. Its output is scored.
- **Reflector:** writes a proposed replacement prompt using training feedback. Reflection was present from the early GEPA experiments; it was not first added with the separate analyst.
- **Optional analyst:** investigates saved training evidence and supplies supported findings to the reflector. It does not make the deployment decision and does not itself update model weights.

GEPA maintained and selected prompt candidates. In the implemented loop, it selected a parent, evaluated a training minibatch, requested a revision, checked the proposal, evaluated it against the parent on the same minibatch, optionally applied replay, and evaluated admitted candidates on the selection-validation set. A later proposal could branch from an earlier parent. This was not a sequence in which every iteration permanently incorporated every preceding fix.

“Accepted” means admitted for further evaluation; it does not mean best. A candidate could pass minibatch/replay and perform worse on validation. A selected seed means the search did not find a better observed candidate under its budget and gates, not that the seed is optimal.

Most substantial runs used **800 training / 200 selection-validation cases**, **32-case minibatches**, later **32-case replay**, and a **50-iteration ceiling**. Earlier exceptions included 25-proposal runs and main-agent v6/v7 experiments with eight-case minibatches; v8 used 100 proposals. The paid pilots used **200 training / the same 200 validation cases**, ten iterations and a 4,000 metric-call ceiling. They were smaller searches, not equal-scale replacements for the 800-case runs.

The main-agent and binary objectives were +1 for a valid correct decision, 0 for a missed existing match, and −1 for a false match/wrong assignment/invalid output/execution failure. Thus:

`mean utility = (correct decisions − penalized errors) / cases`

The older multi-candidate comparison contract additionally penalized explicitly marking the reference candidate contradictory. Its utility is not numerically interchangeable with binary utility. Valid decision accuracy also differs from identity-choice accuracy: a correct ID/yes-no decision with invalid citations is not a valid correct answer.

GEPA metric-call accounting, saved task evaluations, model attempts, analyst calls and reflector calls are different counts. Retry attempts and replay can consume work without producing another prompt candidate. Reported reasoning tokens are included in output-token totals, not added a second time.

Sources: [feedback flow](gepa_feedback_flow.md), [comparison workflow](comparison_only_gepa.md), [binary scoring](../src/study_matcher/pairwise_optimization.py), [main-agent objective](../src/study_matcher/optimization_feedback.py).

## 3. Dataset evolution and the meaning of the scores

The normalized Alessandro snapshot contained **20,290 studies and 28,055 publications**, including 3,253 multi-publication studies and 17,037 singletons. The raw source contained 20,848 studies. Normalization excluded 558 studies affected by report IDs shared across source groups. These counts describe that experimental snapshot, not the number of PDFs or a later raw export.

The benchmark masks a publication's membership. A study with other visible publications can be an existing-study case; a singleton supplies a new-study case. Reference labels are source associations. They are operational labels, not expert adjudications that the visible evidence proves the association.

| Dataset stage | Construction and consequence |
|---|---|
| Early Cochrane experiments | Occurred before the development/generalization distinction was clarified. Do not retrospectively call all Cochrane data untouched. |
| First Alessandro 1,000 | 800/200 split; easy retrieval environment. All 100 existing-study validation targets ranked within four on the audit, 96 at rank one. |
| Alessandro 2,000 sweep | Balanced 1,000 existing/1,000 new; seed 1,725 correct and 275 failures. Excluded the original 1,000 cohort and MVP. |
| Hard 1,000 | All 275 sweep failures + 725 successes; training 220/580, validation 55/145. Searches retained the 2,000-study, 4,564-publication sweep corpus. |
| Original standalone comparison 1,000 | Five-candidate packets, with reference candidates inserted where required and retrieved distractors. Excluded 76 comparison-failure studies and their evidence; retained 199 historical full-matcher failures + 801 successes. A full-matcher failure need not be a comparison failure on a supplied packet. |
| Reconstructed binary v2 | One supplied candidate per packet; comparison-primary failures were reserved. This removed many end-to-end difficulties and produced a 95.5% valid seed score. |
| Binary all-failures v3 | **166 actual failed verifier packets + 834 successful controls**. Preserved actual call evidence rather than inserting a target. Training: 112 false-no + 21 false-yes histories + 667 controls; validation: 28 + 5 + 167. |
| Paid pilot | 200 selected from the 800 training cases, preserving historical outcome proportions: **28 missed matches + 5 false supports + 167 controls**. Same 200 validation packets as binary v3. |

All balanced/enriched scores concern their constructed mixtures, not Alessandro's natural prevalence. “1,000 samples” refers to query tasks, not the size of the retrieval corpus or the number of independent clinical populations.

The 76-study archive was reserved from the original component optimization, but was a previously inspected, failure-selected benchmark. Later inclusion of the comparison failures in development removed any independent-test status for overlapping examples. Source-ID-disjoint splits also do not guarantee clinical-study disjointness when aliases, pooled reports or duplicate source groups exist; candidate evidence can overlap even when query study IDs differ.

Alessandro remained the development source. The planned later Cochrane MeSH generalization evaluation concerns 32,403 studies; prior Cochrane exposure must be disclosed or excluded from a final untouched subset. No result below establishes Cochrane generalization.

Sources: [early chronology and corpus counts](gepa_and_statistics_chronological_summary_2026-10-11.md), [comparison construction](comparison_subagent_weekly_progress_2026-10-16.md), [reconstructed v2](pairwise_gepa_reconstructed_v2_results_2026-10-20.md), [all-failures construction](pairwise_gepa_all_failures_v3_2026-10-20.md), [pilot selection](gepa_four_arm_pilot_preparation_2026-10-21.md). The pilot preparation document's initial $20/model plan was superseded; use the later results for actual models and $10 spending limit.

## 4. Chronological experiment record

### Early exploration through 12 October: end-to-end and main-agent optimization

| Experiment/change | Observed result | What it establishes |
|---|---|---|
| Early Cochrane combined-version check | 80/100 → 93/100; 12 recovered failures were execution-related | A combined prompt/runtime improvement on reused cases, not an isolated GEPA effect. |
| Two early balanced Cochrane GEPA checks | Seeds retained at 197/200 and 198/200 | Little observed headroom in those checks; not Alessandro results. |
| Initial Alessandro 1,000 GEPA | Seed 95.5% accuracy, **0.945 utility**; stopped for failure mining | Easy retrieval and many successes limited the learning signal. No completed winner. |
| Hard-mix v1 | Completed, but train/validation cache identifiers collided | **Candidate validation results invalidated.** The subsequent corrected v2 attempt was incomplete. Neither supplies a valid efficacy result. |
| Evidence-rich main-agent v3; replay off | C8: 74.0% → 78.5%, utility .600 → .680; 12 fixes/3 regressions | Selection-set gain. Separate MVP: 90% → 91%, 2 fixes/1 regression, interval [−2,+4] pp; tokens +49%. |
| Alternating main/comparison v4; replay 16 | 74.5% → 76.5%, utility .615 → .620; 10 fixes/6 regressions | All six regressions were false matches. Restarted from seeds, not C8, so not a continuation or isolated test of alternating optimization. |
| Identifier/tool/evidence repairs | Author-field ID extraction improved exact-ID target reachability 15→63/400 train, 6→15/100 validation | A concrete data/tool defect, not something a prompt could repair. |
| Repeated 20-study stress panel | Original IDs + subagent 28/60; repaired IDs + subagent 47/60; repaired IDs + main-only 42/60 | Identifier repair helped this selected panel. Main-only was faster but less accurate than repaired dual-agent. Repeats were grouped by study. |
| Main-only v6 + analyst; minibatch 8 | 80.0% → 81.5%, .720 → .740; analyst complete 47/88 | Modest uncertain gain; winning proposal's analyst unavailable. Fourteen writer proposals lost to `preserve` format handling. |
| v7 analyst off/on; repaired interface | Off 81.0%→82.5%; on 80.0%→80.0%; analyst complete 89/92 | No demonstrated analyst advantage. Same seed flipped correctness on ten studies between runs. |
| v8 evidence safeguards, minibatch/replay 32, 100 proposals | C5: 82.0%→83.0%, .740→.765; 5 fixes/3 regressions; 92/100 analyst reports complete | 38 minibatch winners, 32 replay vetoes, six admitted candidates. No reliable gain; all three validation regressions were new-study false matches. |

v7 also exposed an actual analyst attribution error: privileged reference membership was confused with what the main agent had seen. The subsequent permissive candidate increased false matches. v8 introduced evidence scopes and visibility checks, better successful-control evidence, cosmetic/duplicate prompt rejection and stronger replay selection. These were meaningful engineering corrections; they did not turn the result into a reliable accuracy gain.

The 100-proposal v8 run is important when interpreting the final ten-iteration paid pilots: lack of progress was not observed only in short searches. Conversely, it does not prove that a longer paid search would also fail.

Sources: [chronological details](gepa_and_statistics_chronological_summary_2026-10-11.md), [v3](alessandro_hard_gepa_v3_analysis.md), [v4](alessandro_dual_replay_v4_analysis.md), [tool repair panel](manager_only_development_2026-10-09.md), [v7](alessandro_analyst_on_off_v7_analysis.md), [v8 changes](gepa_v8_improvements.md).

### 12–19 October: isolate and optimize the original comparison subagent

| Experiment/change | Result |
|---|---|
| Standalone v2 analyst off/on | Off seed retained at 83%; on 81%→83%, utility selected .685. Only 24/50 analyst reports completed and one actionable finding; the winning analysis had none. |
| Analyst hardening | Added exact schemas, citation ownership diagnostics, paginated complete reads, one assessment per case plus one recommendation, read/error recovery and successful controls. On the same six saved cases, 3→1 calls and 70,957→22,119 tokens. |
| Reasoning probe | Default/none returned zero reported reasoning; low/medium/high returned nonzero reasoning. One synthetic request per setting does not establish a monotonic quality ranking. |
| v3 high analyst reasoning | 50/50 reports complete, 47 actionable; **27 minibatch improvements, all rejected by replay**. Seed retained at 78.5%, utility .600. |
| Controlled reflector default/high check | Three saved training inputs; 48 task events per setting. Valid correct 35→36, but utility .5625→.5000. High used 9,712 versus 2,178 output tokens. No demonstrated high-effort superiority. |
| v4 both roles high | Comparison C1: **79%→84% valid accuracy**, .600→.725 utility; exact ID/null selection only **85.5%→86.5%**. |
| Reserved 76-study check, three repeats | **59/228→77/228 valid**, 25.9%→33.8%; utility −.4693→−.3114. Study-level accuracy delta +7.89 pp, interval [+0.88,+15.35]; utility +.1579, interval [+.0175,+.3070]. |
| Freeze comparison C1; optimize main agent | Main C4: 82%→86%, .800→.830; 8 fixes/0 lost successes on 200 selection cases. Two already-wrong cases became more costly wrong assignments. |
| Full original pair on 2,000 | 86.35%→86.50%; 51 fixes/48 regressions; no reliable overall advantage. Tokens +24.2%, mean latency +4.24 seconds. |

Sixteen of the original comparison C1's 19 validation fixes were previously invalid outputs or execution failures. Its target-present recall fell 82%→81%, whereas no-match specificity rose 76%→87%. This was primarily usable-output/no-match improvement, not evidence of broadly stronger recovery of true study identity.

The reserved benchmark is a positive result that must not be omitted. It also remained difficult: 63 of 76 packets had no matching candidate, 13 had one, and C1's no-match specificity was only 31.2%. An always-null selection would match 63/76 source labels, although that simple selection baseline is not a substitute for a valid evidence-bearing output. The benchmark measured failure-selected historical inputs, not population performance. The three repeats give 228 observations per prompt, **76 study units**, not 228 independent studies.

Sources: [weekly comparison chronology](comparison_subagent_weekly_progress_2026-10-16.md), [reasoning comparison](comparison_reflection_reasoning_check.md), [v4 results](comparison_gepa_v4_results_2026-10-15.md), [reserved benchmark results](../.cache/study_matcher/comparison_optimization/evaluations/reserved76-seed-c1-20261016T111939764957Z/summary.json), [main C4](main_agent_gepa_frozen_c1_results_2026-10-19.md), [full-pair evaluation](frozen_pair_historical_evaluation_2026-10-19.md).

### 19–21 October: binary comparison and historical failure packets

The subagent was simplified from a five-candidate ranking/dimension task to one incoming publication plus one candidate study, returning `same_study`, uncertainty, evidence and citations. Seeds, runtime tool, evaluator, analyst and reflector were adapted to this contract. It reduced per-packet output complexity; the main agent could still need several calls.

| Experiment | Result and limitation |
|---|---|
| Binary 100-study MVP | 83% versus original 87% and frozen original pair 89%; all 17 errors were missed existing studies, with zero execution failures. More reliable/simple output did not ensure better identity recall. |
| Binary seed full sweep | Historical sweep 84.2%; this used a different implementation/main seed from older evaluations. Not a controlled architecture verdict. |
| Reconstructed v2 component | Seed 95.5%→96.0%, .945→.955; identity-choice accuracy stayed 96%. Net gain was one valid answer; comparison failures had been reserved rather than included. |
| Rebuild with all 166 failed calls + 834 controls | Genuine historical failed comparison inputs now present in train/validation; former reservations became development data. |
| All-failures v3 | C3: **85.5%→89.0%**, .825→.850; 12 fixes/5 regressions, accuracy interval [−0.5,+7.5] pp. Mined validation failures 9/33→19/33; controls 162/167→159/167. |
| Fixed-main full-matcher seed versus C3 | **85.1%→85.6%, utility .817→.797**. Target recall improved, but false matches/wrong assignments increased. |
| Freeze binary C3; optimize main | Seed retained at 88.5%, utility .830. Three admitted challengers scored 86.5%, 88.0%, 86.0%, all lower utility. Thirteen reflection timeouts reduced effective search. |

There were intermediate dataset preparations, not additional completed optimization successes. The inherited binary v1 cohort had 857 observed packets and 143 reconstructed fallbacks, with poor coverage of false-positive pairs. Reconstructed v2 then excluded the union of current and earlier reserved comparison sources (212 studies), kept 141 eligible full-matcher failures plus 859 successes, and explicitly included eleven wrong-positive calls as hard negatives. Those eleven were already among the 141, not extra studies. Only the later all-failures v3 directly trained on all 166 comparison-primary failures. This sequence explains both the initially easy binary score and why the later score was lower without implying a model regression.

Binary C3 made report-variation rules permissive. It told the task to prioritize clinical pillars and explain sample-size/metadata differences as subsets or reporting scope. The change recovered true source matches, but could substitute a plausible explanation for affirmative identity evidence. In the full matcher, existing-study accuracy increased **73.6%→78.3%**, while new-study accuracy decreased **96.6%→92.9%**. False matches rose **32→61**, wrong assignments **30→43** and execution failures **6→14**.

The full-matcher decomposition is exact: mined failure queries gained **35** correct decisions, the other 834 optimization controls lost **17**, and the remaining 1,000 sweep queries lost **8**, giving **+10 overall**. This explains why successful failure repair did not become a useful broad gain.

Sources: [binary MVP](pairwise_mvp100_results_2026-10-19.md), [binary sweep](pairwise_sweep2000_results_2026-10-19.md), [reconstruction procedure](pairwise_gepa_reconstructed_cohort_2026-10-19.md), [reconstructed v2](pairwise_gepa_reconstructed_v2_results_2026-10-20.md), [all-failures v3](pairwise_gepa_all_failures_v3_results_2026-10-20.md), [C3 full matcher](pairwise_c3_full_matcher_results_2026-10-21.md), [main-agent run](manager_pairwise_c3_gepa_results_2026-10-21.md).

### 21–24 October: full-text check and paid optimizer roles

Local PDFs were mapped and verified. In the paired 100-study full-text availability check, accuracy was **84%→83%**, utility **.750→.750**. The agent made 49 PDF calls across 13 queries; 29 returned evidence. Only two queries passed nonempty snippets to the verifier. In seven of nine queries with successful extraction, every successful PDF read occurred after the last verification. This tested availability and actual sequencing, not the value of always providing useful full text.

An original full-text GEPA run was started, but there is no completed optimization summary in its saved directory. The binary full-text continuation has no completed run in the audited inventory. These are not completed negative efficacy experiments. Full text was then deferred, and the paid pilot used fixed packets with full text disabled.

The paid experiment separated analyst and reflector models, while **the task model remained `google/gemma-4-26B-A4B-it`**. A small GPT-6.1 Sol interface check preceded the GPT-6 Luna and GPT-6 Sol pilots. High effort was used for the optimizer roles; there was no full low/medium/high paid-model factorial experiment.

| Model experiment | A: Gemma/Gemma | B: paid/Gemma | C: Gemma/paid | D: paid/paid |
|---|---|---|---|---|
| Luna, initial interface | 86.5→89.0%; .840→.865 | 85→85%; .825→.825 | 84.5→88%; .810→.840 | 84.5→88.5%; .810→.840 |
| Luna, repaired C/D rerun | Not rerun in this batch | Not rerun in this batch | 86→87.5%; .830→.835 | 85→88.5%; .820→.850 |
| Sol, repaired interface | 86→87%; .840→.845 | Incomplete after eight proposals; seed 86%/.830 best so far | 85→86%; .820→.835 | 85.5→85.5%; .830→.830, seed retained |

Entries are valid accuracy and utility, seed→selected, on the same 200 selection-validation packets. Rows are distinct stochastic optimization runs. The earlier Luna A is not a controlled baseline for the repaired C/D rerun. Sol B cannot be treated as a completed equal-budget arm.

Luna reflection sometimes pasted JSON Schema into task prompts; Gemma copied schema annotations into answers, exhausting retries. C had 36 and D 117 such execution-failure records before repair. Offline replay recovered valid answers for 31 C records and all 117 D records, without inventing decisions or citations. The repaired reruns had one remaining execution failure each. **Their selected accuracies nevertheless did not rise**: C 88→87.5%; D stayed 88.5%. Those before/after scores do not isolate the repair effect because generation and task executions changed, but they do show that removing the failure clusters did not automatically yield higher selected accuracy.

All four Sol arms, including partial B, had **zero execution-failure records**. A and C improved only one percentage point each, with intervals [−1.5,+4.0] and [−3,+5] pp. D retained its seed. These pilots provide no demonstrated paid-model optimization advantage, while not proving that model capacity can never help.

Accounted paid spend across checks and runs was **$7.6861224**, including **$6.672262** for the Sol batch. The shared $10 application limit was preserved. B stopped before its next conservative reservation could fit its arm allowance; the ceiling was not raised. Cost/quality conclusions concern these recorded workloads, not a model price forecast.

Sources: [full-text pilot](alessandro_fulltext_pilot_results_2026-10-22.md), [OpenAI interface check](openai_optimizer_interface_check_2026-10-23.md), [Luna factorial](luna_four_arm_pilot_results_2026-10-23.md), [output repair](luna_structured_output_fix_2026-10-23.md), [repaired C/D](luna_cd_repaired_rerun_2026-10-23.md), [Sol results](gpt6_sol_four_arm_results_2026-10-24.md).

## 5. Mechanism audit: tools, prompts and evidence

### 5.1 Search policy was a genuine bottleneck, but cannot explain standalone comparison results

The original sweep's 275 errors received automatic primary diagnoses: **95 search orchestration, 76 comparison, 51 inspection, 25 final decision, 24 retrieval and four execution**. Those are precedence-based diagnoses, not manually established causes or disjoint independently recoverable gains.

Of 95 orchestration diagnoses, 79 had an audited reachable route that was not called. Earlier disclosure review found 39 of 40 cases reachable through an uncalled route. In dual-prompt v4, 46 of 47 remaining errors stayed within rank five; only one query in the entire 200-case challenger evaluation used a later page. No query reached the configured 24-step cap. Thus some search failures were observed early stopping/route choices, not forced termination by the step limit.

The current tools distinguish semantic, lexical, identifier and aspect-specific retrieval. Their descriptions warn that similarity is not identity, explain pagination and make the query publication's stored representation the search source. The `rationale` is an audit explanation, not an executable custom search query. This is appropriate for stored-embedding semantic search. It also means instructions such as “search this newly extracted identifier” cannot change exact-ID lookup unless the normalized query/index contains that identifier. The author-field ID repair addressed the latter in code.

There is no retained semantic-first mandate. Identifier-first can be sensible when a unique identifier is available; lexical-first can also be reasonable. The problem demonstrated by traces was failure to expand a fruitless search when alternatives were available, **not proof that a particular fixed ordering is universally best**.

`check_evidence_coverage` reports attempted routes, depth and inspection/comparison gaps; it adds no clinical evidence and does not prohibit a final decision. Its presence cannot guarantee exhaustive coverage. A top-k oracle union measures target availability across routes, not the accuracy an autonomous agent can achieve.

The binary component pilots have **no search tools at all**. Their residual errors cannot be attributed to the main agent choosing the wrong tool. The original architecture has an orchestration bottleneck; the fixed-input binary task independently has an identity-reasoning/evidence bottleneck. Both can be true.

Source: [historical retrieval and behavior audit](gepa_optimization_bottleneck_audit_2026-10-08.md); current contracts in [agent.py](../src/study_matcher/agent.py), especially `search_*`, `get_candidate_study`, `check_evidence_coverage` and `verify_candidate_study`.

### 5.2 Candidate inspection returns available evidence, not an omniscient clinical record

The current `get_candidate_study` contract returns the study profile and **all available linked publications**, without a publication top-k cap, excluding the masked incoming publication. It exposes names, identifiers, study characteristics and available publication titles, abstracts, authors and dates. Candidate comparison loads the same underlying evidence. Therefore merely adding another inspection call need not supply anything new.

The closeout audit checked all **4,570 saved Sol task executions** across A/B/C/D: none recorded comparison-input compaction. Thus shortened task input is not an evidenced explanation for that batch. This differs from the reflector's deliberately abbreviated feedback, quantified below.

This does not imply that every field is populated, correct or sufficient. Source summaries can be inconsistent with abstracts. Missing abstracts include nonempty placeholders such as “No abstract available.” Study groups can contain mixed or pooled material. Runtime context compaction can shorten tool results after a context threshold, so a complete tool response in the trace is not a guarantee every later model step still sees it unabridged. No new frequency estimate of runtime compaction was made here; it is a capability limit, not an established dominant cause.

The original comparison tool now passes the main agent's identity question; earlier omission was repaired. The binary verifier deliberately uses a fixed neutral identity question and treats the caller's rationale as audit-only. It receives one candidate plus relevant collected excerpts, not the main agent's entire search history or other candidates. This promotes a reusable fixed-input test but makes it unable to resolve competition between two near-identical study records itself.

### 5.3 The recurring difficulty is report variation versus genuinely different studies

The seed already says that missing information is unknown, that reporting differences may reflect subsets/follow-ups, and that a possible explanation is not proof of identity. GEPA repeatedly rewrote how strongly to apply these qualifications.

The original comparison C1 added a conflict veto. An erroneous `conflict` assessment could now disqualify a true match. Main-agent C4 partly compensated by accepting matches despite comparison nulls when clinical features aligned. In the full-pair sweep, target-marked-contradictory diagnoses increased **8→51**, while overrides of contradictions increased **1→11**. This is consistent with interacting strict/permissive components, although changing both prompts together prevents isolated attribution.

Binary C3 shifted the opposite way: discrepancies became report-scope explanations unless they contradicted a clinical pillar. In its full-matcher comparison, target-marked-contradictory diagnoses fell **128→64**, but comparison false support rose **25→58**. Those observed shifts support a recall/precision tradeoff rather than uniform learning of identity.

A coherent reasoning rule needs both parts:

> A discrepancy can have a plausible explanation without proving a match. A discrepancy can also be unresolved without proving two distinct studies.

The implementation asks for a binary deployment decision despite that middle ground. A source-positive but poorly documented pair is scored as a missed match when the model sensibly says evidence is insufficient. The uncertainty flag has no gold label and no independent score. Changing a definite no into an uncertain no does not improve binary utility; some proposals nevertheless focused on that distinction.

This is not a scoring implementation bug. It is a mismatch between **predicting source membership** and **establishing identity from the supplied evidence** on some difficult cases. A useful discussion must report both, rather than rewarding unsupported confidence or treating every abstention as bad reasoning.

### 5.4 Fresh saved-case audit: concrete residual mechanisms

The final Sol arms used identical seed/packet hashes. Across their four seed validation passes, **166/200 cases were correct in all four, 24 wrong in all four, and ten changed correctness**. Across the selected prompts of completed A/C/D, **19 cases remained wrong in all three**: 17 source-positive and two source-negative. Fifteen were historical failures; four were historical successful controls. These are descriptive overlap counts, not proof of an irreducible ceiling.

The following examples were checked against saved full packets and selected outputs. They are evidence audits, not new clinical adjudications. Report IDs identify examples, not prompt instructions.

| Report | What the packet/output shows | Supported diagnosis and limit |
|---|---|---|
| **35706**, probiotic/yeast-antibody report | The incoming report measures yeast antibodies after probiotic treatment. Sol-C's selected prompt output calls yeast versus bacterial/gliadin/casein targets a different intervention. The candidate also describes probiotic treatment and related reports. | **Outcome/intervention confusion.** The text does not say yeast antibodies were the administered treatment. This is an actual reading error; it does not independently prove every aspect of the source association. |
| **32229**, ITAREPS | The output claims both incoming and candidate explicitly give NCT00712660. The full incoming abstract has no such ID; it is in candidate evidence. It also describes an 18-month open-label trial, while candidate material describes a 12-month double-blind report. | **One-sided evidence promoted into a shared identifier**, plus insufficient examination of real design differences. Citation membership validation accepts the cited publications but does not check whether they entail that claim. Do not erase this as a mere formatting issue. |
| **1260**, clozapine/haloperidol | The incoming record lacks an abstract; translated title, year and lead author overlap, while coauthors differ. Selected outputs remain no/uncertain against a positive source label. | **Limited visible linkage.** It is not established that one generic prompt instruction can resolve this safely. A source-positive label is not an additional piece of task-visible evidence. |
| **28660**, JNJ pharmacokinetics | The incoming abstract pools three phase-I and two phase-II studies. The candidate represents one phase-II study. | **Membership-policy and evidence-scope ambiguity.** “Publication belongs to one study” is less straightforward for pooled analyses. No new reassignment or label correction was made. |
| **33443**, Thinking Well | Positive source label; incoming describes 31 participants with MRTP plus CBT versus usual care. Candidate report describes 101 participants receiving brief computerized training versus computer activities. Incoming explicitly mentions some participants had completed MRTP in a previous study. | **Source grouping needs domain review.** Shared researchers/intervention lineage need not mean the same randomized cohort. Calling the model's no a proven clinical mistake is unjustified from source membership alone. |
| **18969**, topiramate | Sol-C's output uses the packet note that “the incoming publication is excluded” while arguing the studies differ. That note means benchmark masking from the candidate publication list. | **Task bookkeeping interpreted as identity evidence.** This is visible in the rationale; other clinical discrepancies are also given, so the note cannot be claimed as the sole cause. |

These cases show why “the model does not know which tool to use” is insufficient. The evidence is already supplied, yet the model sometimes misattributes a fact, confuses roles, or cannot resolve a genuine uncertainty. The general seed already warns against invented evidence and automatic discrepancy vetoes. Repeating that advice does not guarantee execution of the intended reasoning.

Full packets, selected A/C/D outputs, hashes and reference status are preserved in [closeout audit JSON](gepa_closeout_audit_2026-10-24.json), `reviewed_case_evidence`. The audit does not turn these six examples into population root-cause percentages.

### 5.5 Reference-label problems are real, but are not a blanket explanation

An earlier targeted review of 21 flagged binary negatives found **three clear source-label conflicts, five likely conflicts, ten supported negatives and three unresolved pairs**. Examples included an obsolete/canonical registry alias, a publication grouped under a trial mentioned only in its conclusion, and reports apparently split across source studies. All eight clear/likely conflicts were training negatives in that reviewed reconstructed dataset. That does not establish their count in every later dataset or explain every validation error.

There are also valid hard negatives with nearly identical interventions, translated titles and outcome scales. A rule that excuses all metadata differences would harm those cases. Conversely, training against a questionable negative can teach the reflector to reject evidence that clinically supports identity. This makes evidence review and source-label scoring complementary, rather than interchangeable.

No labels were changed in these experiments. The final scores measure agreement with the frozen reference labels. The affected population, clinical grouping policy and achievable evidence-only ceiling were not comprehensively adjudicated, so no numerical “maximum possible accuracy” is justified.

Source: [21-case review](pairwise_label_review_2026-10-19.md).

## 6. Why richer analysis and stronger reflection did not solve it

### What the analyst actually knows

The analyst is not this entire chat session with unrestricted repository access. The main-agent version has a controlled training artifact catalog: observed outcomes, traces, visible evidence, reference-only audits, active prompts and tool contracts. The standalone comparison version reads only observed training packets for the exact parent prompt, including query/candidate evidence, outputs, errors, deterministic diagnostics, execution and reference sections.

For each standalone analysis it selects up to four failures and two successes, with stable rotation, and permits additional reads within limits. It keeps the latest observation per case/parent for its counts. It does not automatically combine every experiment, every candidate's failures or every prior manual report. The writer sees the parent prompt, current minibatch counts and bounded feedback plus filtered actionable findings. Previous proposal vetoes are not supplied as a complete cumulative research history.

The main-agent loop explicitly supplies route/depth diagnostics and aggregate minibatch behavior. Thus later search failures cannot simply be explained by “GEPA never received failure numbers.” The more precise limitation is whether a small, observed, scoped set of evidence supports a reusable change, and whether the writer/model can implement it without unwanted effects.

Sources: [main-agent analyst](../src/study_matcher/optimization_analysis.py), [main-agent reflection](../src/study_matcher/optimization_strategy.py), [comparison analyst](../src/study_matcher/comparison_feedback.py), [comparison reflection](../src/study_matcher/comparison_optimization.py).

### What improved, and what the checks cannot certify

The interface repairs made analysis more usable: exact error definitions, automatic short evidence, correct candidate read handles, per-request error recovery, paginated reads, evidence-coverage receipts, one assessment per case, controls and an explicit no-change option. These are model-independent improvements worth retaining.

However, “complete” means the protocol returned a report; “investigation complete” checks required reads/structure; “actionable” means the finding meets evidence-access/scope conditions. None certifies that every clinical statement is true or that a proposed rule causes improvement. Code can verify a publication was read; it cannot thereby verify that a sample-size discrepancy really is a subgroup analysis.

The Sol-D analyst provides a useful counterexample to “the analyst never reasons carefully.” Its first analysis identified an output interpreting **t(13)** as the entire trial's enrollment and contrasted it with a successful phase-aware case. Proposal 004 explicitly declined to recommend a change because the existing prompt already contained the caution and the inspected evidence did not justify a reusable threshold. That no-change was recorded as `identical_or_whitespace_only`; it is not a broken API response. Proposal 010 identified a response borrowing a candidate's sample size and PANSS outcome into a query that did not state them. These are more careful diagnoses, yet their generated instructions still failed the local task-utility test.

Therefore the chain “more careful analysis → clearer proposal → better Gemma decisions” has separate steps. Better analysis is observable in examples; a general task benefit is not established.

### Evidence remains compressed and investigation remains selective

The early dual-prompt audit found reflection requests around 93,000 input tokens on average and substantial truncation, including lost comparison dimensions. Later interfaces preserved important diagnostics and allowed complete analyst reads, but the reflector still received bounded excerpts.

Fresh audit of the completed **Sol-C** run found:

- Ten reflection requests contained **320 minibatch feedback appearances**: 283 correct, 32 missed matches and five false supports. These are appearances, not 320 unique cases.
- **157/320 candidate excerpts were truncated**, 19 query excerpts and one output excerpt were truncated.
- The analyst completed nine investigations and assessed **37 distinct training cases** in 54 case assessments; the task evaluator covered all 200 training cases.
- Reflection requests were **213,203–239,248 characters**. This is not evidence of context overflow; it is evidence of a large, selectively summarized input.

Sol-D similarly had 157/320 truncated candidate excerpts and deeply assessed 38 distinct cases. Complete analyst reads can compensate for selected cases, but not turn every abbreviated minibatch packet into a fully investigated case. There is no direct ablation proving that compression caused the final plateau.

Failures also gave a directional signal: false negatives greatly outnumbered false positives in the mined data and the observed reflection batches. It was reasonable for the optimizer to propose report-variation tolerance. The risk was learning that broadly, rather than learning evidence-specific exceptions. Two successful controls per investigation and a sampled replay set could not expose every near-identical negative that a permissive rule might break.

### More capable writers still instruct the same executor

The Sol-C/D proposals generally made more explicit distinctions between recorded errors and hypotheses, between affirmative evidence and plausible explanations, and between study identity and reporting differences. These are qualitative observations from saved text, not a blinded ranking of model quality. A/B sometimes proposed stronger blanket tolerance of discrepancies.

The task evaluator was unchanged Gemma. A better writer can make an instruction clearer but cannot directly add domain evidence, modify representations or make the executor reliably perform every requested comparison. None of these pilots tested a paid task model, fine-tuning, or a different evidence representation. The results therefore constrain **paid optimizer-role substitution**, not the value of paid models for the matching task itself.

The high-reasoning probe showed the parameter affected reported computation. It did not show that low, medium and high mapped to reliably ordered biomedical performance. The controlled reflection check had slightly more correct answers but lower utility with high effort. “More reasoning must improve the prompt” was tested as a hypothesis, not established as a rule.

## 7. Optimization gates, variability and statistical interpretation

### Replay helped prevent regressions but imposed a demanding constraint

The replay gate required no new correctness regression on its sampled controls, as well as adequate utility. That is stricter than maximizing aggregate utility: a candidate could improve total utility and still be rejected for one lost success. Under a simplified independent regression probability `q` across 32 controls, the probability of zero observed losses is `(1−q)^32`: about 52% at q=.02 and 19% at q=.05. These are illustrative probabilities, not estimates from the experiment.

The distinction matters in comparison v3: all 27 minibatch winners were rejected; 55 of 70 replay regression events were invalid outputs or execution failures. In main-only v8, replay rejected 32 of 38 minibatch winners. The gates clearly limited which prompts reached validation. That does **not** establish that rejected prompts would have been better overall; their counterfactual validation performance was not observed.

It also cannot explain every final result. Fresh Sol gate counts were:

| Arm | No strict minibatch improvement | Replay rejection | Replay admission |
|---|---:|---:|---:|
| A | 6 | 2 | 2 |
| B, partial | 4 | 2 | 2 |
| C | 8 | 1 | 1 |
| D | **10** | **0** | **0** |

Sol-D never reached replay. Nine valid revisions and one deliberate no-change failed to establish strict minibatch improvement. **The absence of D improvement cannot be blamed on replay vetoes.** Most Sol-C proposals also failed before replay. This narrows the explanation toward the proposed behavior, the fixed executor and the sampled task evidence.

### Sampling and stochasticity are material, not sufficient explanations for everything

Thirty-two-case comparisons are useful screening measurements but can be unrepresentative. Larger evaluation batches could reduce sampling variability while increasing cost; putting more cases into the same reflection input also increases reading/compression load. Evaluation batch representativeness and analyst depth are separate questions.

Repeated unchanged prompts produced different answers. In the original comparison v2 runs, the same seed differed in correctness on 20/200 cases. In final Sol seed passes, ten cases changed across four identical-packet runs. Historical v7 even selected a near-cosmetic tense edit with substantial individual decision changes. These observations limit attribution of each fix to prompt wording.

The present audit also finds stable errors: 24 final Sol seed cases were wrong in all four passes. Thus noise is not a complete explanation. It coexists with recurring reading errors, insufficient evidence and source-label ambiguity. Deterministic labels and fixed seeds do not make the remote task inference deterministic.

### Selection-validation results are not confirmatory tests

The same 200 validation cases selected winners among many candidates and across repeated development runs. A paired bootstrap interval on the selected winner describes that saved comparison but does not adjust for winner selection, repeated reuse or multiple hypotheses. A p-value above .05 does not prove zero effect; an interval excluding zero on reused selection cases does not establish external generalization.

Study pairing was appropriate: compare the same cases, count fixes/regressions and bootstrap by study. Repeated reserved-76 observations were averaged within study. It would be wrong to treat all GEPA evaluations or repeated verifier calls as independent samples. Automatic failure categories identify trace patterns; they are not causal interventions.

The original full-pair accuracy interval is compatible with small harm or benefit, but not evidence for the earlier four-point selection gain on that sweep. The binary full-matcher utility estimate suggests a harmful tradeoff on the examined development workload. The reserved benchmark supplies narrower positive evidence. These statements are consistent because they concern different distributions, metrics and system boundaries.

## 8. Explanations supported, weakened or unresolved

| Proposed explanation | Assessment |
|---|---|
| “The agent does not know which tool to use.” | Supported for some full-matcher trajectories: unused reachable routes and shallow search. Cannot explain standalone comparison failures, which have no tools. |
| “The agent cannot anticipate failure modes.” | Too broad. Seeds and revisions explicitly name many failure modes, and some failures are repaired. The demonstrated limit is reliable case-specific application and preservation of counterexamples, not total absence of awareness. |
| “The seed is already nearly perfect.” | True for early easy/reconstructed cohorts, false as a general account: later enriched seeds were around 74–86%, and difficult failures remained. |
| “The analyst lacked all useful information.” | Partly true in early lossy interfaces; later full prepared packets and exact diagnostics were available within bounds. Access was selective and excludes external evidence/history. It is false that every later diagnosis lacked the original input. |
| “The analyst is unreliable, so all later results are invalid.” | Early failures/misattributions are documented. Later protocols often completed and careful Sol diagnoses exist. Semantic correctness remains unverified; later scores are not invalid merely because analysis can be wrong. |
| “The reflector was too weak / did not reason.” | Explicit high effort and paid Luna/Sol were tested without demonstrated broad advantage. This weakens a simple writer-capacity explanation, but does not rule it out with more replication or a different executor. |
| “Strict replay blocked all progress.” | Important in some runs; disproved as the complete explanation for Sol-D and most Sol-C proposals. |
| “Structured-output bugs explain the plateau.” | They caused specific losses and distorted early paid search. After repair, Sol had zero execution failures and still small/no selected gains. Not a sufficient final explanation. |
| “The dataset labels are all wrong.” | Unsupported. Targeted review found both conflicts and supported hard negatives. Error prevalence and an evidence-only ceiling remain unmeasured. |
| “Full text would not help because prompt optimization failed.” | Unsupported. Evidence availability and prompt optimization are different interventions. The small full-text check mostly failed to feed extracted evidence back into verification. |
| “GEPA fundamentally cannot improve this task.” | Unsupported universal claim. Local/selected improvements and the reserved benchmark contradict it. Supported claim: this implemented sequence did not establish a robust overall advantage worth further optimization in this project. |

## 9. Thesis conclusions and project disposition

A defensible thesis statement is:

> Across iterative prompt-optimization experiments, richer failure feedback, regression replay, component isolation, simplified comparison outputs, explicit reasoning settings and alternative optimizer models improved the reliability and auditability of the optimization process. Selected prompts repaired targeted study-matching errors, but gains on optimization-validation data did not consistently translate into improved end-to-end utility on a broader historical evaluation. Failure analysis indicates a persistent tradeoff between tolerating report-level variation and falsely merging similar studies, compounded by limited or ambiguous evidence, imperfect reference groupings, task-model interpretation errors and stochastic evaluation. These results support a limit of prompt-only adaptation under the evaluated task, evidence and model configuration, rather than a general impossibility result for GEPA.

The contribution includes the negative result **and** the infrastructure needed to explain it: frozen datasets/prompts, actual-call packet reconstruction, provenance, valid-output and utility metrics, paired statistical comparison, scoped analyst evidence, complete usage receipts, and identification of concrete data/interface defects.

Keep selected prompts as experimental artifacts with run-qualified names and hashes. “C1,” “C3,” “C4” and “C8” alone are ambiguous. The binary C3 should be described as a recall-oriented candidate with an observed full-matcher utility cost, not a universally improved production prompt. The original C4/C1 pair has no established broad accuracy advantage and costs more computation. The final Sol experiment did not supply a superior paid-optimizer result.

Further prompt optimization is closed. Remaining thesis work is analysis and reporting: retain the fixed source-label results; disclose known data ambiguities and prior exposure; distinguish original/binary component results from complete-matcher results; and define the final frozen system before the separately planned generalization assessment. None of that requires another GEPA search. Label adjudication or a different evidence/executor design would be a new study decision, not a retrospective correction to these scores.

## 10. Reproducibility and audit boundaries

This closeout adds an offline audit and documentation only. It makes no Gemma, OpenAI, Qdrant or embedding calls and changes no runtime prompts, tool code, optimizer gates or historical result files.

- [Offline audit script](../scripts/analyze_gepa_closeout.py): enumerates run directories and summaries, counts gate outcomes, checks identical final Sol seed/packet hashes, measures excerpt truncation/analyst coverage and preserves reviewed example inputs/outputs.
- [Machine-readable audit](gepa_closeout_audit_2026-10-24.json): run inventory, source hashes, fresh Sol measurements, overlap counts and full reviewed packets. Summary presence is not proof of validity: the cache-collision run is explicitly invalidated; missing summaries remain incomplete/unreported.
- [Earlier chronology](gepa_and_statistics_chronological_summary_2026-10-11.md) and [comparison week](comparison_subagent_weekly_progress_2026-10-16.md): detailed early history; their then-pending statements are historical, superseded where later completed results are cited above.
- Source pointers: [runtime tools](../src/study_matcher/agent.py), [task contracts](../src/study_matcher/pairwise_contract.py), [component scoring](../src/study_matcher/pairwise_optimization.py), [GEPA/reflection/replay](../src/study_matcher/comparison_optimization.py), [comparison analyst](../src/study_matcher/comparison_feedback.py), [main-agent analyst](../src/study_matcher/optimization_analysis.py), [main-agent feedback](../src/study_matcher/optimization_feedback.py), [statistical comparison](../src/study_matcher/statistical_comparison.py).

Historical source hashes and saved exchanges take precedence over current code when describing a past run. Some early exploratory/interrupted runs have no completed summary; they are inventoried, not silently counted as negative efficacy results. No independent domain adjudication, complete manual review of every failed packet, or causal decomposition experiment was performed for this closeout. The report identifies what the evidence supports and preserves what remains unresolved instead of inventing a single definitive cause.

Reproduce the new descriptive audit without spending:

```sh
.venv/bin/python scripts/analyze_gepa_closeout.py
```
