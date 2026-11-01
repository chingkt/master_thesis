# GEPA and statistical evaluation: chronological project summary

Updated: 12 October 2026, including the completed v8 run. Original filename retained for existing links. Based on saved run artifacts and analysis reports. Completed experiments, invalid results and diagnostic checks are distinguished below. Candidate numbers such as C1 and C8 are local to their run.

## Overall assessment

We progressed from checking whether the matcher and optimizer ran, to mining difficult cases, optimizing with richer evidence, testing both prompts, repairing retrieval metadata, simplifying the architecture, and adding an artifact-reading failure analyst. The strongest targeted evidence of improvement concerns identifier extraction. GEPA has produced improvements on its selection set, but a reliable gain on a separate evaluation has not yet been demonstrated. More permissive matching, extra computation, model variability and unreliable failure explanations have repeatedly limited the gains.

## Dataset and task

The task is publication-to-study matching, not review relevance classification. We select one publication as a query and hide its membership in the source study. If companion publications remain, the correct response is the exact existing study ID. For a singleton study, the correct response is `create_new`. Reference labels come from source publication–study associations; they are not newly manually annotated labels. Some associations can still be questionable.

The agreed dataset roles are:

- **Alessandro:** agent architecture/tool development, failure mining and prompt optimization.
- **Cochrane MeSH, 32,403 studies:** later assessment of the frozen system's generalization.

Early experiments did use Cochrane before this distinction was clarified. Consequently, the entire Cochrane corpus cannot be described as never exposed during development. A final independent assessment must identify and exclude previously examined studies, or explicitly report that prior exposure.

The normalized Alessandro snapshot contains **20,290 studies and 28,055 publications**, from 20,848 raw studies. It retains **3,253 multi-publication studies and 17,037 singletons**. Normalization excluded 558 studies affected by 464 report IDs associated with multiple source studies. These are retained-corpus counts, not a claim that every study has complete clinical evidence or has already been evaluated.

The main samples evolved as follows:

| Sample | Studies | Existing / new | Role |
|---|---:|---:|---|
| Alessandro MVP | 100 | 80 / 20 | Earlier development and later internal seed/winner replication |
| Initial Alessandro GEPA cohort | 1,000 | Validation 100 / 100; training proportionally sampled | First broad prompt-optimization attempt; MVP excluded |
| Failure-mining sweep | 2,000 | 1,000 / 1,000 | Find more failures; excludes MVP and original GEPA cohort |
| Hard-case GEPA cohort | 1,000 | 500 / 500 | All 275 sweep failures plus 725 sweep successes |
| Hard-case training split | 800 | 400 / 400 | 220 original failures and 580 successes |
| Hard-case optimization-validation split | 200 | 100 / 100 | 55 original failures and 145 successes; used for candidate selection |

The hard-case splits search the same **2,000-study, 4,564-publication sweep corpus**, using separate collections and masking the incoming publication. They do not search all 20,290 Alessandro studies. Their evaluated studies are disjoint, while the shared background corpus preserves sweep retrieval difficulty. A 1,000-query optimization cohort and a 2,000-study retrieval corpus are different quantities.

Both balanced sampling and failure enrichment change the evaluation distribution. Their pooled accuracies do not estimate accuracy at Alessandro's natural class proportions, and cannot be directly compared with an easier or smaller-corpus sample.

Source: [normalization summary](../.cache/study_matcher/datasets/alessandro/normalization_summary.json), [hard-cohort design](alessandro_hard_gepa.md).

## 1. Early evaluation infrastructure and exploratory GEPA

We established a study-level statistical plan for comparing complete agent versions, including prompts, tools, models, retrieval settings and code. The early document proposed Cochrane development cohorts; that allocation was subsequently superseded by the Alessandro-development/Cochrane-generalization decision. The principles of paired evaluation and version tracking remain applicable.

Implemented `compare-runs` reads saved predictions and provenance without new LLM or embedding calls. It checks that runs use the same query IDs, labels and corpus/index snapshots, then reports paired fixes/regressions, metrics, uncertainty and efficiency. Version descriptions are reviewed in chat, saved as an input artifact, and included alongside deterministic provenance differences. Source hashes supplement Git revisions because historical runs had uncommitted changes.

The first archived Cochrane MVP comparison showed **80/100 → 93/100 correct**, with **16 fixes and three regressions**. The accuracy difference was +13 points, paired 95% interval **+6 to +21 points**, exact McNemar **p = 0.004425**. Completion rose from 86% to 99%; twelve recovered failures were classified as execution failures. The versions differed in prompt wording, context/output settings and comparison retries, so this was evidence of a combined version improvement on reused development cases, not a GEPA effect or a controlled attribution to one change.

Early Cochrane GEPA runs were exploratory. Two balanced checks retained their seeds at 197/200 and 198/200 correct (98.5% and 99.0%). Those high scores did not establish an optimized prompt or full training coverage. These results must not be presented as Alessandro results.

Source: [archived comparison](../.cache/study_matcher/comparisons/gemma-v2-vs-20261001-pilot-v6/report.md), [statistical plan](study_matcher_statistical_test_plan.md).

## 2. Correct dataset roles and the initial Alessandro GEPA attempt

After clarifying the thesis design, we moved prompt optimization and architecture development to Alessandro and reserved later Cochrane evaluation for generalization. The initial Alessandro optimization used 800 training and 200 balanced validation studies, excluding the 100-study MVP.

The initial seed produced **191/200 correct = 95.5% accuracy**, with seven missed existing studies, one false match and one execution failure. Its logged GEPA score was **0.945 utility**, not 94.5% accuracy. All 100 existing-study targets had independent retrieval ranks of four or better: 96 at rank one, three at rank two and one at rank four.

This exposed a weak learning signal: many cases were already solved and the small evaluation corpus made target retrieval easy. We stopped this run and pursued failure mining. It has no completed optimization summary and no defensible final winner. Its initial seed measurements precede the later candidate-cache issue and remain a description of that initial evaluation.

Gemma was used for the matcher and reflection. Persistent embedding reuse was implemented so subsequent runs/indexes reuse previously embedded text rather than repeatedly paying for identical publications/aspects.

Source: `alessandro-manager-1k-v1` saved metric evaluations and provenance; [optimization guide](prompt_optimization.md).

## 3. Evaluate 2,000 studies and inspect failures

The balanced seed sweep produced **1,725/2,000 correct = 86.25%**, leaving **275 failures**:

| Outcome | Count |
|---|---:|
| Missed existing study | 150 |
| False match on a new study | 69 |
| Wrong existing-study assignment | 49 |
| Execution failure | 7 |

Existing-study accuracy was **79.5%**, versus **93.0%** for new studies. The drop from the earlier 95.5% was not a demonstrated regression of the prompt: the sample and retrieval environment changed.

Automatic cause analysis identified 95 search-orchestration, 76 comparison, 51 inspection, 25 final-decision, 24 retrieval and four execution failures. Cause labels use precedence and are distinct from outcome counts. They are diagnostic hypotheses, not independent proof of causation.

Among 95 search-orchestration failures, **79** had a reachable route that was not called. Review of 40 disclosure cases found **39 reachable through an uncalled route** and one stopped before sufficient depth. We corrected a failure-classifier bug that compared ranks/depths across different routes. Three source associations remained candidates for domain adjudication; the review did not automatically relabel them.

All **363 full-text calls** in the sweep returned `no_local_pdf`. We disabled full text for Alessandro rather than retaining calls that could not add evidence. The sweep was a single-version measurement and failure-mining exercise, not a paired statistical test of an improvement.

Sources: [seed sweep](alessandro_seed_sweep.md), [disclosure review](alessandro_disclosure_review.md), [supervisor update](alessandro_gepa_supervisor_update_2026-10-07.md).

## 4. Build a harder 1,000-study optimization cohort and repair cache integrity

We used **all 275 sweep failures plus 725 successful cases from the same sweep**, rather than optimizing only failures. Successful controls matter because instructions that recover missed matches can also cause false matches.

The study-disjoint 800/200 split was stratified by decision class and original seed outcome. Both splits retained the full sweep retrieval corpus. The 100-study MVP stayed outside optimization.

The first hard-mix run (`v1`) completed 25 iterations but had overlapping numeric training/validation cache IDs. GEPA could reuse a training score for an unrelated validation query; a selected candidate had only 190 actual validation evaluations rather than 200. **Its candidate validation results were invalidated.** We fixed this with split-prefixed stable IDs and verified complete per-candidate validation records thereafter. The corrected `v2` attempt is incomplete; it is not an additional completed efficacy result.

Source: [hard-case guide and cache correction](alessandro_hard_gepa.md).

## 5. Richer evidence and manager-prompt optimization: v3, 7 October

We supplied GEPA with bounded publication/comparison evidence, actual tool arguments and limits, explicit utility scoring, and a saved hypothesis for every proposed change. Optional reviewed training notes and regression replay were implemented, but replay was **off** in this experiment.

Only the **manager prompt** was optimized; the comparison subagent still ran with a fixed prompt. GEPA made 25 proposals using 32-case minibatches, accepted 14 for full validation and covered all 800 training studies. It used 4,600 metric calls, stopping at the proposal cap rather than the 8,000-call ceiling.

The selected **C8** strengthened search expansion after incompatible candidates and inspection before `create_new`:

- Validation accuracy: **74.0% → 78.5%**.
- Utility: **0.600 → 0.680**.
- False matches: **16 → 11**.
- Paired transitions: **12 fixes, three regressions**.
- Validation token use: **+76%**; mean latency: **+27%**.

The exploratory paired accuracy interval was **+1.0 to +8.5 points**, but the same 200 cases selected C8. This is not independent confirmation even though the interval excludes zero.

The separate 100-study Alessandro MVP check was much less convincing: **90% → 91%**, **two fixes and one regression**, paired interval **−2 to +4 points**, McNemar **p = 1**. C8 used **49% more tokens** and averaged **7.2 seconds longer per case**. The MVP was excluded from GEPA but had informed earlier development, so it is an internal replication rather than a pristine test.

Sources: [v3 analysis](alessandro_hard_gepa_v3_analysis.md), [paired MVP report](../.cache/study_matcher/comparisons/alessandro-gepa-v3-mvp-paired/report.md).

## 6. Alternate manager/comparison optimization and add replay: v4, 8 October

We enabled GEPA's round-robin prompt selection and 16-case training replay with zero permitted new correctness regressions. This run restarted from the original manager/comparison seeds; it did **not** continue from C8.

There were 25 proposals: 13 manager and 12 comparison revisions. Eleven improved minibatch utility; replay rejected eight and admitted three to validation. The selected pair **C3** achieved:

- Accuracy: **74.5% → 76.5%**.
- Utility: **0.615 → 0.620**.
- Missed existing studies: **25 → 18**.
- False matches: **14 → 17**.
- Paired transitions: **10 fixes, six regressions**, all six regressions being false matches.
- Accuracy interval: **−2 to +6 points**, McNemar **p = 0.4545**.
- Model tokens: **+21%**.

C3 fixed three of the seed's twelve comparison-labelled failures, but total comparison failures increased to fifteen. More permissive instructions about research lineage and explainable discrepancies helped some matches while weakening study-identity discrimination.

Replay demonstrably filtered regressions, but repeated unchanged prompt/query evaluations also flipped. Some proposals were vetoed by the same variable case. This showed the need to distinguish genuine prompt regressions from inference noise. Neither comparison optimization nor replay was isolated as the sole cause because several settings changed together.

Source: [v4 analysis](alessandro_dual_replay_v4_analysis.md).

## 7. Audit the tools and test identifier repair versus manager-only architecture: 8–9 October

A deeper audit found that shallow search persisted despite broader prompt wording, reflection inputs lost some comparison dimensions, and **499 publications** had registration IDs in author fields that were absent from normalized identifier search.

We repaired author-field ID extraction, returned complete available candidate publication metadata, passed the manager's comparison question into the subagent, improved route/depth feedback and comparison-dimension preservation, and enabled manager-only operation. The manager-only contract assigns direct comparison responsibility to the manager. No semantic-first search policy was retained.

Identifier target reachability changed from **15/400 → 63/400** training cases and **6/100 → 15/100** validation cases. Most targets were already reachable through another route, so this created easier access rather than guaranteeing correct decisions. Embedding text/hash values did not change; indexes reused existing vectors.

A deliberately selected 20-study panel was evaluated three times in three arms: **180 matcher calls**.

| Arm | Correct / 60 repeated observations | Mean utility | Mean latency |
|---|---:|---:|---:|
| Original identifiers + comparison subagent | 28 | 0.233 | 25.90 s |
| Repaired identifiers + comparison subagent | **47** | **0.650** | 25.19 s |
| Repaired identifiers + manager only | 42 | 0.533 | **11.22 s** |

Study-level analysis averaged repetitions first. Identifier repair's accuracy difference was **+31.67 points**, interval **+13.33 to +51.67**. Manager-only versus repaired dual-agent was **−8.33 points**, interval **−15.00 to −3.33**. These describe selected stress cases; they are not corpus-wide estimates. Sixty calls per arm were not treated as sixty independent studies.

A separate malformed-study-ID recovery fix succeeded in **3/3 live follow-ups**. Manager-only remained an experimental alternative: faster, but not the better observed architecture on this panel.

Source: [implementation and repeated diagnostic](manager_only_development_2026-10-09.md).

## 8. Manager-only GEPA with a separate artifact analyst: v6, 10 October

We continued from C8 with repaired metadata and direct manager comparison. To reduce per-proposal feedback size and permit more revisions, the experiment used **eight-case minibatches, 100 iterations, 16-case replay and a 26,000-call ceiling**. A separate Gemma analyst could read saved training traces, metadata and failure artifacts before the prompt writer proposed a revision.

The selected C1 improved validation accuracy **80.0% → 81.5%**, utility **0.720 → 0.740**, with **six fixes and three regressions**. The accuracy interval was **−1.5 to +4.5 points**, McNemar **p = 0.5078**: no reliable improvement established.

The analyst interface was unreliable: only **47/88 reports completed**. Citation-format assumptions broke otherwise usable responses, and fourteen writer proposals were discarded because `preserve` arrived as a list instead of text. The winning proposal's analyst report was unavailable, so the result did not demonstrate an analyst benefit.

Source: [v6 analysis](alessandro_manager_analyst_v6_analysis.md).

## 9. Repair the interface and compare analyst off/on: v7, 10–11 October

We normalized equivalent citation/writer formats, added short case handles and named artifact sections, rotated cases and supplied successful-control overviews. We then ran a paired experimental setup: same seed, source, models, dataset and settings, changing only whether the separate analyst was enabled.

| Arm | Seed accuracy → selected accuracy | Seed utility → selected utility | Selected |
|---|---:|---:|---|
| Analyst off | **81.0% → 82.5%** | 0.725 → 0.740 | C6 |
| Analyst on | **80.0% → 80.0%** | 0.720 → 0.720 | Seed retained |

Off C6 fixed ten cases and lost seven; its paired accuracy interval was **−2.5 to +5.5 points**, McNemar **p = 0.629**. Existing-study accuracy improved 71%→76%, but new-study accuracy fell 91%→89%. The selected off/on accuracy difference was +2.5 points, interval **−1.5 to +6.5**, p = 0.332. One sequential pair with stochastic generation does not establish a causal analyst effect.

Interface completion improved to **89/92 reports**, with no writer-format rejection. Nevertheless, analyst-on found no candidate better than its seed. The same seed changed correctness on ten studies between arms. Off C6 differed from C5 only by “was less than 10” becoming “is less than 10”, yet nine cases improved and seven regressed.

A verified analyst error explained another limitation: it confused privileged reference membership with the publications actually returned to the manager. That diagnosis encouraged a more permissive prompt; the resulting on-arm C3 increased false matches from ten to fifteen and reduced utility to 0.660. The attribution error is verified; one candidate evaluation does not establish its full causal effect.

Source: [v7 on/off analysis](alessandro_analyst_on_off_v7_analysis.md).

## 10. Evidence safeguards, larger minibatches and completed v8: 11–12 October

We implemented explicit evidence scopes and checks of claimed visible publication membership; automatic compact evidence for successful controls; clearer citation-repair errors; safer missing-field handling; and more direct access to execution evidence.

We also added conservative rejection of unchanged/cosmetic prompts, repeated proposals, copied case identifiers and invalid decision names. Offline checks flagged eleven of the 183 saved v7 proposals. Replay now checks the first proposal using fresh training controls when history is empty, while prioritizing earlier fixes/successes and balancing decision classes where possible. The v8 configuration used **32-case minibatches and 32-case replay**, versus 8/16 in v7. Utility remained unchanged; the comparison subagent and full-text tool remained disabled.

The new seed fixes the contradictory prohibition on output IDs and avoids duplicated manager-only instructions; its search policy remains inherited from the prior seed. **152 relevant tests passed**, and live Gemma development checks completed after citation-feedback repair. Those checks were not matcher-accuracy evaluations and used no new embeddings.

Run `alessandro-manager-analyst-v8-20261011-171318` completed **100 proposals** and covered **all 800 training studies**. Of 38 proposals that improved minibatch utility, replay rejected 32 and admitted six to full validation. Including the seed, there were **seven candidates, C0–C6**. Two proposals failed the prompt-quality check. The engine charged **10,232 metric calls** against the 26,000 ceiling, with **9,323 actual evaluator records**, including **2,432 replay evaluations**. Adapter cache accounting explains why engine calls and records differ. The run reached the proposal cap rather than exhausting its call budget.

| Candidate | Accepted at iteration | Validation accuracy | Utility |
|---|---:|---:|---:|
| C0, seed | — | 82.0% | 0.740 |
| C1 | 8 | 80.5% | 0.695 |
| C2 | 23 | 82.0% | 0.735 |
| C3 | 33 | 81.5% | 0.730 |
| C4 | 34 | 79.5% | 0.680 |
| **C5, selected** | **59** | **83.0%** | **0.765** |
| C6 | 81 | 82.5% | 0.755 |

Passing minibatch and replay checks did not guarantee an improvement over the seed on validation: C1–C4 all had lower validation utility. C5 branched directly from the seed; it was not a cumulative continuation of all previous accepted changes. C6 descended from C5 but did not surpass it.

The selected **C5** added explicit intervention-mechanism verification: shared outcome scales or similar sample sizes should not establish identity without checking the actual treatment. Its analyst report completed with an actionable finding about superficial similarity. This establishes that analyst evidence was available to the winning proposal, but does not isolate the analyst's causal contribution. The new wording is also strict about identical intervention/dosage/route, which warrants checking against genuine companion publications that describe different arms or levels of detail.

| Measure | Seed | C5 |
|---|---:|---:|
| Correct assignments | 164/200 | **166/200** |
| Existing-study accuracy | 71% | **74%** |
| New-study accuracy | **93%** | 92% |
| False matches | **7** | 8 |
| Missed existing studies | **20** | 21 |
| Wrong existing-study assignments | 7 | **5** |
| Execution failures | 2 | **0** |

The paired result was **five fixes and three regressions**. All three regressions were new-study false matches; two old false matches were fixed, leaving a net increase of one. Of the five fixes, one recovered an execution failure. Thus, the intervention-verification proposal did not produce a net reduction in validation false matches, despite its stated objective.

A retrospective study-level, class-stratified paired bootstrap on the saved 200 validation pairs gave an accuracy difference of **+1.0 percentage point**, with a **95% interval of −1.5 to +4.0 points**. Utility increased **0.025**, interval **−0.030 to +0.080**. Exact McNemar **p = 0.7266**. These calculations use 20,000 resamples and are saved separately; they are not a new `compare-runs` CLI report or an independent evaluation. The same validation cases selected C5, so even these uncertain differences must be treated as exploratory.

On these validation observations, total model tokens were approximately unchanged (**20.24 million → 20.33 million, +0.4%**) and mean latency was **27.40 → 26.51 seconds**. This does not establish a repeatable speed improvement. No new embedding usage was recorded for optimization.

The analyst completed **92/100 reports**, with eight unavailable. This remains imperfect and does not demonstrate a completion-rate improvement over v7's 89/92; the evidence protocol and settings also changed. Full report completion does not guarantee correct causal analysis. C5's modest selection-set gain is encouraging, but the run still provides **no independent evidence of a reliable performance improvement**. The summary records `held_out_test_evaluated: false`.

The v8 best score of 83.0% versus v7-off's 82.5% is not a controlled half-point gain: seed wording, minibatch/replay sizes and analyst safeguards changed, alongside model variability. A repeated frozen-version comparison on a separately specified evaluation remains the next step before promotion.

Sources: [v8 changes and verification](gepa_v8_improvements.md), [completed optimization summary](../.cache/study_matcher/prompt_optimization/runs/alessandro-manager-analyst-v8-20261011-171318/optimization_summary.json), [paired validation calculations](gepa_v8_validation_statistics.json), [winning proposal 059](../.cache/study_matcher/prompt_optimization/runs/alessandro-manager-analyst-v8-20261011-171318/proposals/059.json), [C5 prompt](../.cache/study_matcher/prompt_optimization/runs/alessandro-manager-analyst-v8-20261011-171318/best_prompt.txt).

## Statistical practice established so far

- **Versioning:** immutable run IDs, prompt/source/config/data hashes, saved traces and reviewed version-difference summaries.
- **Decision metrics:** exact assignment accuracy, existing/new-study accuracy, precision/recall, false matches, wrong assignments, missed matches and execution failures. Utility is reported alongside accuracy.
- **GEPA objective:** +1 correct, 0 missed existing study, −1 false match/wrong assignment/execution failure. A utility of 0.740 is not 74% accuracy.
- **Paired uncertainty:** study-level, class-stratified bootstrap intervals and exact McNemar tests for binary correctness. The main analyses use 20,000 resamples. Repeated observations are grouped by study instead of counted as independent samples.
- **Efficiency:** latency, token use and tool calls, including the cost of gaining a small number of correct cases.
- **Interpretation:** minibatch acceptance and replay are optimization controls, not statistical significance tests. Intervals computed after selecting the best prompt on the same validation cases are exploratory. A single-version sweep has no baseline/challenger improvement test. The MVP replication is outside GEPA but has prior development exposure.

The reliable claims are narrower than “GEPA improved the system”: metadata repair improved a selected stress panel; C8 improved the hard selection set but not convincingly on the separate MVP; alternating comparison optimization increased false-match risk; and v8 selected a modestly better prompt with analyst evidence available, but its five fixes versus three regressions did not establish a reliable gain or reduce false matches overall. Repeated frozen-version evaluation and a separately specified independent Alessandro assessment remain necessary before promotion, followed by a clearly defined Cochrane generalization evaluation.
