# Original study matcher: GEPA results, analysis and implications

26 October 2026

The original architecture combines a **main agent** that retrieves candidates and assigns publications with a **multi-candidate comparison subagent**. GEPA experiments tested richer evaluation feedback, a separate failure analyst, regression replay, revised interfaces and high-reasoning settings using Gemma.

**Data and design.** The initial hard cohort contained **275 failures across all diagnostic categories plus 725 successes**, selected from a balanced 2,000-query Alessandro sweep. Later component experiments reserved 76 historical comparison-failure studies and replaced cases, producing a 1,000-case development cohort with **800 training / 200 selection-validation cases**. Comparison-only tasks supplied candidate evidence directly; main-agent tasks executed retrieval through final assignment. The same validation cases selected winning prompts, so their gains are exploratory.

**Benchmarks.** Comparison **C1** was selected first; main-agent **C4** was subsequently selected with C1 fixed. Fresh complete-matcher evaluations compared the original seed pair against C4/C1.

| Evaluation | Accuracy: seed → optimized | Utility: seed → optimized |
|---|---:|---:|
| Comparison subagent, 200 selection cases | **79.0% → 84.0%** | **0.600 → 0.725** |
| Main agent with C1 fixed, 200 selection cases | **82.0% → 86.0%** | **0.800 → 0.830** |
| Complete matcher, all 2,000 queries | **86.35% → 86.50%** | **0.8165 → 0.8210** |

Accuracy requires a valid correct answer; utility penalizes false matches and invalid/execution outcomes more heavily than missed matches. Component scoring contracts differ, so utility values should be compared within rows. The main-agent GEPA comparison held C1 fixed; the complete-matcher comparison changed both prompts.

The complete evaluation produced **51 fixes and 48 regressions**, a net three additional correct assignments. Accuracy changed by **+0.15 percentage points**, paired 95% interval approximately **[−0.8, +1.1]**, McNemar p=0.841. Utility changed by **+0.0045 [−0.009, +0.018]**. Neither established an overall gain. Task tokens increased **24.2%** and mean case latency rose **33.95 → 38.19 seconds**.

**Where fixes and regressions occurred.** The final evaluation covered **all 2,000 queries**, including the development cohort—not only the other half.

| Query group | Baseline → optimized correct | Fixes / regressions |
|---|---:|---:|
| Optimization-source queries: 1,000 | **812 → 815** | **30 / 27** |
| Other sweep queries: 1,000 | **915 → 915** | **21 / 21** |

Thus regressions occurred **inside and outside** the optimization cohort. Outside it, improvements and regressions exactly cancelled. Those other queries included 76 reserved historical failures and 924 previously evaluated cases; they were not an untouched independent test.

**Types of changed cases.** The **51 fixes** recovered 37 missed existing studies, prevented nine false matches, corrected four wrong-study assignments and recovered one execution failure. The **48 regressions** introduced 36 missed existing studies, seven false matches, two wrong-study assignments and three execution failures. Automatic diagnoses linked fixes to previously unused search routes (13 cases), main-agent rejection of a comparison-supported target (10) and missing candidate inspection (eight). **33 regressions were comparison-labelled**, including 19 where the reference was marked contradictory and nine where it was not selected. These are trace diagnoses, not independently established causes.

**Analysis.** Comparison C1's selection-set gain mainly concerned reliability: **16 of 19 fixes** were previously invalid outputs or execution failures. Its conflict veto could reject genuine companion reports; main C4 partly counteracted negative comparison results by prioritizing clinical similarities. The changed cases show improved candidate discovery/acceptance alongside newly missed matches. Distinguishing reporting differences from separate trials remained difficult, compounded by incomplete evidence, source-grouping uncertainty, selection bias and variable model outputs. Gains in one stage therefore did not guarantee better final assignments.

**Implication.** GEPA delivered targeted repairs and a more auditable optimization process, but the selected gains did not establish a useful overall advantage on this broader development evaluation. The result supports a limit of prompt-only adaptation under the tested configuration. It does not establish that GEPA universally fails. Final claims should include utility, regressions and computational cost, with external generalization assessed separately.

Sources: [comparison C1](comparison_gepa_v4_results_2026-10-15.md), [main-agent C4](main_agent_gepa_frozen_c1_results_2026-10-19.md), [complete matcher and exposure groups](frozen_pair_historical_evaluation_2026-10-19.md), [paired changed cases](../.cache/study_matcher/comparisons/frozen-c4-c1-20261019T074854905555Z-sweep2000/cases.jsonl), [utility intervals](full_matcher_utility_intervals_2026-10-21.json).
